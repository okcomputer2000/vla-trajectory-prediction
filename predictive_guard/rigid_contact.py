"""Rigid surface rollout with a finite observed support and Coulomb impulses."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


GRAVITY = np.array([0., 0., -9.81])


@dataclass(frozen=True)
class ContactProfile:
    friction: float = .35
    restitution: float = .05
    inertia_radius_m: float = .035
    coverage_radius_m: float = .055
    substeps: int = 8
    contact_patch_m: float = 0.
    gap_aware_patch: bool = False
    project_all_covered_points: bool = False
    normal_compliance: float = 0.
    compiled_impulses: bool = False
    collision_geometry: str = 'configured'
    impact_compliance: float | None = None
    impact_friction: float | None = None
    fractional_handoff: bool = False

    def __post_init__(self):
        if not isinstance(self.substeps, int) or not 1 <= self.substeps <= 32:
            raise ValueError('expected 1–32 contact substeps')
        if not (0 <= self.friction <= 1 and 0 <= self.restitution <= 1
                and .01 <= self.inertia_radius_m <= .15 and .02 <= self.coverage_radius_m <= .10
                and 0. <= self.contact_patch_m <= .02 and 0. <= self.normal_compliance <= 1.):
            raise ValueError('invalid contact profile')
        if self.gap_aware_patch and not self.contact_patch_m:
            raise ValueError('gap-aware impulses require a positive contact patch')
        if self.collision_geometry not in ('configured', 'measured', 'measured_fixed_inertia', 'measured_first_impact'):
            raise ValueError('unknown collision geometry')
        for coefficient in (self.impact_compliance, self.impact_friction):
            if coefficient is not None and not 0. <= coefficient <= 1.:
                raise ValueError('invalid impact response coefficient')


class ObservedSupport:
    def __init__(self, plane, samples, radius):
        self.normal = np.asarray(plane[:3], dtype=float)
        self.offset = float(plane[3])
        self.radius = radius
        self.tree = cKDTree(self.tangent(samples)) if len(samples) >= 2 and plane[4] > .25 else None

    def tangent(self, points):
        return points - (points @ self.normal)[..., None] * self.normal

    def covered(self, points):
        if self.tree is None:
            return np.zeros(len(points), dtype=bool)
        distances, _ = self.tree.query(self.tangent(points), k=2, distance_upper_bound=self.radius)
        return np.isfinite(distances[:, 1])


def contact_impulses(velocity, spin, levers, normal, inverse_inertia, restitution, friction,
                     speculative_speed=None, normal_compliance=0., compiled=False):
    """Solve Coulomb impulses with optional diagonal regularization of normal mobility."""
    identity = np.eye(3)
    # Columns of the point Jacobian map angular velocity to point velocity.
    point_jacobian = np.cross(identity, levers[:, None]).transpose(0, 2, 1).copy()
    spin_response = inverse_inertia @ point_jacobian.transpose(0, 2, 1)
    mobility = identity + point_jacobian @ spin_response
    normal_jacobian = normal @ point_jacobian
    normal_response = spin_response @ normal
    inverse_mass = normal @ mobility @ normal
    regularization = normal_compliance * inverse_mass
    normal_diagonal = inverse_mass + regularization
    incoming = velocity @ normal + normal_jacobian @ spin
    rebound = -restitution * np.minimum(incoming, 0.) * (incoming < -.5)
    if speculative_speed is not None:
        rebound = np.where(speculative_speed < 0., speculative_speed, rebound)
    solve = compiled_impulse_iterations() if compiled else impulse_iterations
    return solve(velocity, spin, normal, point_jacobian, spin_response, mobility, normal_jacobian,
                 normal_response, regularization, normal_diagonal, rebound, friction)


def impulse_iterations(velocity, spin, normal, point_jacobian, spin_response, mobility, normal_jacobian,
                       normal_response, regularization, normal_diagonal, rebound, friction):
    normals = np.zeros(len(rebound))
    tangents = np.zeros((len(rebound), 3))
    for _ in range(4):
        for index in range(len(rebound)):
            speed = velocity @ normal + normal_jacobian[index] @ spin
            residual = rebound[index] - speed - regularization[index] * normals[index]
            next_normal = max(0., normals[index] + residual / normal_diagonal[index])
            impulse = next_normal - normals[index]
            normals[index] = next_normal
            velocity = velocity + impulse * normal
            spin = spin + impulse * normal_response[index]

            slip = velocity + point_jacobian[index] @ spin
            slip -= (slip @ normal) * normal
            magnitude = np.linalg.norm(slip)
            if magnitude < 1e-7:
                continue
            direction = slip / magnitude
            tangent_mass = direction @ mobility[index] @ direction
            candidate = tangents[index] - slip / tangent_mass
            limit = friction * next_normal
            candidate *= min(1., limit / max(np.linalg.norm(candidate), 1e-8))
            change = candidate - tangents[index]
            tangents[index] = candidate
            velocity += change
            spin += spin_response[index] @ change
    return velocity, spin


@lru_cache(maxsize=1)
def compiled_impulse_iterations():
    """Load the optional CPU JIT when the contact profile opts in."""
    from numba import njit

    return njit(cache=True)(impulse_iterations)


def contact_patch_indices(offsets, center, support, initial_hits, patch_m):
    """Choose the deepest contact and spatially separated neighbors at impact."""
    points = center + offsets
    gap = points @ support.normal + support.offset
    candidates = np.flatnonzero(gap <= max(0., gap[initial_hits].min()) + patch_m)
    candidates = candidates[support.covered(points[candidates])]
    if not len(candidates):
        return initial_hits[np.argsort(gap[initial_hits], kind='stable')[:4]]
    tangents = support.tangent(offsets[candidates])
    index = int(np.argmin(gap[candidates]))
    chosen = [index]
    distances = np.full(len(candidates), np.inf)
    for _ in range(min(3, len(candidates) - 1)):
        distances = np.minimum(distances, np.sum((tangents - tangents[index]) ** 2, axis=1))
        index = int(np.argmax(distances))
        if distances[index] < .005**2:
            break
        chosen.append(index)
    return candidates[chosen]


def rigid_rollout(center, points, velocity, spin, support, period_s, horizon, profile, query_points=None,
                  *, inertia_points=None, first_impact_points=None):
    """Integrate one surface with shared pose, two-sided event timing and finite coverage."""
    center = np.array(center, dtype=float, copy=True)
    velocity = np.array(velocity, dtype=float, copy=True)
    spin = np.array(spin, dtype=float, copy=True)
    offsets = np.asarray(points) - center
    first_offsets = offsets if first_impact_points is None else np.asarray(first_impact_points) - center
    if first_offsets.shape != offsets.shape:
        raise ValueError('first-impact and solver points must correspond')
    query_offsets = offsets if query_points is None else np.asarray(query_points) - center
    inertia_offsets = offsets if inertia_points is None else np.asarray(inertia_points) - center
    covariance = inertia_offsets.T @ inertia_offsets / len(inertia_offsets)
    body_inverse = np.linalg.inv((np.trace(covariance) + profile.inertia_radius_m**2) * np.eye(3) - covariance)
    orientation = Rotation.identity()
    dt = period_s / profile.substeps
    positions, endpoints, events = [], [], []
    touching = False
    for step in range(horizon * profile.substeps):
        detection_offsets = offsets if events else first_offsets
        current = orientation.apply(detection_offsets)
        following = Rotation.from_rotvec(spin * dt) * orientation
        free_center = center + dt * velocity + .5 * dt**2 * GRAVITY
        free_points = free_center + following.apply(detection_offsets)
        next_gap = free_points @ support.normal + support.offset
        nearby = next_gap <= .002
        hit = np.flatnonzero(nearby)
        hit = hit[support.covered(free_points[hit])]
        if len(hit):
            gap = (center + current[hit]) @ support.normal + support.offset
            fractions = np.clip(gap / np.maximum(gap - next_gap[hit], 1e-8), 0., 1.)
            portion = fractions.min()
            hit = hit[fractions <= portion + .18]
            first = portion * dt
            center += first * velocity + .5 * first**2 * GRAVITY
            velocity += first * GRAVITY
            orientation = Rotation.from_rotvec(spin * first) * orientation
            remaining = dt - first
            speculative_speed = None
            if profile.contact_patch_m:
                projected_offsets = orientation.apply(offsets)
                selected = contact_patch_indices(projected_offsets, center, support, hit, profile.contact_patch_m)
                levers = projected_offsets[selected]
                if profile.gap_aware_patch:
                    clearance = (center + levers) @ support.normal + support.offset
                    speculative_speed = -np.maximum(0., clearance - .0005) / max(remaining, 1e-7)
            else:
                levers = orientation.apply(offsets[hit])
                order = np.argsort(levers @ support.normal, kind='stable')[:4]
                levers = levers[order]
            rotation = orientation.as_matrix()
            inverse_inertia = rotation @ body_inverse @ rotation.T
            compliance, friction = profile.normal_compliance, profile.friction
            if not touching and (profile.impact_compliance is not None or profile.impact_friction is not None):
                approach = (velocity + np.cross(spin, levers)) @ support.normal
                if approach.min() < -.5:
                    if profile.impact_compliance is not None:
                        compliance = profile.impact_compliance
                    if profile.impact_friction is not None:
                        friction = profile.impact_friction
            velocity, spin = contact_impulses(velocity, spin, levers, support.normal, inverse_inertia,
                                              profile.restitution, friction, speculative_speed,
                                              compliance, profile.compiled_impulses)
            center += remaining * velocity + .5 * remaining**2 * GRAVITY
            orientation = Rotation.from_rotvec(spin * remaining) * orientation
            velocity += remaining * GRAVITY
            projection_indices = slice(None) if profile.project_all_covered_points else hit
            physical = center + orientation.apply(offsets[projection_indices])
            if profile.project_all_covered_points:
                physical = physical[physical @ support.normal + support.offset < 0.]
            valid = support.covered(physical)
            if valid.any():
                gap = physical[valid] @ support.normal + support.offset
                center += max(0., -gap.min()) * support.normal
            events.append(step * dt + first)
        else:
            center = free_center
            orientation = following
            velocity += dt * GRAVITY
        touching = bool(len(hit))
        if (step + 1) % profile.substeps == 0:
            rotation = orientation.apply(query_offsets)
            positions.append(center + rotation)
            endpoints.append(velocity + np.cross(spin, rotation))
    return np.array(positions), np.array(endpoints), events
