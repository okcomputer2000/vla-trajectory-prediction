"""Finite Markov motion modes with continuous trajectories on each branch."""

from dataclasses import dataclass

import numpy as np

from .support_switching import GRAVITY, STEP_S


SUPPORTED = 0
FALLING = 1
REBOUNDING = 2
LANDING = 3


@dataclass(frozen=True)
class ContactDynamics:
    support_deceleration: float
    restitution: float
    slide_retention: float
    rebound_weight: float
    edge_band: float


@dataclass(frozen=True)
class MotionState:
    x: float
    z: float
    vx: float
    vz: float
    mode: int


@dataclass(frozen=True)
class Trajectory:
    weight: float
    states: tuple[MotionState, ...]


def stop_slide(speed, deceleration, dt):
    duration = min(dt, abs(speed) / max(deceleration, 1e-6))
    end_speed = np.sign(speed) * max(abs(speed) - deceleration * dt, 0.)
    return .5 * duration * (speed + end_speed), end_speed


def supported_step(state, pusher, command, dt, deceleration):
    delta, terminal_speed = stop_slide(state.vx, deceleration, dt)
    push_position = pusher + max(command, 0.) * dt
    if command > 0 and push_position > state.x + delta:
        return max(state.x, push_position), max(command, terminal_speed)
    return state.x + delta, terminal_speed


def ballistic(state, dt):
    return MotionState(state.x + state.vx * dt, state.z + state.vz * dt - .5 * GRAVITY * dt**2,
                       state.vx, state.vz - GRAVITY * dt, state.mode)


def advance_flight(state, landing_top, dt, dynamics, split):
    following = ballistic(state, dt)
    if following.z > landing_top or (following.vz > 0 and state.vz > 0):
        return [(1., following)]
    clearance = max(state.z - landing_top, 0.)
    impact_time = np.clip((state.vz + np.sqrt(state.vz**2 + 2 * GRAVITY * clearance)) / GRAVITY,
                          0., dt)
    incoming = ballistic(state, impact_time)
    remaining = dt - impact_time
    vx = dynamics.slide_retention * incoming.vx
    delta, final_vx = stop_slide(vx, dynamics.support_deceleration, remaining)
    land = MotionState(incoming.x + delta, landing_top, final_vx, 0., LANDING)
    exit_speed = max(0., -incoming.vz) * dynamics.restitution
    if exit_speed < .06 or state.mode == REBOUNDING or dynamics.rebound_weight <= 0.:
        return [(1., land)]
    bounce = MotionState(incoming.x, landing_top, vx, exit_speed, REBOUNDING)
    airborne_time = 2 * exit_speed / GRAVITY
    if remaining >= airborne_time:
        airborne = ballistic(bounce, airborne_time)
        delta, final_vx = stop_slide(vx, dynamics.support_deceleration, remaining - airborne_time)
        rebound = MotionState(airborne.x + delta, landing_top, final_vx, 0., LANDING)
    else:
        rebound = ballistic(bounce, remaining)
    if split and dynamics.rebound_weight < 1.:
        return [(1. - dynamics.rebound_weight, land), (dynamics.rebound_weight, rebound)]
    return [(1., rebound if dynamics.rebound_weight >= .5 else land)]


def successors(state, pusher, command, edge, landing_top, dynamics, split):
    if state.mode == LANDING:
        delta, vx = stop_slide(state.vx, dynamics.support_deceleration, STEP_S)
        return [(1., MotionState(state.x + delta, landing_top, vx, 0., LANDING))]
    if state.mode != SUPPORTED:
        return advance_flight(state, landing_top, STEP_S, dynamics, split)
    x, vx = supported_step(state, pusher, command, STEP_S, dynamics.support_deceleration)
    band = dynamics.edge_band
    if split:
        before = np.clip((state.x - edge + band) / (2 * band), 0., 1.)
        after = np.clip((x - edge + band) / (2 * band), before, 1.)
        leave = (after - before) / max(1. - before, 1e-9) if before < 1. else 1.
    else:
        leave = float(x >= edge)
    stay = MotionState(x, state.z, vx, 0., SUPPORTED)
    if leave == 0.:
        return [(1., stay)]
    start_x = max(state.x, np.clip(edge, state.x, x))
    fraction = np.clip((start_x - state.x) / max(x - state.x, 1e-8), 0., 1.)
    falling = MotionState(start_x, state.z, max(vx, (x - state.x) / STEP_S), 0., FALLING)
    branches = advance_flight(falling, landing_top, STEP_S * (1 - fraction), dynamics, split)
    result = [(leave * probability, future) for probability, future in branches]
    if leave < 1.:
        result.append((1. - leave, stay))
    return result


def forecast_trajectories(initial, pusher, commands, edge, landing_top, dynamics, *, split=True):
    """Predict the pusher and coherent environment trajectories at issued action steps."""
    paths = [Trajectory(1., (initial,))]
    pusher_path = []
    for command in commands:
        paths = [
            Trajectory(path.weight * probability, path.states + (next_state,))
            for path in paths
            for probability, next_state in successors(path.states[-1], pusher, command, edge,
                                                      landing_top, dynamics, split)
            if probability > 0.
        ]
        pusher += command * STEP_S
        pusher_path.append(pusher)
    return np.asarray(pusher_path), paths
