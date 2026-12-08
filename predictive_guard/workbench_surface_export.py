"""Export only fixed Panda collision geometry, never episode state or objects.

The compiled description supplies local meshes/transforms only. The exported
asset is usable without MuJoCo and is independent of episode qpos/velocities.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def export(description, output, samples_per_geometry=32):
    import mujoco
    if output.exists():
        raise ValueError("preserve the previous calibration asset")
    model = mujoco.MjModel.from_xml_path(str(description))
    spec = json.loads(Path(__file__).with_name('assets').joinpath('panda_kinematics.json').read_text())
    names = [x['name'] for x in spec['links']]
    random = np.random.default_rng(412)
    surfaces = []; source_hashes = {}
    for geom in range(model.ngeom):
        body = model.body(int(model.geom_bodyid[geom])).name
        if body not in names or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
            from itertools import product
            vertices = np.array(list(product((-1.,1.), repeat=3)))*model.geom_size[geom]
            from scipy.spatial import ConvexHull
            faces = ConvexHull(vertices).simplices.astype(np.int32)
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            angle = np.arange(64)*2*np.pi/64
            radius, half_height = model.geom_size[geom,:2]
            ring = np.column_stack((radius*np.cos(angle),radius*np.sin(angle)))
            vertices = np.concatenate([np.column_stack((ring,np.full(64,z))) for z in (-half_height,half_height)])
            from scipy.spatial import ConvexHull
            faces = ConvexHull(vertices).simplices.astype(np.int32)
        elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = int(model.geom_dataid[geom])
            start, size = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            vertices = model.mesh_vert[start:start+size].astype(float)
            start, size = int(model.mesh_faceadr[mesh]), int(model.mesh_facenum[mesh])
            faces = model.mesh_face[start:start+size]
        else:
            raise ValueError('unhandled robot collision primitive')
        triangles = vertices[faces]
        area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]), axis=-1)
        chosen = random.choice(len(triangles), 2048, p=area / area.sum())
        uv = random.random((2048,2)); uv[uv.sum(1)>1] = 1-uv[uv.sum(1)>1]
        points = (triangles[chosen,0] + uv[:,:1]*(triangles[chosen,1]-triangles[chosen,0])
                  + uv[:,1:]*(triangles[chosen,2]-triangles[chosen,0]))
        # Spatial coverage instead of averaging away thin gripper geometry.
        indices = [int(np.argmax(np.linalg.norm(points-points.mean(0),axis=-1)))]
        distance = np.full(len(points), np.inf)
        for _ in range(samples_per_geometry-1):
            distance = np.minimum(distance, np.linalg.norm(points-points[indices[-1]],axis=-1))
            indices.append(int(distance.argmax()))
        rotation = np.empty(9); mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        local = points[indices] @ rotation.reshape(3,3).T + model.geom_pos[geom]
        name = model.geom(geom).name
        source_hashes[name] = hashlib.sha256(vertices.tobytes()+faces.tobytes()+model.geom_pos[geom].tobytes()+model.geom_quat[geom].tobytes()).hexdigest()
        surfaces.extend(dict(link=names.index(body), xyz=point.tolist()) for point in local)
    if not surfaces:
        raise ValueError('no robot geometry found')
    result = dict(source='robosuite 1.4.1 fixed Panda/PandaGripper collision meshes only; no scene or episode states',
                  samples_per_geometry=samples_per_geometry, geometry_sha256=source_hashes, points=surfaces,
                  limitation='finite surface samples for learned interaction features, not a complete collision certificate')
    output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(points=len(surfaces), geometries=len(source_hashes), output=str(output))))

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--description',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); export(args.description,args.output)
