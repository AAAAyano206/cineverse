#!/usr/bin/env python3
"""Rebuild Union30 driver and static ABI files from authorized archived inputs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


MANIFEST = Path(__file__).resolve().parents[1] / 'research/005/driver.json'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, expected):
    data = path.read_bytes()
    actual = sha256(data)
    if actual != expected:
        raise ValueError(f'{path}: got SHA-256 {actual}, expected {expected}')
    return data


def static_arrays(syntax, scan, settings, rollover, tread):
    defaults = next(node.value for node in syntax.body if isinstance(node, ast.Assign)
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'default')
    parameter_names = [keyword.arg for keyword in defaults.keywords]
    parameters = np.array([settings[name] for name in parameter_names], dtype=np.float64)
    curb = rollover.Curb(height=rollover.Curb.height + settings['height'])
    normals, bounds = tread.planes(curb, rollover.curb_geometry(curb))
    if settings['facets'] > 1:
        count = int(settings['facets'])
        adjacent_faces = [(0, 4), (1, 4), (2, 4), (3, 4), (0, 2), (0, 3), (1, 2), (1, 3)]
        extra = [normals[i] * a + normals[j] * (count - a)
                 for i, j in adjacent_faces for a in range(1, count)]
        normals = np.vstack([normals, extra])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        bounds = (rollover.curb_vertices(curb) @ normals.T).max(0)
    nodes = np.array(scan['nodes'])[:, :3].copy()
    nodes[:, 2] -= rollover.CG
    return dict(par=parameters, rim=tread.ring(), hub=tread.HUB.copy(),
                ns=normals, ds=bounds, nodes=nodes)


def verify_payload(arrays, fingerprint):
    for name, item in arrays.items():
        spec = fingerprint['arrays'][name]
        if (list(item.shape) != spec['shape'] or item.dtype.str != spec['dtype']
                or not item.flags.c_contiguous or not np.isfinite(item).all()
                or sha256(item.tobytes()) != spec['sha256_c_bytes']):
            raise ValueError(f'{name}: ABI shape, dtype, storage, or payload digest mismatch')


def replay(archive, model, engine, destination):
    manifest = json.loads(MANIFEST.read_text())
    archive_files = manifest['archive']['files']
    model_spec = archive_files['model']
    syntax = ast.parse(read_pinned(model, model_spec['sha256']), filename=str(model))
    source = {}
    for role in ('scan', 'solve', 'motion'):
        item = archive_files[role]
        source[role] = read_pinned(archive / item['path'], item['sha256'])
    settings = json.loads(source['solve'])
    expected_static = manifest['outputs']['static']
    expected_command = manifest['outputs']['command']
    if (settings['command_sha256'] != expected_command['sha256']
            or settings['metrics']['motion_sha256'] != archive_files['motion']['sha256']):
        raise ValueError('the solve receipt and manifest disagree')

    for path, item in manifest['engine']['files'].items():
        read_pinned(engine / path, item['sha256'])
    sys.path.insert(0, str(engine.resolve()))
    from cinematic_vehicle_dynamics import impact, rollover, tread
    from cinematic_vehicle_dynamics.contact import Driver

    abi = static_arrays(syntax, json.loads(source['scan']), settings, rollover, tread)
    verify_payload(abi, expected_static)
    destination.mkdir(parents=True, exist_ok=False)
    static_path = destination / expected_static['file']
    np.savez(static_path, **abi)
    read_pinned(static_path, expected_static['sha256'])

    # The historical module compiles the four-second kernel at import time.
    # Execute only its verified inputs() definition and drop the process-local cache decorator.
    driver_function = next(node for node in syntax.body
                           if isinstance(node, ast.FunctionDef) and node.name == 'inputs')
    driver_function.decorator_list = []
    context = dict(Driver=Driver, impact=impact, np=np, scratch=destination)
    code = compile(ast.Module(body=[driver_function], type_ignores=[]), str(model), 'exec')
    exec(code, context)
    started = time.monotonic()
    init, command = context['inputs'](settings['gain'])
    command_seconds = time.monotonic() - started
    verify_payload(dict(init=init, cmd=command), expected_command)
    command_path = destination / expected_command['file']
    read_pinned(command_path, expected_command['sha256'])

    # P0 poses are archived at float32 precision. Initial velocity is present only in the driver.
    from io import BytesIO

    with np.load(BytesIO(source['motion']), allow_pickle=False) as motion:
        teacher_pose = motion['teacher'][0, [*range(6), *range(10, 16)]].reshape(2, 6)
    driver_pose = init.reshape(2, 10)[:, :6].copy()
    driver_pose[:, 2] = (driver_pose[:, 2] + rollover.CG) - rollover.CG
    if sha256(teacher_pose.tobytes()) != manifest['p0']['archived_pose_sha256']:
        raise ValueError('archived P0 pose digest mismatch')
    if not np.array_equal(driver_pose.astype(teacher_pose.dtype), teacher_pose):
        raise ValueError('the rebuilt driver and archived P0 pose disagree')
    return {'command_sha256': expected_command['sha256'], 'static_abi_sha256': expected_static['sha256'],
            'p0_equal_fields': int(teacher_pose.size), 'driver_wall_seconds': command_seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-research', type=Path, required=True, help='archive research/ directory')
    parser.add_argument('--model', type=Path, required=True, help='frozen coupled code/model.py')
    parser.add_argument('--engine', type=Path, required=True, help='engine root with pinned Python modules')
    parser.add_argument('--output', type=Path, required=True, help='new output directory')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('--output must be a new directory')
    print(json.dumps(replay(args.archive_research, args.model, args.engine, args.output), indent=2))


if __name__ == '__main__':
    main()
