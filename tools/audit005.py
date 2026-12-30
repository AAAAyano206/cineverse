"""Offline read-only recomputation from documented binary telemetry layouts."""
import os
import argparse
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'

from pathlib import Path
import hashlib
import json
import numpy as np

threshold = -1e-6


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locations(mask):
    return np.flatnonzero(mask).tolist()


def trajectory(teacher, surface, nodes):
    pose = teacher[:, :20].reshape(480, 2, 10)
    _, pitch, roll = np.moveaxis(pose[:, :, 3:6], -1, 0)
    vertical = np.stack([np.sin(pitch), np.cos(pitch)*np.sin(roll),
                         np.cos(pitch)*np.cos(roll)], axis=-1)
    deformed = np.broadcast_to(nodes, (*surface.shape, 3)).copy()
    deformed[:, :, :, 2] -= surface
    heights = (pose[:, :, 2] + 0.56)[:, :, None] + (vertical[:, :, None, :] * deformed).sum(axis=-1)
    tilt = np.rad2deg(np.arccos(np.clip(vertical[:, :, 2], -1, 1)))
    return pose, tilt, heights


def path_length(pose, start):
    return float(np.hypot(*np.diff(pose[start:, 0, :2], axis=0).T).sum())


def at_extreme(array):
    return tuple(int(x) for x in np.unravel_index(array.argmin(), array.shape))


def summarize(data, hz, nodes, params, attachment):
    t = data['teacher']
    frame_roof, duty, loads, watch = (data[k] for k in ('roof', 'duty', 'loads', 'watch'))
    surface = np.concatenate((np.zeros((1, 2, 16)), frame_roof[:-1, :, :, 5]), axis=0)
    assert np.array_equal(surface, data['surface'])
    assert np.array_equal(data['cap'], frame_roof[:, :, :, 2])
    assert np.array_equal(data['cap'][1:], frame_roof[:-1, :, :, 3])
    assert np.array_equal(frame_roof[..., 3] + frame_roof[..., 4], frame_roof[..., 5])
    pose, tilt, heights = trajectory(t, surface, nodes)
    car_height = heights[:, 0]
    assert np.all(watch[:-1, 1] <= car_height[1:].min(axis=1)+1e-12)
    assert np.all(watch[:, 0] >= hz//120)
    assert not np.any(data['duty_b'][:, 0])
    peak = float(loads[:, 1].max())
    roof_events = locations(duty[:, 0] > 0)
    first = roof_events[0]
    full = duty[:, 0] == hz//120
    under_angle = tilt[:, 0] < 175.0
    last_failed = locations(~full | under_angle)[-1]
    old_prefix_path = path_length(pose, 340)
    rear = last_failed + 1
    peak_sample = at_extreme(-frame_roof[:, 0, :, 4])
    pr, site = peak_sample
    unloading = frame_roof[pr+1:, 0, site, 4]
    dropped = locations(unloading <= frame_roof[pr, 0, site, 4] - .001)
    if dropped:
        unloaded_frame = pr + 1 + dropped[0]
        drop = (frame_roof[pr, 0, site, 4] - frame_roof[unloaded_frame, 0, site, 4]) * 1000
    else:
        unloaded_frame = None
        drop = None
    axial_delta = ((frame_roof[:, 0, :, 3] - frame_roof[:, 0, :, 2])*
        (0.25*params[6]*attachment + 0.5*42500*(frame_roof[:, 0, :, 3] + frame_roof[:, 0, :, 2])))
    assert np.allclose(axial_delta, frame_roof[:, 0, :, 15], rtol=0, atol=1e-10)
    site_impulse = frame_roof[:, 0, :, 1].sum(axis=1)
    assert np.allclose(site_impulse, duty[:, 1], rtol=0, atol=1e-10)
    step_end_residual = np.abs(np.maximum(0., -vertical_from_tilt(tilt[1:,0]))[:, None] * frame_roof[:-1,0,:,6]
                               - frame_roof[:-1,0,:,9:12].sum(axis=-1))
    # Projection normally belongs to the pre-step pose for S/H, and to the
    # iterated end pose for I. Record a true end-pose residual explicitly.
    result = dict(events=[locations(duty[:, 2] > 0)[0], locations(loads[:, 0] > 0)[0], first],
        frame_minimum_mm=float(car_height.min()*1000), frame_minimum_at=at_extreme(car_height),
        frame_bad=len(locations(car_height.min(axis=1) < threshold)),
        all_car_frame_minimum_mm=(heights.min(axis=(0, 2))*1000).tolist(),
        step_observations=int(watch[:, 0].sum()), step_bad=int(watch[:, 3].sum()),
        step_minimum_mm=float(watch[:, 1].min()*1000), step_minimum_time=float(watch[watch[:, 1].argmin(), 2]),
        step_bad_duration_ms=float(watch[:, 4].sum()*1000), step_bad_windows=locations(watch[:, 3] > 0),
        max_iteration=int(watch[:, 5].max()), iteration_error=float(watch[:, 6].max()),
        windows_at_iteration_cap=locations(watch[:, 5] >= 48),
        min_tilt_p340_p385_deg=float(tilt[340:386,0].min()), last_angle_fail=locations(under_angle[first:])[-1]+first,
        nonfull_after_first=[p for p in range(first+1,480) if not full[p]],
        full_at_last_angle_fail=bool(full[locations(under_angle[first:])[-1]+first]),
        last_contact_loss=locations(~full)[-1], zero_contact_after_first=[p for p in range(first,480) if not duty[p,0]],
        slide_start=rear, slide_m=path_length(pose,rear), path_p340_to_p479=old_prefix_path,
        end_tilt_deg=float(tilt[-1,0]), silver_max_tilt_deg=float(tilt[:,1].max()),
        frame_door_max_mm=float(t[:,20].max()*1000), frame_door_last_change=locations(np.diff(t[:,20]) != 0)[-1]+1,
        lowest_elastic_mm=float(frame_roof[...,4].min()*1000), permanent_drops=int(np.count_nonzero(frame_roof[...,3] < frame_roof[...,2])),
        permanent_sites=int(np.count_nonzero(frame_roof[-1, 0, :, 3] > 0)),
        peak_set_mm=float(frame_roof[:,0,:,3].max()*1000),
        max_elastic_mm=float(frame_roof[pr,0,site,4]*1000), peak_elastic_at=[pr,site],
        unloading_frame=unloaded_frame, unloading_mm=drop,
        unsupported_plastic_steps=int(watch[-1,9]),
        plastic_increment_without_frame_impulse=int(np.count_nonzero((frame_roof[...,3] > frame_roof[...,2]) & (frame_roof[...,1] <= 0))),
        peak_n=peak, peak_frame=int(loads[:,1].argmax()), max_site_n=float(frame_roof[:,0,:,0].max()), impulse_ns=float(duty[:,1].sum()),
        plastic_j=float(axial_delta.sum()), axial_residual_n=float(frame_roof[:,0,:,12].max()),
        exported_end_axial_residual_n=float(step_end_residual.max()),
        cumulative_roof_chassis_work_j=float(watch[-1,7]), friction_dissipation_j=float(watch[-1,8]),
        last_frame_end_kinetic_plus_gravity_j=float(watch[-1,10:12].sum()),
        terminal_planar_speed_mps=float(np.linalg.norm(loads[-1,6:8])),
        active_time_ms=float(duty[:,0].sum()*1000/hz))
    # Largest angular departure from direct inversion during the common flight.
    return result


def vertical_from_tilt(tilt):
    return np.cos(np.deg2rad(tilt))


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,required=True)
    parser.add_argument("--driver",type=Path,required=True)
    parser.add_argument("--snapshot",type=Path,required=True)
    args=parser.parse_args()
    runs=args.runs
    abi=args.driver/"static-abi.npz"
    archive=args.snapshot/"2026-12-30-fusion"
    scan=args.snapshot/"2026-12-29-coupled/scan.json"
    assert digest(abi)=="6f912e473313ee7f369618abb9a4448be5bbb02a9a624e408e791e94fc99bcc5"
    assert digest(scan)=="129b2e6da82e016d1fe331882f2e84a9ea9723785220ef227ab43f867d9aa6c7"
    assert digest(archive/'solver/shear10001/solve.json')=="423e0e62cc57cf698ea224a364ac9c0238b57a15ead95518121130ac26ae4350"
    with np.load(abi, allow_pickle=False) as pack:
        nodes, params = pack['nodes'], pack['par']
    raw_nodes = np.array(json.loads(scan.read_text())['nodes'])[:,:3]
    raw_nodes[:, 2] -= .56
    assert np.array_equal(raw_nodes, nodes)
    attachment = np.array([1+.18*(i%4 in (0,3))+.12*(i//4 in (0,3)) for i in range(16)])
    summary, payload, receipts = {}, {}, {}
    for folder in sorted(runs.iterdir()):
        record = folder / 'receipt.json'
        if not record.is_file():
            continue
        case = folder.name
        r = json.loads(record.read_text())
        receipts[case] = r
        assert r['abi'] == digest(abi) and r['motion'] == digest(folder/'motion.npz')
        with np.load(folder/'motion.npz', allow_pickle=False) as pack:
            payload[case] = data = dict(pack)
        assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in data.values())
        summary[case] = summarize(data, r['hz'], nodes, params, attachment)

    assert set(receipts)=={'S4800','H4800','I4800','S9600','H9600','I9600','S4800r','I4800r'}
    old_path = archive/'solver/shear10001'
    old_meta = json.loads((old_path/'solve.json').read_text())
    assert old_meta['metrics']['motion_sha256'] == digest(old_path/'motion.npz')
    assert all(r['cmd'] == old_meta['command_sha256'] for r in receipts.values())
    assert len({r['proxy_base'] for r in receipts.values()}) == 1
    old = dict(np.load(old_path/'motion.npz', allow_pickle=False))
    old_pose, old_tilt, old_heights = trajectory(old['teacher'].astype(float), old['surface'], nodes)
    old_first = locations(old['duty'][:,0] > 0)[0]
    old_suffix = locations((old_tilt[:,0] < 175) | (old['duty'][:,0] != 40))[-1]+1
    summary['historical'] = dict(old_min_node=float(old_heights[:,0].min()*1000),
        old_min_node_at=at_extreme(old_heights[:,0]), old_first=old_first, old_suffix=old_suffix,
        old_slide=path_length(old_pose,old_suffix), old_phase_door_max_mm=float(old['teacher'][:,20].max()*1000))

    for case, cur in payload.items():
        method = case[0]
        control = 'S' + case[1:].rstrip('r')
        s = payload[control]
        common_frame = min(summary[case]['events'][-1], summary[control]['events'][-1])
        assert common_frame == min(locations((cur['duty'][:,0] != s['duty'][:,0]) | (cur['duty'][:,1] != s['duty'][:,1])) or [common_frame])
        inclusive = slice(0, common_frame+1)
        summary[case]['prefix'] = dict(last=common_frame,
            start_state_equal=all(np.array_equal(s[k][inclusive],cur[k][inclusive]) for k in ('mounts','mounts_b','surface','cap'))
              and np.array_equal(s['teacher'][inclusive,:25],cur['teacher'][inclusive,:25]),
            preceding_window_equal=all(np.array_equal(s[k][:common_frame],cur[k][:common_frame])
                 for k in ('loads','duty','duty_b','roof'))
                and np.array_equal(np.delete(s['watch'][:common_frame], [5,6], axis=1),
                                   np.delete(cur['watch'][:common_frame], [5,6], axis=1)),
            all_door_equal=np.array_equal(s['teacher'][:,20],cur['teacher'][:,20]))
        summary[case]['peak_ratio'] = summary[case]['peak_n'] / summary[control]['peak_n']
        summary[case]['slide_loss_m'] = summary[control]['slide_m'] - summary[case]['slide_m']
        summary[case]['terminal_xy_difference_m'] = float(np.linalg.norm(s['teacher'][-1,:2]-cur['teacher'][-1,:2]))
        # Differences in support and tilt in the excluded part of the baseline suffix.
        first = summary[control]['slide_start']
        end = summary[case]['slide_start']
        excluded = slice(first,end)
        _, tilts, _ = trajectory(cur['teacher'],cur['surface'],nodes)
        eligible_contact = cur['duty'][excluded,0] == receipts[case]['hz']//120
        eligible_tilt = tilts[excluded,0] >= 175
        summary[case]['first_window_impulse_ns'] = float(cur['duty'][common_frame,1])
        summary[case]['excluded_windows'] = dict(
            no_full_contact=int(np.count_nonzero(~eligible_contact)), low_tilt=int(np.count_nonzero(~eligible_tilt)),
            both=int(np.count_nonzero(~eligible_contact & ~eligible_tilt)),
            low_tilt_positions=[first+i for i in locations(~eligible_tilt)],
            last_not_full_p=summary[case]['last_contact_loss'], tilt_p385=float(tilts[385,0]), tilt_p386=float(tilts[386,0]))
        if case.endswith('r'):
            original = case[:-1]
            summary[case]['repeat'] = dict(bytes_equal=receipts[case]['motion'] == receipts[original]['motion'],
                arrays_equal=all(np.array_equal(v,payload[original][k]) for k,v in cur.items()))
    summary['historical']['old_events'] = [locations(old['duty'][:,2]>0)[0],locations(old['loads'][:,0]>0)[0],old_first]
    summary['historical']['same_float32_precontact_pose'] = np.array_equal(payload['S4800']['teacher'][:340,:25].astype(np.float32),old['teacher'][:340,:25])
    summary['historical']['same_float32_door_signal'] = np.array_equal(payload['S4800']['teacher'][:,20].astype(np.float32),old['teacher'][:,20])
    summary['receipt'] = dict(launches=len((runs/'attempts.jsonl').read_text().splitlines()),
        complete=len(receipts), cpu_s=sum(r['cpu_s'] for r in receipts.values()), wall_s=sum(r['wall_s'] for r in receipts.values()))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
