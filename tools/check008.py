"""Check the unaccepted 008 record. Optional checks use only the authorized prints."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from check007 import check, file_hash, read, road

TOOLS = Path(__file__).resolve().parent
BASE = TOOLS.parent / 'research' / '008'
OBS = ['73', '76', '80', '85', '90', '95']


def structure(rows):
    check([r['frame'] for r in rows] == list(range(69, 96)), 'roof interval')
    previous = 0
    for row in rows:
        p, e = row['permanent'], row['recoverable']
        check(previous <= p <= p + e <= 1., 'permanent damage')
        previous = p
        check(0 <= row['longest_link_error'] <= 1e-9 and
              row['smallest_link_projection_px'] > 0, 'joint')
        xy = row['belt_knee_rail_xy']
        check(len(xy) == 3 and all(len(leg) == 3 for leg in xy) and
              all(xy[0][i][0] < xy[1][i][0] < xy[2][i][0] for i in range(3)), 'node order')
        check(len(row['height_px']) == len(row['rest_height_px']) == 3 and
              all(0 < h <= h0 for h, h0 in zip(row['height_px'], row['rest_height_px'])),
              'window')
    check(rows[0]['drop_px'] == rows[0]['permanent'] == rows[0]['recoverable'] == 0,
          'early deformation')
    check(rows[6]['permanent'] == .8 and rows[6]['recoverable'] == .2 and
          all(row['permanent'] == .8 and row['recoverable'] == .02 for row in rows[10:]),
          'unloading')


def background(report):
    check(set(report) == {'control', 'candidate', 'revision'}, 'road versions')
    output = {}
    for name, rows in report.items():
        check(list(rows) == [str(f) for f in range(52, 69)], 'road interval')
        values = [abs(row['residual_px']) for row in rows.values()]
        check(all(v <= 1.5 for v in values), 'road deviation')
        output[name] = max(values)
    return output


def inspect_optics(report):
    pair = report['blind_pair_unblinded_A1']['frames']
    extra = report['post_review_008R_reusing_008_anchors']
    check('visual_review' not in extra and
          list(report['baseline_006_vs_007B']) == list(pair) == list(extra['frames']) == OBS,
          'sample selection')
    for f, row in extra['frames'].items():
        check('manual_review' not in row and row['control'] == pair[f]['control'] and
              row['candidate']['belt_chord_xy'] == pair[f]['candidate']['belt_chord_xy'],
              'review provenance')
        for trial in (row, pair[f]):
            a, b = trial['wheel_matches_rear_then_front']
            check(trial['wheel_matches_agree'] and a['candidate_minus_control_dx_dy_px']
                  == b['candidate_minus_control_dx_dy_px'], 'wheel alignment')


def verify(data):
    old = read(BASE.parent / '007/screening.json')
    src = read(BASE.parent / '006/screening.json')['final']
    check(data['source_sha256'] == src['sha256'] and
          data['prior_sha256'] == old['final']['sha256'], 'source')
    check(all(data[key] is False for key in ('joint_acceptance', 'post_review_blind',
              'solver_driven', 'added_sparks')) and data['model_stills_only'] is True, 'scope')
    check(data['columns'] == {'P4': 'control', 'U9': 'candidate'}, 'blind key')
    for name in ('protocol.md', 'blind.json', 'sealed.md', 'states.json', 'road.json', 'optics.json'):
        check(file_hash(BASE / name) == data['documents'][name], name)
    runs = data['attempts']
    jobs = [r['reservation'] for r in runs]
    check([r['mode'] for r in jobs] == ['control', 'candidate', 'replay', 'detail', 'candidate']
          and all(j['attempt'] == i and j['source'] == src['sha256']
                  for i, j in enumerate(jobs, 1)), 'budget')
    base, trial, replay, detail, revision = runs
    check(all('post_review' not in j for j in jobs[:-1]) and
          jobs[-1]['post_review'] == 'transmitted light only', 'post-review order')
    for stem in ('finish007', 'shell007', 'impact007', 'cabin008', 'matte008', 'cage008', 'finish008'):
        check(file_hash(TOOLS / (stem+'.py')) == jobs[-1]['scripts'][stem], stem)
    for r in (base, trial, replay, revision):
        check(all(r['video'][k] == src[k] for k in ('size', 'frames', 'video_rate',
                  'duration_seconds', 'first_pts_seconds', 'last_pts_seconds', 'pts_zero_based_uniform',
                  'pts_strictly_increasing', 'unique_decoded_frames', 'video_only')), 'clock')
        check(r['audio_packet_clock_sha256'] == old['audio_packet_clock_sha256'], 'sound')
        check(len(r['encoder_input_sha256']) == 96, 'frame count')
    tag = base['metadata_repair']
    check(tag['output_hash'] == base['video']['sha256'] and tag['decoded_clock_pixels_packets_unchanged']
          and base['rows_recovered_from_same_source'], 'control metadata')
    for r in (trial, revision):
        check([i for i, (a, b) in enumerate(zip(base['encoder_input_sha256'], r['encoder_input_sha256']))
               if a != b] == list(range(70, 96)), 'treatment interval')
    check(trial['video'] == replay['video'] and jobs[1]['scripts'] == jobs[2]['scripts'] and
          trial['encoder_input_sha256'] == replay['encoder_input_sha256'] and
          trial['video']['sha256'] != revision['video']['sha256'], 'replay')
    v = detail['video']
    check(jobs[3]['references'] == [base['video']['sha256'], trial['video']['sha256']]
          and detail['source_frames'] == [60, 95] and detail['playback_factor'] == .25
          and v['unique_decoded_frames'] == v['frames'] == 36 and v['video_only']
          and v['video_rate'] == '6' and v['duration_seconds'] == '6' and v['media_contract'],
          'detail')
    structure(read(BASE / 'states.json'))
    inspect_optics(read(BASE / 'optics.json'))
    return dict(joint_acceptance=False, blind_review='008 only', first_change=70,
                max_road_error_px=background(read(BASE/'road.json')))


def same_view():
    """Counterfactual diagnostic. Keep the peak shape as the camera changes."""
    import numpy as np
    from cabin008 import project
    from cage008 import REST, frame_nodes
    result = []
    peak_offset = frame_nodes(1.)[0][0] - REST[0]
    for f in range(75, 80):
        rest, actual, axes = project(f)
        n = np.array([-axes[0, 1], axes[0, 0]]) / np.linalg.norm(axes[0])
        held = rest + peak_offset @ axes

        def span(joints):
            return float((joints[1, 2] - joints[1, 0]) @ n)

        result.append(dict(frame=f, rest_b_px=round(span(rest), 5),
                           held_at_peak_b_px=round(span(held), 5),
                           actual_proxy_b_px=round(span(actual), 5),
                           recovery_b_px=round(span(actual)-span(held), 5)))
    return result


def local(data, source, previous, directory):
    from audit import media
    from finish007 import verify as movie
    from view007 import extract
    from cabin008 import aperture_stats
    from cage008 import pose

    files = ('Rainline-008-control', 'Cineverse-Rainline-008', 'replay',
             'Rainline-008-detail', 'Cineverse-Rainline-008R')
    paths = [directory/(n+'.mp4') for n in files]
    for i, (p, entry) in enumerate(zip(paths, data['attempts'], strict=True)):
        if i == 3:
            film, clock, _, _ = media(p, count=36, fps=6, size=(1536, 832), compare=True)
            check(film == entry['video'] and all(t*6 == i for i, t in enumerate(clock)), 'detail film')
        else:
            check(movie(source, p) == {k:entry[k] for k in ('video', 'audio_packet_clock_sha256')},
                  'print')
    check(paths[1].read_bytes() == paths[2].read_bytes(), 'byte replay')
    rows = [dict(pose(f)[3], **aperture_stats(f)) for f in range(69, 96)]
    check(rows == read(BASE/'states.json'), 'geometry replay')
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        samples = (('source', source, data['source_sha256']), ('old', previous, data['prior_sha256']),
                   *((name, paths[i], data['attempts'][i]['video']['sha256'])
                     for name, i in [('control', 0), ('candidate', 1), ('revision', 4)]))
        road_record = read(BASE/'road.json')
        for name, path, expected in samples:
            (root/name).mkdir()
            frames = extract(path, expected, root/name)
            if name in road_record:
                check(road(frames) == road_record[name], 'road replay')

        def run(script, *args):
            subprocess.run([sys.executable, '-B', TOOLS/script, *args], check=True, timeout=60)

        optics = read(BASE/'optics.json')
        run('optic008.py', '--source', root/'source', '--old', root/'old', '--out', root/'original')
        check(read(root/'original/measurements.json') == optics['baseline_006_vs_007B'], 'old peaks')
        for name, key, flags in [('candidate', 'blind_pair_unblinded_A1', []),
                                 ('revision', 'post_review_008R_reusing_008_anchors', ['--measure-only'])]:
            out = root/(name+'-measured')
            run('recheck008.py', '--control', root/'control', '--candidate', root/name, '--out', out, *flags)
            check(read(out/'final.json') == optics[key], 'wheel and peaks replay')
    return same_view()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prints', type=Path, nargs=3, metavar=('ORIGINAL', 'PREVIOUS', 'DIRECTORY'))
    parser.add_argument('--require-pass', action='store_true')
    args = parser.parse_args()
    data = read(BASE/'screening.json')
    report = verify(data)
    if args.prints:
        report['same_view_diagnostic'] = local(data, *args.prints)
    print(json.dumps(report, indent=2))
    if args.require_pass and not report['joint_acceptance']:
        sys.exit(1)
