"""Camera controls and optional read-only checks of the local, restricted movies."""
import json
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "research/338"
LOCAL = ROOT / ".local/b338"
NUMERIC = find_spec("cv2") and find_spec("numpy")
if NUMERIC:
    import orbit338 as orbit
    import numpy as np
    from orbit338 import cv2


def read(path):
    return json.loads(path.read_bytes())


def decoded_motion(path):
    """Track fixed wheel/background patches in decoded video, ignoring cut boundaries."""
    movie = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    out = []
    pairs = [((514, 494), (846, 92)), ((882, 517), (602, 50)), ((645, 531), (198, 64))]

    def offset(a, b, c):
        return (c - a) / max(2 * (2*b - a - c), 1e-8)

    for shot, anchors in zip(orbit.SHOTS, pairs):
        pos = np.asarray(anchors, np.float32)
        history, scores, templates = [], [], []
        for i in range(shot[1]):
            ok, frame = movie.read()
            if not ok:
                raise ValueError("short video")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for n, (x, y) in enumerate(np.rint(pos).astype(int)):
                if not i:
                    templates.append(gray[y-25:y+26, x-25:x+26].copy())
                corr = cv2.matchTemplate(gray[y-33:y+34, x-33:x+34], templates[n],
                                         cv2.TM_CCOEFF_NORMED)
                _, score, _, (u, v) = cv2.minMaxLoc(corr)
                if not 0 < u < 16 or not 0 < v < 16:
                    raise ValueError(("search boundary", shot[0], n, i, u, v))
                pos[n] = (x + u - 8 + offset(*corr[v, u-1:u+2]),
                          y + v - 8 + offset(*corr[v-1:v+2, u]))
                scores.append(score)
            history.append(pos.copy())
        points = np.asarray(history)
        d = points[-1] - points[0]
        out.append(dict(key=shot[0], anchors=anchors, delta_xy_px=np.round(d, 3),
                        relative_px=round(float(np.linalg.norm(d[0]-d[1])), 3),
                        minimum_ncc=round(min(scores), 4),
                        peak_path_step_px=round(float(np.linalg.norm(
                            np.diff(points, axis=0), axis=2).max()), 3)))
    movie.release()
    return out


class PublicRecord(unittest.TestCase):
    def test_inventory(self):
        import hashlib
        ledger = read(PUBLIC / "results.json")
        split = read(ROOT / "research/336/split.json")
        for file, sha in ledger["inputs"].items():
            if file.startswith(".local/"):
                key = Path(file).stem.split("_")[-1]
                self.assertEqual(split["keys"][key], "dev")
            else:
                self.assertEqual(hashlib.sha256((ROOT / file).read_bytes()).hexdigest(), sha)
        self.assertEqual(hashlib.sha256((ROOT / "tools/orbit338.py").read_bytes()).hexdigest(),
                         ledger["repair"]["script"])
        for name in ("trial", "repair"):
            row = ledger[name]
            self.assertEqual(row["result"]["frame_count"], 144)
            self.assertEqual(row["result"]["fps"], 24)
            self.assertEqual(row["result"]["mp4_sha256"], row["replay_mp4_sha256"])
            self.assertEqual(row["result"]["decoded_sha256"], row["replay_decoded_sha256"])
            for shot in row["result"]["shots"]:
                self.assertEqual(split["keys"][shot["key"]], "dev")
                self.assertLess(shot["source_closure_px"], .01)
                self.assertGreaterEqual(shot["matched_ray_difference_px"], 4)


@unittest.skipUnless(NUMERIC, "optional local numerical checks")
class OrbitTests(unittest.TestCase):
    def test_closed_development_set_and_native_clock(self):
        self.assertTrue(set(s[0] for s in orbit.SHOTS) <= set(orbit.rgbd.DEV))
        self.assertEqual(sum(s[1] for s in orbit.SHOTS), 6 * orbit.FPS)
        for _, count, *_ in orbit.SHOTS:
            p = orbit.positions(count)
            self.assertGreater(np.diff(p).min(), 0.)
            np.testing.assert_allclose(p[[0, -1]], [-.5, .5])

    @unittest.skipUnless((ROOT / ".local/b336/sedan/frame_00195.json").exists(),
                         "requires local development camera files")
    def test_level_and_gate(self):
        for key, _, center, width, _ in orbit.SHOTS:
            cam = orbit.rgbd.camera(key)
            k, kt, level = orbit.calibration(cam, center, width)
            self.assertLess(abs((cam.R @ level)[1, 0]), 1e-6)
            q = np.array([orbit.W / 2 - .5, orbit.H / 2 - .5, 1.])
            src = k @ level @ np.linalg.inv(kt) @ q
            np.testing.assert_allclose(src[:2], np.array(center)*2-.5, atol=.01)

    def test_analytic_plane_translation(self):
        k = np.array([[1300., 0, 960], [0, 1300., 720], [0, 0, 1.]])
        ray = np.zeros((10, 16, 2), np.float32)
        ray[..., 0] = .2
        offset = np.array([.08, -.04, .05])
        plane = np.full((192, 256), .25, np.float32)
        uv = orbit.inverse_map(ray, k, offset, plane)
        np.testing.assert_allclose(uv[220, 340], [1220+1300*.07/4, 720-1300*.04/4], atol=.002)

    @unittest.skipUnless((LOCAL / "repair-replay.mp4").exists(), "requires all four local movies")
    def test_local_replay_and_decoded_tracks(self):
        ledger = read(PUBLIC / "results.json")
        self.assertEqual(orbit.inputs(), ledger["inputs"])
        for name in ("trial", "repair"):
            row = ledger[name]
            for run in (name, name+"-replay"):
                path = LOCAL / f"{run}.mp4"
                self.assertEqual(orbit.rgbd.sha(path), row["result"]["mp4_sha256"])
                self.assertEqual(orbit.decode(path), row["result"]["decoded_sha256"])
            for measured, expected in zip(decoded_motion(LOCAL / f"{name}.mp4"), row["tracks"]):
                self.assertAlmostEqual(measured["relative_px"], expected["relative_px"], delta=.2)


if __name__ == "__main__":
    unittest.main()
