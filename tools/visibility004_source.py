"""Reconstruct reduced per-ray measurements using the authorized Union30 snapshot."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from door_facing import read_facing, audit
from door_source import basis
from door_tracking import load
from kinematics import SHA, COUPLED, FUSION, recorded_view, require

EXTRA = "ef8844e8f2861300561725ee2140678303776aaf37093fe1167c25c0b21c4057"
CONTACT = "2026-12-30-contact/"
PARTS = "2026-12-29-world/scan/code/parts.py"
HUBS = np.array([[1.47, .775, -.25], [1.47, -.775, -.25], [-1.28, .775, -.25], [-1.28, -.775, -.25]])
OFFSET = np.array([0., 0., .56])


def checked_files(root, extra):
    files = {}
    manifest = (Path(__file__).resolve().parents[1]/"research/004/e/inputs.sha256").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == EXTRA, "extra manifest")
    expected = {name: digest for digest, name in (line.split() for line in manifest.decode().splitlines())}
    for name, digest in {**SHA, **expected}.items():
        path = root / name if (root / name).is_file() else extra / name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
        files[name] = path
    return files


def check_renderer(files, render):
    """Run only the five pinned text transforms in isolation, never the renderer."""
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        coupled = base / COUPLED / "code/render.py"
        coupled.parent.mkdir(parents=True)
        coupled.write_bytes(files[COUPLED+"code/render.py"].read_bytes())
        folder = base / CONTACT
        folder.mkdir()
        current = []
        for stem in ("build", "refine", "patch", "anchor", "nearest"):
            script = folder / (stem+".py")
            script.write_bytes(files[CONTACT+script.name].read_bytes())
            result = base / (stem+"_out.py")
            subprocess.run([sys.executable, "-IB", script, *current, result], cwd=base, check=True)
            if stem == "refine":
                result.write_text(result.read_text().replace("if not debug:enc=encoder",
                                                              "from stream30 import writer; enc=writer"))
            current = [result]
        require(hashlib.sha256(current[0].read_bytes()).hexdigest() == render["renderer"] ==
                json.loads(files[CONTACT+"near/render.json"].read_text())["renderer"], "renderer")


def rebuild(root, extra):
    files = checked_files(root, extra)
    render = json.loads(files[FUSION+"union30/render.json"].read_text())
    check_renderer(files, render)
    support = json.loads(files[FUSION+"union30/support.json"].read_text())
    classify = runpy.run_path(str(files[PARTS]))["classify_parts"]
    conditions = json.loads(files[FUSION+"memory.json"].read_text())
    archive = FUSION+"solver/shear10001/motion.npz"
    require(render["trajectory"] == conditions["trajectory"] == SHA[archive] and
            render["mode"] == "teacher" and conditions["delay"] == 0, "trajectory")
    events = {(e["token"], e["node"]): e for e in conditions["events"] if e["kind"] == "door"}
    require(len(events) == 14, "conditions")
    with np.load(files[archive], allow_pickle=False) as data:
        state = data["teacher"].astype(float)
        mounts = np.stack((data["mounts"], data["mounts_b"]), axis=1)
    with np.load(files[COUPLED+"inputs/camera.npz"], allow_pickle=False) as data:
        path = data["path"]
    camera = runpy.run_path(str(files[COUPLED+"code/camera.py"]))["project"]
    cameras, digest = [], hashlib.sha256()
    for p in range(480):
        eye, _, lens = camera(p, path)
        view = recorded_view(p, path, eye)
        digest.update(view.tobytes()+lens.tobytes())
        cameras.append((eye, view, lens))
    require(digest.hexdigest() == render["camera"], "camera receipt")

    facing = read_facing()
    require(audit(facing, False) == [20, 21], "001d holds")
    # A face of the curb beyond which the entire wheel is separated.
    along = np.array([np.cos(.7926187471506534), np.sin(.7926187471506534), 0.])
    origin = np.array([63.913088, -.495379, 0.])
    out = []
    for w in load():
        token = w["token"]
        for p, *row in w["rows"]:
            eye, view, lens = cameras[p]
            s = state[p]
            a, b = basis(s[3:6]), basis(s[13:16])
            center = s[:3]+OFFSET
            hubs = np.vstack(((HUBS+mounts[p, 0]) @ a.T+center, (HUBS+mounts[p, 1]) @ b.T+s[10:13]+OFFSET))
            for part, xy in zip(w["door"], row[4:], strict=True):
                n = part["node"]
                e = events[token, n]
                require(e["component"] == "A/left-door" and e["anchor"] == f"A/left-door/point-{n}" and
                        e["phase"] == "frozen" and abs(e["frozen_m"]-s[20]) < 1e-8, "condition identity")
                point = np.array(e["panel_point_m"])-OFFSET
                # Nominal rest-space classification, before moving the panel or wheels.
                f, left, z = point
                require(abs(left-.84) < 1e-8 and abs(z-support["door"][2]) < 1e-8 and
                        abs(f-support["door"][0]-(n-1)*.24) < 1e-8, "support coordinates")
                transform = [[.13637, 0, .99066], [.99066, 0, -.13637], [0, 1, 0]]
                sample = np.linalg.solve(transform, point)+[.086, -.085, .22]
                label = int(classify(sample[None])[0])
                radial = np.hypot(f+1.28, z+.56-.31)
                require(label == (1 if radial < .35 else 3), "historical parts rule")
                point[1] -= e["frozen_m"]*(1. if n == 1 else .65)
                target = center + a@point
                q = lens @ (view[:3, :3] @ target+view[:3, 3])
                cell = q[:2]/q[2]*[42/1536, 24/864]-.5
                require(q[2] > 0 and np.linalg.norm(cell-xy) < 1e-7, "reprojection")
                length = np.linalg.norm(target-eye)
                direction = (target-eye)/length
                key = list(map(str, [token, n, p]))
                old = facing[len(out)]
                require(old[:3] == key and abs(float(old[3])-length) < 1e-7 and
                        abs(float(old[5])+a[:, 1]@direction) < 1e-7, "ray/cosine")
                # Conservative line, not segment. The other six wheels are only culled.
                others = np.linalg.norm(np.cross(hubs[[0, 3, 4, 5, 6, 7]]-eye, direction), axis=1)
                values = [*(a.T @ direction), *((target-hubs[1:3]) @ a).ravel(), others.min(),
                          hubs[1:3, 2].min(), ((hubs-origin)@along).min()-.981118,
                          min(eye[0], target[0])-65.5, min(eye[2], target[2]), radial-.35]
                out.append(key+[f"{v:.10f}" for v in values])
    return out
