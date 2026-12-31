"""Repeat the frozen belt-strip diagnosis on the round 008 control and candidate."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from optic008 import analyze, frame_overlay, read, ribbon_image, sensitivity, stats


# Each chord follows the chrome line at the doors, with independently read endpoints.
# Each pair of wheel centers identifies an unchanged high-contrast textured patch.
FRAMES = {
    73: (((375, 279), (497, 305)), ((375, 290), (497, 316)), ((323, 228), (551, 266))),
    76: (((356, 260), (469, 287)), ((356, 273), (469, 299)), ((320, 208), (508, 246))),
    80: (((341, 244), (445, 273)), ((341, 256), (445, 285)), ((319, 190), (490, 226))),
    85: (((331, 220), (422, 254)), ((331, 232), (422, 266)), ((313, 169), (467, 217))),
    90: (((329, 220), (405, 250)), ((329, 231), (405, 262)), ((310, 165), (445, 211))),
    95: (((325, 209), (392, 240)), ((325, 220), (392, 251)), ((309, 155), (425, 201))),
}

MANUAL = {
    73: (
        "饰条偏暗并在B柱一带断续。附加亮脊多跟随更靠路侧的后窗弧边和顶框。"
        "局部有两条细描边混在一起，遮挡处的单条亮脊归属较弱。"
        "前窗靠车顶一侧已变浅，接触开端的后窗变形较难读。"
    ),
    76: (
        "门腰亮线与较靠路面的收窄窗缘可分开追踪，部分窗缘靠得很近。"
        "与对照按车轮配准后，后窗斜边、折弯的B柱和近侧窗缩窄仍然可辨。"
    ),
    80: (
        "门腰主线连续。短次脊出现在后窗斜边、窗框折弯邻近处或镜座一侧。"
        "两窗在B柱附近明显变浅，靠顶侧轮廓收束成一条低矮的边。"
    ),
    85: (
        "门腰亮线基本平顺，B柱附近有短小次峰。"
        "玻璃开口仍偏浅，B柱弯折有清晰但显得偏锐的描边。"
    ),
    90: (
        "可见连续门腰主线与下侧的折形窗框，未见长段并行饰条。"
        "B柱折弯和较浅窗形仍可见，水雾部分覆盖车顶。"
    ),
    95: (
        "门腰主线连续，局部高亮来自门板反射和相邻窗框。"
        "末帧水雾中仍可见变浅窗形和B柱折弯，末端真实轮廓部分被遮挡。"
    ),
}


def wheel_match(control, candidate, point):
    x, y = point
    half = 14
    search = 24
    template = control[y - half:y + half + 1, x - half:x + half + 1]
    region = candidate[
        y - half - search:y + half + search + 1,
        x - half - search:x + half + search + 1,
    ]
    response = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, correlation, _, (best_x, best_y) = cv2.minMaxLoc(response)
    return {
        "control_center_xy": point,
        "candidate_minus_control_dx_dy_px": (best_x - search, best_y - search),
        "normalized_correlation": round(correlation, 4),
    }


def paired_crop(views, shift, chords):
    back, front = chords
    x0, y0 = back[0] - 35, back[1] - 65
    x1, y1 = front[0] + 85, front[1] + 43
    dx, dy = shift
    control = views[0][y0:y1, x0:x1]
    candidate = views[1][y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    crop = np.hstack((control, candidate))
    return cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR)


def score(image, chord, out, role, frame):
    luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    stripe, centers, normal, primary, secondary = analyze(luma, chord)
    result = stats(primary, secondary, chord)
    result["belt_chord_xy"] = chord
    result["two_ridge_coverage_anchor_sensitivity"] = sensitivity(luma, chord)
    cv2.imwrite(
        str(out / f"recheck-{role}-{frame:02}.png"),
        frame_overlay(image, centers, normal, primary, secondary),
    )
    cv2.imwrite(
        str(out / f"recheck-ribbon-{role}-{frame:02}.png"),
        ribbon_image(stripe, primary, secondary),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, default=Path(".local/008/control"))
    parser.add_argument("--candidate", type=Path, default=Path(".local/008/candidate"))
    parser.add_argument("--out", type=Path, default=Path(".local/008/optic"))
    parser.add_argument("--measure-only", action="store_true",
                        help="Omit the historical 008 observations when testing another print.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "frame_basis": "Original zero-based 24 fps raster",
        "raster_wh": [1344, 768],
        "coordinates": "Native px; x right, y down. Chords from rear to front.",
        "detector": "Frozen luminance ridge detector, middle 60% of the manually set belt chord.",
        "visual_review": {
            "crush": "Visible in matched crops with clear glass opening loss in F76–85.",
            "belt_ripple": (
                "No clear 007B-like continuous duplicate belt observed. In F73/F76 the "
                "high raw dual-ridge coverage includes adjacent roof/glazing boundaries; "
                "the detector cannot identify them by component."
            ),
            "residual_shape": "Flattened side glass outline and B-pillar bend remain visible at F95.",
            "issue": (
                "Sharp roof/glass outlines remain, and spray obscures portions of the contour. "
                "Source contact start and rebound cannot be resolved confidently from these stills."
            ),
            "paired_crop_alignment": (
                "Foreground translations from both wheel patches agree at integer precision. "
                "Vehicle-aligned crops also shift the road and spray in the comparison."
            ),
        },
        "frames": {},
    }
    for frame, (control_chord, candidate_chord, wheel_points) in FRAMES.items():
        control = read(args.control, frame)
        candidate = read(args.candidate, frame)
        grays = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (control, candidate)]
        wheel_matches = [wheel_match(*grays, point) for point in wheel_points]
        shifts = [match["candidate_minus_control_dx_dy_px"] for match in wheel_matches]
        agrees = shifts[0] == shifts[1]
        if agrees:
            compared = paired_crop((control, candidate), shifts[0], control_chord)
            cv2.imwrite(str(args.out / f"recheck-paired-aligned-{frame:02}.png"), compared)
        result["frames"][frame] = {
            "control": score(control, control_chord, args.out, "control", frame),
            "candidate": score(candidate, candidate_chord, args.out, "candidate", frame),
            "wheel_matches_rear_then_front": wheel_matches,
            "wheel_matches_agree": agrees,
            "manual_review": MANUAL[frame],
        }
    if args.measure_only:
        del result["visual_review"]
        for row in result["frames"].values():
            del row["manual_review"]
    (args.out / "final.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
