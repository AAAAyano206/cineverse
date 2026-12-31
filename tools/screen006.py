"""Conform an authorized local Full copy to a private four-second review print."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from audit import file_hash, media, probe
from kinematics import require

ROOT = Path(__file__).resolve().parents[1]
SOURCE = json.loads((ROOT / "research/001/media.json").read_bytes())["pairs"]["full"]["normal"]
# Untagged source decoded like the archived preview (limited-range 601).
# Fixed monotone curves, diffuse only the highlights. No temporal/geometric edits.
GRADE = """[0:v]scale=in_color_matrix=bt601:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd,format=gbrp16le,curves=interp=pchip:r='0/.012 .035/.035 .10/.087 .20/.188 .36/.401 .58/.677 .80/.902 1/1':g='0/.017 .035/.047 .10/.110 .20/.225 .36/.432 .58/.686 .80/.891 1/.985':b='0/.024 .035/.059 .10/.133 .20/.254 .36/.457 .58/.681 .80/.857 1/.965',
split[body][hot];
[hot]curves=interp=pchip:all='0/0 .53/0 .79/.034 1/.13',
gblur=sigma=12:steps=3[glow];
[body][glow]blend=all_mode=addition,
scale=out_color_matrix=bt709:in_range=pc:out_range=tv:flags=bicubic+accurate_rnd,format=yuv444p,
unsharp=5:5:0.24:3:3:0,noise=c0s=2:c0f=t+u:c0_seed=129,format=yuv420p,setsar=1[v]""".replace("\n", "")


def ffmpeg(*args):
    return subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror",
                           "-n", *args], check=True, timeout=90, capture_output=False)


def picture(source, output):
    require(file_hash(source) == SOURCE["sha256"], "expected verified Full source")
    ffmpeg("-threads", "1", "-i", source, "-filter_complex_threads", "1", "-filter_complex", GRADE,
           "-map", "[v]", "-map_metadata", "-1", "-fps_mode", "passthrough", "-an",
           "-c:v", "libx264", "-preset", "slow", "-crf", "13", "-threads", "2",
           "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-pix_fmt", "yuv420p", "-movflags", "+faststart", output)
    info = media(output, count=96, fps=24, size=(1344, 768), compare=True)[0]
    require(info["media_contract"] and info["unique_decoded_frames"] == 96, "picture clock")


def check(picture_path, sound, output):
    before, pts, pkts, decoded = media(picture_path, count=96, fps=24, size=(1344,768), compare=True)
    print_info, final_pts, final_pkts, frames = media(output, compare=True)
    require(before["media_contract"] and before["unique_decoded_frames"] == 96, "invalid intermediate")
    require(pts == final_pts and frames == decoded and pkts == final_pkts, "picture changed at mux")
    video, audio = probe(output, "-show_streams")["streams"]
    require(video["codec_name"] == "h264" and video["pix_fmt"] == "yuv420p"
            and video["color_space"] == "bt709" and video["color_transfer"] == "bt709"
            and video["color_primaries"] == "bt709" and video["color_range"] == "tv", "video format")
    require(audio["codec_name"] == "aac" and audio["channels"] == 2
            and audio["sample_rate"] == "48000", "audio format")
    require(all(int(s["start_pts"]) == 0 and
                Fraction(s["time_base"]) * int(s["duration_ts"]) == 4 for s in (video, audio))
            and print_info["container_duration_seconds"] == "4", "A/V duration")
    ffmpeg("-threads", "1", "-i", output, "-map", "0:v", "-map", "0:a", "-f", "null", "-")
    return dict(source_sha256=SOURCE["sha256"], solver_driven=False, sound_sha256=file_hash(sound),
                picture_sha256=before["sha256"], final=print_info, mux_preserves_video=True,
                codec="H.264 / AAC-LC", audio_hz=48000, channels=2, samples_per_channel=192000,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"],text=True).splitlines()[0].split()[2])


def finish(picture_path, sound, output):
    track, = probe(sound, "-show_streams")["streams"]
    require(track["channels"] == 2 and track["sample_rate"] == "48000" and
            int(track["duration_ts"]) * Fraction(track["time_base"]) == 4, "wrong sound master")
    ffmpeg("-threads", "1", "-i", picture_path, "-i", sound, "-map", "0:v", "-map", "1:a",
           "-map_metadata", "-1", "-c:v", "copy",
           "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
           "-c:a", "aac", "-b:a", "256k",
           "-metadata", "title=Cineverse | 雨线", "-movflags", "+faststart", output)
    return check(picture_path, sound, output)


def alignment(source, sound, output):
    """Private media audit. Compare every output frame to all 96 source frames."""
    import numpy as np

    def decode(path, *args):
        return subprocess.check_output(["ffmpeg", "-nostdin", "-threads", "1", "-v", "error",
                                       "-xerror", "-i", path, *args, "-"], timeout=90)

    def luma(path):
        buf = decode(path, "-an", "-filter_threads", "1", "-vf", "scale=168:96:flags=area,format=gray",
                     "-threads", "1", "-f", "rawvideo")
        y = np.frombuffer(buf, dtype=np.uint8).reshape(96,168*96).astype(float)
        y -= y.mean(1)[:,None]
        return y / np.sqrt((y*y).sum(1))[:,None]

    def pcm(path):
        raw = decode(path, "-vn", "-ac", "2", "-ar", "48000", "-f", "s16le")
        return np.frombuffer(raw, dtype="<i2").reshape(192000,2).astype(float)

    def correlation(a, b):
        return (a*b).sum() / np.sqrt((a*a).sum() * (b*b).sum())

    cc = luma(output) @ luma(source).T
    a, b = pcm(sound), pcm(output)
    lag = [correlation(a[128:-128], b[128+i:len(a)-128+i]) for i in range(-120,121)]
    require((cc.argmax(1) == np.arange(96)).all(), "frame order or nearest match")
    require(np.argmax(lag) == 120 and max(lag) > .99, "AAC clock or content mismatch")
    return dict(min_aligned_correlation=round(float(np.diag(cc).min()),6),
                master_correlation=round(float(max(lag)),6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("picture", type=Path)
    parser.add_argument("--sound", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reuse-picture", action="store_true")
    parser.add_argument("--verify", action="store_true", help="verify existing print without encoding")
    args = parser.parse_args()
    if bool(args.sound) != bool(args.output):
        parser.error("supply both --sound and --output to make a screening copy")
    if args.verify and not args.output:
        parser.error("verification requires both tracks and the finished print")
    if args.reuse_picture or args.verify:
        require(file_hash(args.source) == SOURCE["sha256"], "wrong source")
        require(file_hash(args.picture) == json.loads((ROOT / "research/006/blind.json").read_bytes())
                ["picture_sha256"], "wrong screening picture")
    else:
        picture(args.source, args.picture)
    if args.verify:
        ref = json.loads((ROOT / "research/006/screening.json").read_bytes())
        actual = check(args.picture, args.sound, args.output)
        for key in ("source_sha256","sound_sha256","picture_sha256","final"):
            require(actual[key] == ref[key], "changed screening copy " + key)
        for key, value in alignment(args.source, args.sound, args.output).items():
            require(value == (ref["sound_check"] | ref["grade_check"])[key], key)
        print("Verified 96 ordered frames and 192000 stereo sample pairs")
    elif args.output:
        print(json.dumps(finish(args.picture, args.sound, args.output), indent=2))
