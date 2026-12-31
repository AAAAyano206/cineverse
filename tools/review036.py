"""Embed the verified movie and one telemetry row per existing frame for offline review."""
import base64
import json
from pathlib import Path
from trial012 import BASE,read,sha,require

PUBLIC=BASE/'research/036'


def render():
    raw=read(BASE/'research/029/trajectory.json')
    video=PUBLIC/'runout.mp4'
    require(sha(video)==read(PUBLIC/'key.json')['sha256'],'source movie')
    series=[[round(v['speed']*3.6,2),round(v['roll']*180/3.141592653589793,2),
             round(v['crush']*1000,2),round(v['roof_flex']*1000,2)] for v in raw['frames']]
    page=Path(__file__).with_name('view036.html').read_text()
    page=page.replace('STILL_BYTES',base64.b64encode((PUBLIC/'frame-000.jpg').read_bytes()).decode())
    return page.replace('/*TRACK*/',json.dumps(series)).replace('MOVIE_BYTES',base64.b64encode(video.read_bytes()).decode())


if __name__=='__main__':
    (PUBLIC/'review.html').write_text(render())
