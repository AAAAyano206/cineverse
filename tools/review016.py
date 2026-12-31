"""Standalone upright comparison. Embed the existing, digest-checked PNGs unchanged."""
from base64 import b64encode
import json
from pathlib import Path

from trial012 import BASE,read,require,sha

FOLDER=BASE/'research/016'


def render():
    template=Path(__file__).with_name('view016.html').read_text()
    rows=read(FOLDER/'trace.json')['stages']
    for r in rows:
        p=FOLDER/'upright'/(r['stage']+'.png')
        require(sha(p)==r['sha256'],'upright image')
        r['uri']='data:image/png;base64,'+b64encode(p.read_bytes()).decode()
    return template.replace('/*PLATES*/',json.dumps(rows,separators=(',',':')))


if __name__=='__main__':
    (FOLDER/'review.html').write_text(render())
