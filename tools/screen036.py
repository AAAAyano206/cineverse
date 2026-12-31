"""Read the finished movie. Prepare anonymous decoded stills or lossless slow inspection."""
import argparse
from pathlib import Path
import subprocess

from trial012 import sha,require,write
from audit import media

PICKS=[0,24,28,33,39,44,50,52,56,70,114,167]


def anonymous(src,d):
    folder=d/'blind'
    folder.mkdir(exist_ok=False,parents=True)
    filters='select='+r'+'.join('eq(n\\,'+str(i)+')' for i in PICKS)
    subprocess.run(['ffmpeg','-v','error','-xerror','-n','-nostdin','-i',str(src),
                    '-an','-vf',filters,'-fps_mode','passthrough','-threads','1','-q:v','2',
                    str(folder/'%02d.jpg')],check=True)
    names=sorted(folder.glob('*.jpg'))
    require(len(names)==12,'all stills')
    write(folder/'manifest.json',{p.name:sha(p) for p in names})
    write(d/'hidden.json',dict(sha256=sha(src),frames=dict(zip([p.name for p in names],PICKS))))


def slow(src,d):
    d.mkdir(exist_ok=True,parents=True)
    p=d/'runout-quarter.mp4'
    subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-n','-i',str(src),'-map','0:v:0',
                    '-map_metadata','-1','-c','copy','-bsf:v','setts=pts=4*PTS:dts=4*DTS:duration=4*DURATION',
                    '-movflags','+faststart','-metadata','comment=Camry by Neel Gajera, CC BY 4.0. Derived Cineverse study.',
                    str(p)],check=True)
    a,b=[media(f,count=168,fps=rate,size=(1024,576),compare=True)
         for f,rate in [(src,24),(p,6)]]
    require(b[0]['media_contract'] and b[2:]==a[2:] and b[1]==[4*t for t in a[1]],'timing')
    write(d/'slow.json',dict(source=sha(src),quarter_speed=b[0]))
    print('quarter',sha(p))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['blind','slow'])
    cli.add_argument('src',type=Path)
    cli.add_argument('folder',type=Path)
    opts=cli.parse_args()
    (anonymous if opts.mode=='blind' else slow)(opts.src,opts.folder)
