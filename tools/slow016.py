"""Re-time existing H.264 packets for inspection. No further rendering or encoding."""
from pathlib import Path
import argparse
import subprocess

from audit import media
from trial012 import BASE, write, require


def package(src,dest):
    dest.mkdir(exist_ok=True,parents=True)
    out=dest/'compare-quarter.mp4'
    subprocess.run(['ffmpeg','-hide_banner','-v','error','-xerror','-nostdin','-n',
                    '-i',str(src),'-map','0:v:0','-c','copy','-bsf:v',
                    'setts=pts=4*PTS:dts=4*DTS:duration=4*DURATION',
                    '-movflags','+faststart',str(out)],check=True)
    normal,slow=[media(p,count=120,fps=fps,size=(1728,704),compare=True)
                 for p,fps in ((src,24),(out,6))]
    for record in (normal[0],slow[0]):
        require(record['media_contract'] and record['unique_decoded_frames']==120,'timing')
    require(normal[2:]==slow[2:],'video packets or decoded pixels changed')
    require([4*t for t in normal[1]]==slow[1],'pts')
    write(dest/'slow.json',dict(source=normal[0]['sha256'],quarter_speed=slow[0]))
    print(out.name,slow[0]['sha256'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=BASE/'research/016/compare.mp4')
    parser.add_argument('--dest',type=Path,required=True)
    args=parser.parse_args()
    package(args.source,args.dest)
