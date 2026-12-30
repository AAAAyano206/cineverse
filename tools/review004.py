"""Local Union30 diagnostic. Display archived samples with no motion interpolation."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont
from audit import file_hash, media
from world004 import HERE, LOADS, intervals, restore

W,H = 1440,810
INK, PAPER, SECOND, LINE = "#0C1825","#F2F7FA","#AABECF","#314453"
COLORS=("#53CDD3","#F8B14F","#CB9DFF")
VIDEO="3a2c2f4d2d0902cc37409dae1e81404023bbf47b546044d982226b09086032c0"


@lru_cache(None)
def font(path, size):
    return ImageFont.truetype(path, size)


def compose(rows, typeface):
    base=Image.new("RGB",(W,H),INK)
    d=ImageDraw.Draw(base)
    def text(draw,x,y,s,size=21,color=PAPER,right=False):
        draw.text((x,y),s,font=font(typeface,size),anchor="rm" if right else "lm",fill=color)
    text(d,28,34,"CINEVERSE   /   004",23,"#65D6CA")
    text(d,299,34,"双车翻覆预演    ·    受力与净空复核",23)
    text(d,1412,34,"Union30    /    120 Hz  原始记录",19,SECOND,True)
    d.line((1077,68,1077,654),LINE,width=1)
    labels=("车间侧碰","轮墩接触","顶框受力")
    text(d,1102,95,"窗内载荷",24)
    text(d,1412,95,"千牛",18,SECOND,True)
    peaks=[max(x["load_N"][k] for x in rows) for k in LOADS]
    for j,k in enumerate(LOADS):
        y=145+j*61
        text(d,1102,y,labels[j],21,COLORS[j])
        d.rectangle((1102,y+20,1410,y+24),LINE)
        y=692+j*34
        text(d,28,y,labels[j],18,COLORS[j])
        d.rectangle((147,y-4,1411,y+4),LINE)
        for start,stop in intervals(rows,k):
            d.rectangle((147+start*1264/480,y-5,147+stop*1264/480,y+5),COLORS[j])
    for p in range(0,481,120):
        x=147+p*1264/480
        d.line((x,678,x,774),"#648197")
        text(d,x-8,789,str(p//120)+"s",15,SECOND)
    for y in (310,479,661):
        d.line((1102 if y<661 else 18,y,1412,y),LINE)
    for title,y in (("帧首永久变形",344),("帧首最低净空",514)):
        text(d,1102,y,title,24)
        text(d,1412,y,"毫米",18,SECOND,True)
    for title,y in (("左门",396),("顶框最大值",442),("顶框节点",567),("扫描表面",614)):
        text(d,1102,y,title,20,SECOND)
    def frame(i, rgb):
        r=rows[i]
        out=base.copy()
        out.paste(Image.frombytes("RGB",(1056,594),rgb),(0,67))
        draw=ImageDraw.Draw(out)
        text(draw,1040,34,f"P{i:03d}     {i/120:.3f} s",22,PAPER,True)
        for j,k in enumerate(LOADS):
            value=r["load_N"][k]
            y=145+j*61
            text(draw,1412,y,f"{value/1000:,.2f}",24,PAPER,True)
            if value>0:
                draw.rectangle((1102,y+20,1102+max(1,int(value*308/peaks[j])),y+24),COLORS[j])
        for field,y in (("door_mm",396),("max_roof_set_mm",442),("node_gap_mm",567),("scan_gap_mm",614)):
            v=r["A"][field]
            text(draw,1412,y,f"{v:,.2f}",23,"#FF876E" if v<-.001 else PAPER,True)
        x=147+i*1264/480
        draw.line((x,677,x,773),PAPER,width=3)
        return out.tobytes()
    return frame


def review(source,archive,output,typeface):
    src=source/"2026-12-30-fusion/union30/normal.mp4"
    if file_hash(src)!=VIDEO or not media(src,count=480,fps=120,size=(1536,864))[0]["media_contract"]:
        raise ValueError("source changed")
    record=json.loads((HERE/"receipt.json").read_text())["full"]
    rows=restore(archive,record["sha256"])["rows"]
    draw=compose(rows,typeface)
    output.mkdir(exist_ok=False, parents=True)
    normal,slow=output/"normal.mp4",output/"slow.mp4"
    ff=["ffmpeg","-v","error","-nostdin","-n","-filter_threads","1","-threads","1"]
    with ExitStack() as stack:
        reader=stack.enter_context(subprocess.Popen(ff+["-i",str(src),"-an","-vf","scale=1056:594",
            "-f","rawvideo","-threads","1","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE))
        writer=stack.enter_context(subprocess.Popen(ff+["-f","rawvideo","-s",f"{W}x{H}","-pix_fmt","rgb24",
            "-r","120","-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","16","-threads","2",
            "-pix_fmt","yuv420p","-movflags","+faststart",str(normal)],stdin=subprocess.PIPE))
        with reader.stdout,writer.stdin:
            for i in range(480):
                writer.stdin.write(draw(i,reader.stdout.read(1056*594*3)))
            if reader.stdout.read(1):
                raise ValueError("long source")
    if reader.returncode or writer.returncode:
        raise ValueError("diagnostic coding")
    subprocess.run(ff+["-i",str(normal),"-map","0:v","-c:v","copy","-bsf:v",
        "setts=pts=PTS*5:dts=DTS*5:duration=DURATION*5","-movflags","+faststart",str(slow)],check=True)
    a,b=[media(path,count=480,fps=hz,size=(W,H),compare=True) for path,hz in ((normal,120),(slow,24))]
    if not (a[0]["media_contract"] and b[0]["media_contract"] and a[2:]==b[2:] and
            b[1]==[5*t for t in a[1]]):
        raise ValueError("playback clocks")
    print(json.dumps([a[0],b[0]],indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--font",required=True)
    a=parser.parse_args()
    review(a.source,a.archive,a.output,a.font)
