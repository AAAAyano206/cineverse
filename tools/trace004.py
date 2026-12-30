"""Post-hoc inspection of lateral separation in the two frozen false negatives."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parents[1]/"research/004/a"
TRACKS = BASE/"lateral.csv"
FIELDS = ["case","t_s","reference_m","model_m","constant_m"]
CASES = ("A05","A06")


def export(origin):
    report=json.loads((BASE/"report.json").read_bytes())
    def data(file, key):
        raw=(origin/file).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=report[key]:
            raise ValueError("wrong sealed trajectory")
        return json.loads(raw)["cases"]
    ref=data("reference.json","reference_sha256")
    pred=data("predictions.json","prediction_sha256")
    for name in CASES:
        tracks=[ref[name]["track"][::24],pred[name]["u_main"]["track"],pred[name]["constant_velocity"]["track"]]
        for i in range(41):
            values=[]
            for track in tracks:
                if len(track)!=41 or abs(track[i]["t_s"]-i/10)>1e-9:
                    raise ValueError("clocks")
                a,b=track[i]["chassis_xyz_m"]
                values.append(f"{b[1]-a[1]:.8f}")
            yield [name,f"{i/10:.1f}",*values]


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    with TRACKS.open() as f:
        data=list(csv.DictReader(f))
    with (BASE/"cases.csv").open() as f:
        first={r["case"]:float(r["reference_first_s"]) for r in csv.DictReader(f) if r["case"] in CASES}
    font=next(v for v in ("Hiragino Sans GB","PingFang SC","Noto Sans CJK SC") if v in font_manager.get_font_names())
    ink,muted="#182C41","#4E6575"
    colors=["#006B64","#BE421A","#566DA8"]
    plt.rcParams.update({"font.family":font,"font.weight":300,"text.color":ink,"font.size":12,
                         "xtick.color":muted,"ytick.color":muted})
    fig,axs=plt.subplots(1,2,figsize=(12,6),dpi=120)
    fig.subplots_adjust(left=.068,right=.965,bottom=.215,top=.67,wspace=.16)
    fig.text(.048,.89,"两次漏判中，Physon 在参考首触前已拉大两车横向间距",fontsize=21,weight=600)
    fig.text(.048,.802,"两车底盘原点的横向间距（米）",color=muted)
    for x,k,c in zip([.45,.63,.81],["MuJoCo 参考","Physon 车辆","匀速外推"],colors):
        fig.text(x,.802,k,color=c,weight=600)
    fig.text(.048,.06,"只放大前 1.5 秒。每 0.1 秒取原生对齐点，横向虚线为恒定间距。轮胎及保险杠之间的净空需另测。",color=muted)
    stamps=[]
    for ax,name in zip(axs,CASES):
        rows=[r for r in data if r["case"]==name][:16]
        ax.set(xlim=(-.02,1.53),ylim=(1.55,2.91),xticks=[0,.3,.6,.9,1.2,1.5],yticks=[1.6,1.9,2.2,2.5,2.8])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",color="#E0E7EE")
        ax.set_title(f'{name}    初始横向间距 {float(rows[0]["constant_m"]):.2f} m',
                     loc="left",fontsize=13,pad=14,color=ink,weight=600)
        ax.set_xlabel("时间（秒）",color=muted,labelpad=5)
        ax.axvline(first[name],color="#859AAB",lw=1,ls=":")
        ax.text(first[name]-.03,2.72,f"参考首触 {first[name]:.4f} s",ha="right",fontsize=10,color=muted)
        for i,k in enumerate(FIELDS[2:]):
            values=[float(r[k]) for r in rows]
            line,=ax.plot([],[],color=colors[i],lw=(2.5 if i<2 else 1.6),ls="-" if i<2 else "--",
                          marker="o" if i<2 else "",ms=4)
            stamps.append((line,values))
    clock=fig.text(.96,.90,"",ha="right",color=muted,fontsize=14)
    out.mkdir(exist_ok=False,parents=True)
    cmd=["ffmpeg","-v","error","-nostdin","-n","-filter_threads","1","-f","rawvideo","-pix_fmt","rgba",
         "-s","1440x720","-r","24","-i","-","-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p",
         "-crf","15","-movflags","+faststart",str(out/"lateral.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as process:
        with process.stdin:
            for j in range(16):
                for line,values in stamps:
                    line.set_data([x/10 for x in range(j+1)],values[:j+1])
                clock.set_text(f"{j/10:.1f} s")
                fig.canvas.draw()
                process.stdin.write(bytes(fig.canvas.buffer_rgba())*(12 if j!=15 else 36))
            clock.set_text("004-A")
            fig.savefig(out/"lateral.png",dpi=120)
    plt.close(fig)
    if process.returncode:
        raise ValueError("video encode")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sealed",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.sealed:
        if TRACKS.exists():
            with TRACKS.open() as stream:
                if list(csv.reader(stream)) != [FIELDS,*export(a.sealed)]:
                    raise ValueError("published table mismatch")
        else:
            with TRACKS.open("x",newline="") as stream:
                csv.writer(stream,lineterminator="\n").writerows([FIELDS,*export(a.sealed)])
    if a.output:
        draw(a.output)
