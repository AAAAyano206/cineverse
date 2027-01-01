"""Local Foley revision. Add panel thump, tear, road rebounds to the locked mix."""
from lab136 import ROOT, np, sha, utc, dump
from parts341 import PARTS, SOURCE, PIN
from contact341 import solve
from pathlib import Path
import wave, time, subprocess, sys

RATE=48000
N=9*RATE
SPF=2000
HOME=ROOT/'.local/b341'


def cast():
    src=np.frombuffer(subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',
        str(SOURCE),'-vn','-ac','2','-ar','48000','-f','f32le','-']),'<f4')[:2*N].reshape(N,2)
    mix=src.astype('float64')
    extra=np.zeros_like(mix)
    rng=np.random.default_rng(834133)
    log=[]

    def hit(f,amp,at,materials,decay,noise,kind):
        t=np.arange(round(RATE*decay*6))/RATE
        burst=rng.standard_normal(t.size)
        rough=np.convolve(burst,np.hanning(13),mode='same')*.39
        if kind=='chip':rough=burst-np.roll(burst,1)
        if kind=='load':rough=np.convolve(rough,np.hanning(55)/9.,mode='same')
        x=noise*rough*np.exp(-3.5*t/decay)
        for hz,weight,rel in materials:
            # Rapid initial pitch movement and irregular resonances.
            phase=2*np.pi*hz*(t-.0007*np.exp(-t/.013))+rng.uniform(-.56,.56)
            x+=weight*np.sin(phase)*np.exp(-t/(decay*rel))
        x*=np.minimum(1,t/.00068)
        x=x*amp/np.max(np.abs(x))
        start=int(round(f*SPF))
        for i,g in enumerate([1.-at,1.+at]):
            a=start+round(max(0,1-g)*26)
            extra[a:a+len(x),i]+=x*np.sqrt(g)
        log.append([kind,round(f,4),round(float(amp),5),start])

    for entry in solve()[:17]:
        impulse=sum(entry['impulse_Ns'])
        if impulse>990:
            hit(entry['f']-.46,min(.32,impulse/14000.),-.14,
                [(49.,1.,1.),(86.,.62,.74),(153.,.29,.43),(267.,.38,.26)],
                .154,.66,'load')
    for p in PARTS:
        if p.kind=='glass':
            hit(p.birth+p.flight,.026+rng.uniform(.007,.032),rng.uniform(-.62,.12),
                [(rng.uniform(2100,4800),.65,.79),(rng.uniform(5800,7100),.28,.5)],.018,.34,'chip')
            continue
        metal=p.kind=='trim'
        tones=([(246,.63,.55),(693,.61,.92),(1620,.31,1.3),(2804,.16,.75)] if metal else
               [(141,1.,.71),(336,.6,.55),(1118,.27,.3)])
        hit(p.birth,.143,-.22,tones,.047,.84,'tear')
        for i,t in enumerate([p.flight,p.flight+p.rebound,p.flight+1.38*p.rebound]):
            hit(p.birth+t,[.19,.109,.05][i],(-.56 if metal else -.08)-i*.1,tones,
                (.072 if metal else .051)/(1+.32*i),.63,p.kind)
    # Only the short impact region has new material. The existing rain and
    # travelling vehicle remain at their original levels outside this window.
    mix+=extra
    assert np.max(np.abs(mix))<.99
    return mix,dict(events=sorted(log,key=lambda r:r[-1]),peak=float(np.max(abs(mix))),
        first=int(np.flatnonzero(extra[:,0])[0]),last=int(np.flatnonzero(extra[:,0])[-1]))


def main(mode):
    assert mode in ('sound','sound-repair') and sha(SOURCE)==PIN
    d=HOME/mode;d.mkdir(exist_ok=False)
    dump(d/'ticket.json',dict(utc=utc(),source=PIN,inputs={n:sha(ROOT/'tools'/n)
        for n in ('sound341.py','contact341.py','parts341.py')}))
    start=time.monotonic()
    try:
        mix,data=cast()
        dest=d/'final.wav'
        with wave.open(str(dest),'wb') as w:
            w.setparams((2,2,RATE,N,'NONE','not compressed'))
            w.writeframes(np.rint(mix*32767).astype('<i2').tobytes())
        data.update(sha256=sha(dest),seconds=round(time.monotonic()-start,4))
        dump(d/'done.json',data)
        print(data['sha256'],data['peak'],data['first'],data['last'])
    except BaseException as exc:
        dump(d/'error.json',dict(error=type(exc).__name__,elapsed=time.monotonic()-start))
        raise

if __name__=='__main__':main(sys.argv[1])
