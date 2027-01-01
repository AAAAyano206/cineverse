"""Blind contact sheets and local playback derivatives. Keep the key out of the review."""
from rgbd187 import *
from lab136 import SOURCE,PIN,frames
import secrets,sys,itertools,subprocess
def make(which):
    d=LOCAL/'panel'/which
    d.mkdir(parents=True,exist_ok=False)
    proto=PUB/'joint/protocol.md'
    assert sha(SOURCE)==PIN
    write(d/'reserve.json',dict(proto=sha(proto),script=sha(__file__),utc=time.time()))
    mapping={}
    if which=='A':
        a=[]
        for j,(f,b) in enumerate(frames(SOURCE,set(range(40,76))),1):
            x=cv2.resize(b[0:672,128:1120],(558,378),interpolation=cv2.INTER_AREA)
            cv2.putText(x,'%02d'%j,(6,26),0,.7,(236,236,236),2,cv2.LINE_AA)
            a.append(x);mapping[str(j)]=f
        for k in range(6):
            sheet=np.vstack([np.hstack(a[i:i+2]) for i in range(6*k,6*k+6,2)])
            assert cv2.imwrite(str(d/f'{k+1}.png'),sheet)
    else:
        rng=secrets.SystemRandom()
        for j,k in enumerate(range(0,27,5),1):
            seq=['real','one','four']
            rng.shuffle(seq)
            mapping[str(j)]=[TEST[k],seq]
            panels=[]
            for i,tag in enumerate(seq):
                x=cv2.imread(str(LOCAL/'rebuild/trial'/f'{TEST[k]}-{tag}.png'))
                if x is None:x=cv2.imread(str(LOCAL/'rebuild/repair'/f'{TEST[k]}-{tag}.png'))
                x=cv2.resize(x,None,fx=2,fy=2,interpolation=cv2.INTER_LINEAR)
                cv2.putText(x,f'{j}'+chr(65+i),(7,26),0,.75,(255,255,255),2,cv2.LINE_AA)
                panels.append(x)
            assert cv2.imwrite(str(d/f'{j}.png'),np.hstack(panels))
    write(d/'key.json',mapping)
    write(PUB/'joint'/f'{which}-pin.json',dict(key=sha(d/'key.json'),files={x.name:sha(x) for x in sorted(d.glob('*.png'))},ticket=json.loads((d/'reserve.json').read_bytes())))
if __name__=='__main__':
    assert sys.argv[1] in ('A','B')
    make(sys.argv[1])

