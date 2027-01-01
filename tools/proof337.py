"""Development sprockets. Does not open a held-out frame for display."""
from lab136 import *
from slide009 import sample
import air337, scrape337
HOME=ROOT/'.local/b337'
PUB=ROOT/'research/337'
HELD={47,58,66,76,83,99,123,147,207}
def center(f):
    if f<=49:return (round(np.interp(f,[40,46,49],[692,670,613])),round(np.interp(f,[40,43,46,49],[448,447,412,340])))
    if f<69:return (round(np.interp(f,[50,57,68],[592,539,498])),round(np.interp(f,[50,53,68],[277,235,209])))
    if f<96:return (round(np.interp(f,[69,81,95],[492,466,440])),round(np.interp(f,[69,81,95],[270,224,207])))
    m=sample(f);return round(m['x']),round(m['y'])-63

def crop(b,f,w=550,h=298):
    x,y=center(f)
    return b[y-h//2:y+h//2,x-w//2:x+w//2].copy()

def preview(n):
    assert n in ('1','2','3') and sha(SOURCE)==PIN
    d=HOME/('dev'+n);d.mkdir(exist_ok=False)
    files=[Path(__file__),PUB/'protocol.md',Path(air337.__file__),Path(scrape337.__file__)]
    if n!='1':
        import damage337
        files.append(Path(damage337.__file__))
    need={45,49,54,56,60,64,71,73,74,78,85,94,104,115,127,160,186,215}
    assert not need & HELD
    dump(d/'ticket.json',dict(utc=utc(),inputs={p.name:sha(p) for p in files},source=PIN,frames=sorted(need)))
    begin=time.monotonic();rows=[]
    for f,b in frames(SOURCE,need):
        c=air337.apply(b.copy(),f)
        if n!='1' and f>=70:c=damage337.apply(c,f)
        cnt=scrape337.apply(c,f)
        page=crop(c,f,708 if f<58 else 566,332 if f<58 else 304)
        cv2.putText(page,str(f),(10,24),0,.67,(238,238,238),1,cv2.LINE_AA)
        put(d/f'{f}.jpg',page)
        rows.append([f,cnt,int(np.count_nonzero(np.any(c!=b,2)))])
    dump(d/'done.json',dict(s=time.monotonic()-begin,frames=rows))
    print(rows)
if __name__=='__main__':preview(sys.argv[1])
