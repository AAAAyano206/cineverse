"""Prepare anonymous columns locally. Never publish sheets or prints."""
from lab136 import (PRIVATE,SOURCE,HOLD,sha,frames,np,cv2,dump,put,Path,sys,utc)
from slide009 import sample
import json,secrets

GROUPS=((40,58,66),(72,83,91),(95,99),(123,147,173),(194,207))
def center(f):
    if f>=95:
        m=sample(f)
        return round(m['x']),round(m['y'])-71
    return {40:(676,438),58:(540,255),66:(516,250),72:(481,235),83:(450,213),91:(441,206)}[f]

def make(d,dest,choice):
    expect=json.loads((d/'result.json').read_bytes())['prints']
    video=d/'Rainline-136-master.mp4'
    if sha(video)!=expect[video.name]:
        raise ValueError('test print mismatch')
    dest.mkdir(parents=True,exist_ok=False)
    tag=['010','136'][::choice]
    dump(dest/'key.json',dict(columns=tag))
    ids=[f for group in GROUPS for f in group]
    if not HOLD<=set(ids):
        raise ValueError('incomplete holdout')
    source=[dict(frames(path,set(ids))) for path in (SOURCE,video)][::choice]
    files={}
    for i,group in enumerate(GROUPS,1):
        for label in ('W','C'):
            pairs=[]
            for f in group:
                x,y=center(f)
                w,h=(342,174) if f==40 else (270,153) if f<=72 else (231,128)
                images=[cv2.resize(row[f],(616,352),interpolation=cv2.INTER_AREA)
                        if label=='W' else row[f][y-h:y+h,x-w:x+w] for row in source]
                if label=='C':
                    images=[cv2.copyMakeBorder(p,(348-len(p))//2,(348-len(p))//2,
                        (684-p.shape[1])//2,(684-p.shape[1])//2,cv2.BORDER_CONSTANT,value=(18,18,18))
                        for p in images]
                pairs.append(np.hstack(images))
            path=dest/f'{label}{i}.png'
            if not cv2.imwrite(str(path),np.vstack(pairs)):
                raise ValueError(path)
            files[path.name]=sha(path)
    dump(dest/'manifest.json',dict(sha256=files,source=sha(SOURCE),master=sha(video),
        order=GROUPS,key=sha(dest/'key.json'),script=sha(Path(__file__).resolve())))

if __name__=='__main__':
    d=PRIVATE/'screen'/sys.argv[1]
    if sha(d/'result.json')!=sha(PRIVATE/'screen/replay/result.json'):
        raise ValueError('need identical print replay')
    make(d,PRIVATE/'auditor',secrets.choice([-1,1]))
