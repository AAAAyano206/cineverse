"""Strip method labels, randomize one column assignment per set and seal view hashes."""
from trial012 import BASE,WORK,write,sha,save,read,require
import argparse
import secrets
import cv2
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('number',type=int,choices=[14,15,16])
    n=p.parse_args().number
    key=f'{n:03}'
    rows=[(str(a),str(a)+' DEG') for a in (0,45,90,120,150,180,270)]
    groups=[str(n-1),str(n)] if n!=16 else ['11','16']
    if n==16:
        rows=[(str(a),str(a)+' DEG') for a in (0,45,90,120,150,180,270)]
        rows += [(f'{i}-{a}',f'{i} / {a} DEG') for i in ('B','C') for a in (0,90,120,180)]
    d=WORK/key
    folder=d/'blind'
    folder.mkdir(exist_ok=False)
    run='candidate' if read(d/'candidate/receipt.json')['status']=='complete' else 'repair'
    samples=d/run
    columns=secrets.SystemRandom().sample(['V3','P8','H9','F6','D5','T4','L7','Q2'],2)
    secrets.SystemRandom().shuffle(groups)
    write(folder/'key.json',dict(zip(columns,groups)))
    manifest={}
    for i,(tag,caption) in enumerate(rows,1):
        imgs=[cv2.imread(str(samples/f'{g}-{tag}.png')) for g in groups]
        require(all(x is not None for x in imgs),'missing source frame')
        w=imgs[0].shape[1]
        pair=cv2.copyMakeBorder(np.hstack(imgs),60,0,0,0,cv2.BORDER_CONSTANT,value=(28,26,24))
        for j,c in enumerate(columns):
            cv2.putText(pair,c+'     /     '+caption,(26+j*w,40),cv2.FONT_HERSHEY_SIMPLEX,
                        .78,(230,230,230),2,cv2.LINE_AA)
        out=folder/f'v{i:02}.jpg'
        save(out,pair)
        manifest[out.name]=dict(view=tag,sha256=sha(out))
    write(folder/'manifest.json',dict(columns=columns,frames=manifest))

if __name__=='__main__':
    main()
