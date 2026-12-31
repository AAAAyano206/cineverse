"""Frozen out-of-view and time-domain tests, separated from material selection."""
from batch017 import launch,require,save,BASE,read
from finish024 import FINISH,neutral,calm,patina026
from shell021 import Skin,install,protected
from mount014 import coverage
from field013 import Field,studio,board
from cloud011 import camera
from render011 import Movie,label,canvas,W,H,INK,LIGHT,GOLD,TEAL,GRAY
import numpy as np
import cv2
import sys

HOLDOUT=[('D',104,9,[90,120]),('E',223,15,[270,300]),('F',38,23,[90,120])]
CONFIRM=FINISH+['confirm027.py']
DECISIONS=[f'research/{n:03}/metrics.json' for n in (24,25,26)]


def decorate(f):
    decisions=[read(BASE/key)['gate'] for key in DECISIONS]
    if decisions[0]:
        neutral(f)
        if decisions[1]:
            calm(f)
    if decisions[2]:
        patina026.apply(f)
    return decisions


def pair_fields(out,scratch,scan):
    paths=[scratch/'old',scratch/'new']
    for k in paths:
        k.mkdir()
    a,b=[Field(k,scan) for k in paths]
    for f in (a,b):
        install(f)
    flags=decorate(b)
    return a,b,Skin(scratch,b),flags


def screen(left,right,deg):
    im=canvas(2*W)
    im[76:76+H]=np.hstack((left,right))
    im[76:76+H,W-1:W+1]=INK
    for x,tag,text,col in [(0,'016','MIXED DEPTH',GOLD),(W,'027','BODY SHELL + MATERIALS',TEAL)]:
        im[24:52,x+30:x+36]=col
        label(im,tag,x+50,48,.8,col,2)
        label(im,text,x+126,48,.74,LIGHT,2)
    y=H+119
    label(im,f'{deg:03} DEG',30,y,.79,LIGHT,2)
    cv2.line(im,(220,y-6),(825,y-6),(80,78,70),2)
    cv2.circle(im,(round(220+605*deg/360),y-6),7,TEAL,-1,cv2.LINE_AA)
    label(im,'CINEVERSE   /   028',W+30,y,.64,LIGHT)
    label(im,'Scan by Neel Gajera   /   CC BY 4.0',2*W-393,y,.55,GRAY)
    return im


def test(n,out,scratch,scan):
    a,b,skin,flags=pair_fields(out,scratch,scan)
    if n==27:
        rows=[]
        for name,az,el,angles in HOLDOUT:
            cam=camera(az,el)
            for deg in (0,*angles):
                raw=a.render(deg,12,cam)
                left=a.render(deg,16,cam)
                right=skin.frame(deg,cam)
                row=dict(camera=name,az=az,el=el,deg=deg)
                if deg==0:
                    row['protected']=[protected(a,cam,raw,k) for k in (left,right)]
                else:
                    row['floor']=[coverage(b,k,deg,cam) for k in (left,right)]
                for tag,m in [('16',left),('27',right)]:
                    save(scratch/f'{tag}-{name}-{deg}.png',studio(m[0]))
                save(out/f'{name}-{deg}.jpg',board(studio(left[0]),studio(right[0]),
                     f'027   /   {name}   /   {deg} DEG','016   BASELINE','027   CANDIDATE'))
                rows.append(row)
        e=[r['protected'][1]['mae'] for r in rows if 'protected' in r]
        low=min(r['floor'][1]['fraction'] for r in rows if 'floor' in r)
        return dict(selection=flags,rows=rows,gate=max(e)<3 and low>=.9,
                    finding='新机位保护区差 '+'、'.join(f'{v:.3f}' for v in e)+f'，六处中央最低覆盖 {low:.2%}。')
    require(n==28,'round')
    diffs=[]
    previous=None
    with Movie(out/'comparison.mp4',W*2,24) as movie:
        for deg in range(0,361,3):
            imgs=[studio(a.render(deg,16)[0]),studio(skin.frame(deg)[0])]
            if previous is None:
                first=imgs
            else:
                diffs.append([float(cv2.absdiff(x,y).mean()) for x,y in zip(imgs,previous)])
            if deg<360:
                movie.write(screen(*imgs,deg))
            previous=imgs
    maximum=np.max(diffs,axis=0).tolist()
    seam=[int(cv2.absdiff(x,y).max()) for x,y in zip(first,imgs)]
    audit=movie.audit(120)
    return dict(selection=flags,steps=diffs,peak=maximum,seam=seam,film=audit,
                gate=maximum[1]<=1.2*maximum[0] and not any(seam),
                finding=f'相邻帧最大均差 {maximum[0]:.2f} → {maximum[1]:.2f}，闭合最大差 {max(seam)}。')


if __name__=='__main__':
    # The choice receipts are hashed in this source by their expected, frozen values.
    from trial012 import sha
    require([sha(BASE/k) for k in DECISIONS]==[
        '118242237afc095e7e27ec92d286b732d2a201d547809c444bd264ba924c1d9c',
        '91e7e6ff0659f74c9b823374d61a13244d2f6c526c7d4cb17b59c33590b54c27',
        '3616467c21edf66414aa020553dffde4c1fdc084473dd8da2f4d5018127890ee'],'selection')
    launch(test,CONFIRM)
