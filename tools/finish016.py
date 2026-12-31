"""Fixed-asset crossover with two unseen cameras and an exact-cycle inspection reel."""
from trial012 import BASE, run, save, read, require, sha
import numpy as np
import cv2

from cloud011 import camera, SIZE
from field013 import Field, studio, ANGLES, board
from mount014 import coverage, region, MOUNT_DEPS
from tires015 import make
from spill013 import compare
from ownership016 import interior
from render011 import Movie, label, canvas, INK, LIGHT, TEAL, GOLD, GRAY, W, H

CAMERAS = [('A',57,12,ANGLES,(90,120)), ('B',139,6,(0,90,120,180),(90,120)),
           ('C',312,19,(0,270,300,180),(270,300))]
DEPS = MOUNT_DEPS + ['tools/'+x for x in ('tires015.py','ownership016.py','finish016.py',
                                           'audit.py','mask014.py')] + ['research/011/screening.json']
LARGE=(1280,704)


def sample(field,old,adjusted,work,out):
    references=read(BASE/'research/011/screening.json')['prints']
    rows=[]
    for name,az,el,angles,exposed in CAMERAS:
        cam=camera(az,el)
        for deg in angles:
            tag=str(deg) if name=='A' else f'{name}-{deg}'
            raw=field.render(deg,12,cam)
            field.keep=old
            before=field.render(deg,15,cam)
            field.keep=adjusted
            after=field.render(deg,16,cam)
            row=compare(field,deg,before,after)
            row.update(camera=name,az=az,el=el)
            for k,buf in [(11,raw),(15,before),(16,after)]:
                save(work/f'{k}-{tag}.png',studio(buf[0]))
            if name=='A':
                require(sha(work/f'11-{tag}.png')==references[f'scan-{deg}.png'],'011 regression')
            if deg in exposed:
                row['coverage']=[coverage(field,x,deg,cam) for x in (before,after)]
                ids=before[1]
                mask=region(field,deg,cam) & (ids>=0) & (ids<field.count)
                counts=np.bincount(ids[mask])
                row['contributors_015']=dict(affected=int(mask.sum()),distinct=int((counts>0).sum()),
                                              top_two=sorted(counts.tolist(),reverse=True)[:2])
                save(out/f'change-{name}-{deg}.jpg',board(
                     studio(before[0]),studio(after[0]),f'VIEW {name}   /   {deg:03} DEG',
                     '015   OVERLAPPING SAMPLES','016   CLEARED INTERIOR'))
            if deg==0 or deg==exposed[0] or (name=='A' and deg in (120,180,270)):
                save(out/f'pair-{name}-{deg}.jpg',board(
                     studio(raw[0]),studio(after[0]),f'VIEW {name}   /   {deg:03} DEG',
                     '011   ORIGINAL SCAN','016   SCAN + STRUCTURAL PROXY'))
            rows.append(row)
    return rows


def comparison(left,right,deg):
    frame=canvas(2*W)
    frame[76:76+H]=np.hstack([left,right])
    frame[76:76+H,W-1:W+1]=INK
    for x,k,name,col in [(0,'011','ORIGINAL SCAN',GOLD),(W,'016','SCAN + STRUCTURAL PROXY',TEAL)]:
        frame[26:51,x+32:x+38]=col
        label(frame,k,x+53,48,.78,col,2)
        label(frame,name,x+126,48,.77,LIGHT,2)
    y=H+120
    label(frame,f'ROLL   {deg:03} DEG',32,y+4,.76,LIGHT,2)
    cv2.line(frame,(270,y-4),(820,y-4),(84,76,70),2)
    for t in range(5):
        x=round(270+550*t/4)
        cv2.line(frame,(x,y-10),(x,y+2),GRAY,1)
    cv2.circle(frame,(round(270+550*deg/360),y-4),7,TEAL,-1,cv2.LINE_AA)
    label(frame,'CINEVERSE   /   CONTROLLED ROLL',W+32,y+1,.59,LIGHT)
    label(frame,'Neel Gajera   /   CC BY 4.0',2*W-314,y+1,.57,GRAY)
    return frame


def large_view(buf,background):
    rgb=buf[:,:,:3]+(1.-buf[:,:,3:])*background
    frame=np.ascontiguousarray(np.clip(rgb[:,:,::-1]*255+.5,0,255).astype(np.uint8))
    ink=(86,75,64)
    label(frame,'C I N E V E R S E     /     016',37,44,.59,ink,1)
    label(frame,'CONTROLLED ROLL     +     3D PROXY',LARGE[0]-382,44,.53,ink)
    label(frame,'Scan by Neel Gajera    /    CC BY 4.0',38,LARGE[1]-29,.49,ink)
    return frame


def movies(field,out):
    yy,xx=np.mgrid[-1:1:complex(LARGE[1]),-1:1:complex(LARGE[0])]
    bg=np.float32((.955-.085*xx**2-.064*yy**2-.047*yy)[:,:,None]*np.array([.952,.981,1.]))
    big=camera(size=LARGE)
    big[12]*=.956
    pair=Movie(out/'compare.mp4',W*2,24)
    solo=Movie(out/'roll.mp4',LARGE[0],24)
    first=None
    with pair,solo:
        for deg in range(0,360,3):
            left=studio(field.render(deg,12)[0])
            right=studio(field.render(deg,16)[0])
            large=large_view(field.render(deg,16,big,LARGE)[0],bg)
            if deg==0:
                first=left,right,large
            pair.write(comparison(left,right,deg))
            solo.write(large)
    last=(studio(field.render(360,12)[0]),studio(field.render(360,16)[0]),
          large_view(field.render(360,16,big,LARGE)[0],bg))
    closure=[int(cv2.absdiff(x,y).max()) for x,y in zip(first,last)]
    return closure,{m.path.name:m.audit(120) for m in (pair,solo)}


def test(out,scratch,scan):
    field=Field(scratch,scan)
    make(field)
    frozen=field.keep
    adjusted,count=interior(field)
    require(np.all(~adjusted|frozen),'restored excluded sample')
    rows=sample(field,frozen,adjusted,scratch,out)
    field.keep=adjusted
    closure,films=movies(field,out)
    pairs=[tuple(v['fraction'] for v in row['coverage']) for row in rows if 'coverage' in row]
    protective=[row['protected_mae'] for row in rows if row['deg']==0]
    gate=(len(pairs)==6 and all(b>=max(.90,a) for a,b in pairs) and len(protective)==3
          and max(protective)<=2 and max(i['loss'] for i in rows)<=.03 and not any(closure))
    return dict(removed=count,views=rows,closure_max_abs=closure,media=films,numeric_gate=gate,
                collision=False,measured_underside=False)


if __name__=='__main__':
    run(16,test,DEPS)
