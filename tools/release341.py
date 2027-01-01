"""Torn recesses and short, shutter-integrated responses in the wet surface."""
from lab136 import cv2, np
from parts341 import PARTS, pose
from scrape337 import contact
from shutter341 import ramp, outline, row, response, kick
from fold077 import joints
from slide009 import sample
from math import exp

F=np.float32


def channel(b,f):
    if f<69:return
    edge=outline(f)
    edge=edge[edge[:,0].argmax():][::-1]
    nodes=joints(f)
    a,h,c=nodes[:,0,0]
    scale=sample(f)['scale']
    x0=int(h-22*scale);x1=int(c+42*scale)
    rail=lambda x:np.interp(x,*edge.T)
    y0=int(rail(x0)-43*scale)
    y1=int(rail(x1)+25*scale)
    if y1<=y0:return
    patch=b[y0:y1,x0:x1]
    y,x=np.mgrid[y0:y1,x0:x1].astype(F)
    u=F((x-h)/(c-h))
    # Two adjoining attachment points. The exposed channel stays in the
    # door's material coordinates when the viewing angle changes.
    y_edge=F(rail(x))
    inset=(y_edge-y)/scale
    s=u*65.
    depth=inset-9.5-1.65*np.sin(.14*s)+.39*np.sin(.72*s)
    trim=ramp((u+.04)/.10)*ramp((.95-u)/.16)
    torn=float(ramp((f-71.)/1.4))
    # Irregular torn metal from the window frame and the small end cap.
    open_slot=ramp((4.7-np.abs(depth))/1.7)*trim
    end=ramp((1.-((u-1.31+.009*(inset-10.))/.30)**2-((inset-9.+.89*np.sin(.55*s))/6.7)**2)*4.)
    cap=ramp((f-76.)/1.45)
    cover=np.maximum(open_slot*torn,end*cap)
    seat=np.exp(-((depth-.4)/1.53)**2)*trim*(1.-torn)
    scratch=np.exp(-((depth-4.)/.96)**2)*trim*torn
    rays=(.5+.5*np.sin(.42*s+np.sin(.734*s)))**2
    bevel=np.exp(-((np.abs(inset-10)-6.9)/.9)**2)*end*cap
    metal=seat*48.+(scratch+bevel)*(.22+.78*rays)*57.
    metal=cv2.GaussianBlur(F(metal),(0,0),.64)
    patch[:]=np.rint(np.clip(patch*(1.-.52*cover[...,None])+metal[...,None]*[1.05,1.,.85],
                             0.,255.)).astype(np.uint8)
    # Only lift the contact lip during a solved positive normal gap. The
    # suspension response in the rest of the image is already in load_shell.
    gap=response(f)[-1] if f>=70 else 0.
    if gap>.001:
        cx,cy=contact(f)
        l=int(cx)-146;t=int(cy)-62
        part=b[t:t+115,l:l+300]
        y,x=np.indices(part.shape[:2],dtype=F)
        dy=F(y+t-rail(x+l))
        weight=ramp((57.-abs(dy))/46.)*ramp((142.-abs(x-146.))/72.)
        part[:]=cv2.remap(part,x,y+F(65.*gap*weight),cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def hot(b,f):
    if f<70 or f>92:return
    impulse=sum(row(f)['impulse_Ns'])
    carried=sum(row(f-1)['impulse_Ns'])
    amount=min(1.,max(0.,(impulse+.24*carried-640.)/2160.))
    if amount<=.02:return
    p=contact(f)+kick(f)
    left=int(p[0])-209;top=int(p[1])-40
    plate=b[top:top+112,left:left+258]
    mat=np.zeros((112,258),np.uint8)
    rng=np.random.default_rng(7431+f)
    # Impulse-limited heating at two local scrapes, with short exposures.
    for _ in range(round(18*amount**.57)):
        dx=rng.exponential(19.)+rng.uniform(1.,6.)
        x=209.-dx
        y=42.+rng.normal(0.,1.22)+dx*rng.normal(.024,.085)
        streak=rng.uniform(4,34)
        col=(87+162*rng.random())*amount**.48*exp(-dx/77.)
        cv2.line(mat,(round(x*8),round(y*8)),
                 (round((x-streak)*8),round((y+rng.normal(.8,2.7))*8)),col,1,cv2.LINE_AA,3)
    glare=cv2.GaussianBlur(F(mat),(0,0),.84)
    spill=cv2.GaussianBlur(glare,(0,0),5.,sigmaY=3.)
    road=cv2.GaussianBlur(glare,(0,0),1.1,sigmaY=5.5)
    illum=.93*glare+.8*spill+.34*np.roll(road,7,axis=0)
    rgb=illum[...,None]*[.20,.64,1.54]
    plate[:]=np.clip(np.sqrt(F(plate)**2+rgb**2),0,255).astype(np.uint8)


def grounded(b,f):
    if not 72<=f<128:return
    for i,p in enumerate(PARTS[:2]):
        if f<p.birth+1:continue
        q,g,v,_,height=pose(p,f)
        l,t=np.maximum([0,0],np.int32(g.min(0))-[26,20])
        r,d=np.minimum([1344,768],np.int32(g.max(0))+[32,32])
        if l>=r or t>=d:continue
        road=b[t:d,l:r]
        hull=cv2.convexHull(np.int32(g-[l,t]+[1.,2.]))
        alpha=np.zeros((d-t,r-l),F)
        cv2.fillConvexPoly(alpha,hull,1.,cv2.LINE_AA)
        contact_shadow=cv2.GaussianBlur(alpha,(0,0),.92+height*13.)
        wide=cv2.GaussianBlur(alpha,(0,0),4.3+height*16.)
        dirt=(.59*contact_shadow+.32*wide)*exp(-height*5.1)
        close=np.zeros_like(alpha)
        # A shallow sheet of water spits out on impact and first rebound.
        age=f-p.birth-p.flight
        if age>=p.rebound:age-=p.rebound
        if 0.<=age<3.:
            rng=np.random.default_rng(3721+i)
            a,c=np.mean(g,0)-[l,t]
            for _ in range(17):
                x=a+rng.uniform(-17,8)-age*rng.uniform(1.,8.)
                y=c+rng.uniform(0.,5.)-rng.random()*age*(3-age)*3.
                cv2.line(close,(round(x),round(y)),(round(x-rng.uniform(1,7)),round(y+1)),
                         float(rng.uniform(29,98)*exp(-age*.66)),1,cv2.LINE_AA)
        sheet=cv2.GaussianBlur(close,(0,0),.76)
        road[:]=np.clip(road*(1.-dirt[...,None])+sheet[...,None]*[1.04,1.,.94],0,255).astype(np.uint8)
