"""Anchored ruptures and the first moments of water displacement."""
from shell344 import Wreck,bell
from mesh340 import uv,F,cv2,np,smooth,W,H
from contact342 import project,parts,EYE

def finish(spec):
    name,birth,x0,y0,*_=spec
    # Orientation and size from the five existing window, lamp and trim mounts.
    half,slope,r,offset={'rail':(53,-.39,5,5),'valance':(32,-.64,8,-4),
        'lamp':(29,.17,6,-8),'sill':(31,-.47,4,11),'clip':(22,-.35,3,15)}[name]
    rng=np.random.default_rng(4400+birth)
    roi=np.s_[y0-40:y0+42,x0-half-10:x0+half+10]
    y,x=np.mgrid[roi].astype(F)
    x-=x0
    y-=y0
    u=x/half
    rough=rng.standard_normal(x.shape,dtype=F)
    ridge=y-offset-slope*x+np.sin(x*.19)+1.5*np.sin(.094*x)+.44*rough
    ends=smooth((1.07-abs(u))/.26)
    slot=smooth((r+.5-ridge)/2.)*smooth((ridge+r+2.)/2.)*ends
    # A narrow broken strip before separation. After release, leave the torn
    # ends, intermittent aluminium and dark liner at that same texture position.
    edge=ends*bell((ridge+r+1.)/1.6)
    tear=slot*(.68+.22*bell((ridge+2.)/3.))
    tabs=bell((u-.58)/.092)+bell((u+.68)/.12)
    strip=slot*bell((ridge-.41)/3.)*(.54+.17*np.cos(.31*x)+.1*rough)
    return birth,roi,tear,edge*(.64+.22*np.sin(x*.31)+.13*rough),tabs*slot,strip

class Anchored(Wreck):
    def __init__(self,*a):
        super().__init__(*a)
        self.joints=[finish(s) for s in parts() if s[-1]!=3]
        self.tag=None

    def texture(self,m):
        f=m['time']*24
        if self.tag==f:return self.layer
        tex=super().texture(m).copy()
        for birth,roi,tear,edge,tabs,strip in self.joints:
            peel=float(smooth((f-birth+2.8)/4.3))
            cut=float(smooth((f-birth+.38)/1.45))
            if birth==22:
                metal=F([18.,23.,92.])
            else:
                metal=F([109.,104.,98.]) if birth==5 else F([59.,56.,51.])
            light=(1.-cut)*strip[...,None]*metal
            light+=(edge*(32.+99.*peel)+tabs*cut*52.)[...,None]*F([1.02,1.,.94])
            a=tex[roi]
            a[:]=np.rint(a*(1.-cut*tear[...,None])+cv2.GaussianBlur(light,(0,0),.49)).clip(0,255)
        self.tag,self.layer=f,tex
        return tex

def impact(b,f,m,body,mask):
    if body.kind==3:return 0
    count=0
    for step,speed,j,_ in body.hits[:3]:
        age=(f-step/20)/24
        if not 0<=age<=.16:continue
        c,r=body.pose(step/20)
        hull=body.geom[0]@r+c
        origin=hull[np.argmax(hull[:,1])].copy()
        origin[1]=EYE
        rng=np.random.default_rng(8800+step)
        v=rng.normal([1.4,-.72,1.1],[1.18,.49,1.04],(45,3))*min(1.3,speed)
        # Thin spray retains some of the impacting part's horizontal speed.
        step_f=step/20.
        delta=(body.pose(step_f)[0]-body.pose(step_f-.1)[0])*240.
        v+=delta*[.36,0,.36]
        feet=origin+rng.normal(0,[.028,.001,.018],(len(v),3))
        def throw(t):
            p=feet+v*t
            p[:,1]+=4.905*t*t
            view=project(p,m)
            return uv(view)+m['jitter'],(view[:,2]>.32)&(p[:,1]<EYE)
        a,_=throw(max(0.,age-.005))
        z,live=throw(age)
        x,y=uv(project(origin,m))+m['jitter']
        if x<-90 or x>W+90 or y<-90 or y>H+90:continue
        l,t=max(0,int(x)-110),max(0,int(y)-105)
        bounds=np.s_[t:min(H,int(y)+99),l:min(W,int(x)+120)]
        if not b[bounds].size:continue
        buf=np.zeros(mask[bounds].shape,np.uint8)
        for u,w in zip(a[live],z[live]):
            cv2.line(buf,tuple(np.rint(8*(u-[l,t])).astype(int)),tuple(np.rint(8*(w-[l,t])).astype(int)),
                     int(rng.uniform(44,175)),1,cv2.LINE_AA,3)
        flare=cv2.GaussianBlur(buf,(0,0),1.08,sigmaY=.75).astype(F)*.74
        factor=(1.-age/.16)*np.minimum(1.,j+.25)*(1.-mask[bounds])
        roi=b[bounds]
        roi[:]=np.clip(roi+(flare*factor)[...,None],0,255)
        count+=1
    return count
