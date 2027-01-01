"""343. Preserve the 24 Hz event solve and switch the resting roof to static support."""
from functools import lru_cache
from lab136 import np, cv2
import contact341 as model
from rest341 import static_patch, rests
from shutter341 import outline, mask_of, roi, ramp
from slide009 import sample, STOP
from parts341 import PARTS, ROAD, pose, faces_at
from scrape337 import contact
from fold077 import joints

F=np.float32


@lru_cache(None)
def solve():
    # Use the original integration only until horizontal travel is exhausted.
    # Do not modify its cached records, including its failed hold diagnostic.
    dynamic=model.solve()
    rows=[dict(r,support='dynamic') for r in dynamic if r['f']<STOP]
    last=rows[-1]
    assert sample(STOP)['speed_mps']==0 and max(abs(np.array(last['velocity'])))<.01
    static=static_patch(last)
    forces=np.array(static['loads_N'])
    load_error=float(forces.sum()-model.MASS*9.81)
    assert rests(static['velocity'],load_error)
    assert max(abs(np.array(static['equilibrium_error'])))<1.e-5
    foot,_=model.support(*static['pose'][1:])
    residual=static['pose'][0]+foot+last['plastic']+forces/model.K
    assert min(residual)>-1.e-9
    for f in range(STOP,216):
        rows.append(dict(last,**static,f=f,support='static',active=int((forces>0).sum()),
                      closest_m=float(min(residual)),peak_N=float(forces.sum()),
                      elastic=(forces/model.K).tolist(),impulse_Ns=(forces/model.FPS).tolist()))
    return rows


def row(f):
    return solve()[max(f-69,0)]


def shell(b,f):
    """Pressure on the three bows changes the inner side panel and contact shadow."""
    if f<70:return
    r=row(f)
    l,t,h,d=roi(f)
    mask=mask_of(f,l,t,h,d,1.)
    target=b[t:d,l:h]
    y,x=np.indices(mask.shape,dtype=F)
    x+=l;y+=t
    k=sample(f)['scale']
    cx,cy=contact(f)
    edge=outline(f)
    rail=edge[edge[:,0].argmax():][::-1]
    lip=F(np.interp(x,*rail.T))
    z=(lip-y)/k
    nodes=joints(f)[:,1,0]
    elastic=np.asarray(r['elastic'])
    crush=elastic+r['plastic']
    local=F(np.interp(x,nodes,.72*crush[:3]+.28*crush[3:]))
    distance=cv2.distanceTransform(np.uint8(mask>.46),cv2.DIST_L2,5)
    gap=max(0.,r['closest_m'])
    bound=ramp((distance-1.8)/(27.*k))
    # Retain the outer silhouette. Move the belt, lower floor and window
    # rails together around the lower pinned edge, shortening the glass.
    weight=ramp((z+2.)/42.)*bound
    drop=1.066-r['pose'][0]
    hinge=(x-cx)/k
    buckle=np.exp(-((hinge+23.+.47*z)/12.)**2-((z-23.)/25.)**2)
    dy=k*((67.*local+53.*drop)*weight+(38.*local*buckle-68.*gap)*bound)
    dx=(35.*r['pose'][1]-14.*local)*weight
    bent=cv2.remap(target,F(x-l-dx),F(y-t-dy),cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REFLECT_101)
    # Tangential contact shadows follow the actual projected edge. The
    # long illuminated streak disappears during positive normal separation.
    span=np.exp(-((hinge+16.)/92.)**4)
    impulse=sum(r['impulse_Ns'])
    support=0. if gap>.001 else min(1.,impulse/900.)
    pressure=span*(.48*np.exp(-((z+3.)/4.5)**2)+.21*np.exp(-((z+7.)/14.)**2))
    edge_contact=np.exp(-((z+1.9)/1.8)**2)*span
    shadow=(1.-mask)*(pressure*(.16+.84*support)+.24*edge_contact*support)
    crease=buckle*np.minimum(.46,local*4.)*mask
    raw=bent*(1.-shadow-crease)[...,None]
    target[:]=np.clip(np.rint(raw),0,255).astype(np.uint8)


def sockets(b,f):
    """The two seats follow the same rail anchor and dimensions as the meshes."""
    if f<69:return
    k=sample(f)['scale']
    cx,cy=contact(f)
    edge=outline(f)
    rail=edge[edge[:,0].argmax():][::-1]
    # Keep a permanently torn rim in the visible part of the sill as the
    # camera moves around the nose. The outside wet road carries no bevel.
    for i,p in enumerate(PARTS[:2]):
        offset=np.array([p.offset,.055,0.])@ROAD
        mid=cx+k*offset[0]
        half=p.size[0]*ROAD[0,0]*.5
        l=int(mid-k*(half+10));h=int(mid+k*(half+10))+1
        t=int(cy-45*k); d=int(cy+27*k)
        z=b[t:d,l:h]
        y,x=np.indices(z.shape[:2],dtype=F)
        x+=l;y+=t
        u=F((x-mid)/k)
        v=F((np.interp(x,*rail.T)-y)/k)
        # Glancing metal lip before release. A recessed groove, chipped
        # highlights and two dark mount holes remain after the panel leaves.
        opened=F(ramp((f-p.birth+1.)/1.4))
        span=ramp((half+2.-np.abs(u))/5.)
        line=v-(5.2+2.8*i)-.62*np.sin(.20*u)-.22*np.sin(.77*u)
        width=3.2+2.6*i+np.sin(.58*u)*.5
        slot=ramp((width-abs(line)+.9)/1.8)*span
        lip=np.exp(-((line-width)/.78)**2)*span
        glint=(.33+.67*np.sin(.33*u+.73*np.sin(u*.9))**2)
        code=np.exp(-((np.abs(u)-.69*half)/1.8)**2-((line-1.)/2.3)**2)
        face=np.exp(-((line-.45)/1.7)**2)*span
        light=(1.-opened)*face*(53.+glint*32.)+opened*lip*(12.+68.*glint)*(.31+.69*ramp((np.sin(.17*u)+.8)/1.5))
        # Torn tabs at the two former attachment points. Show the near
        # machined face during peeling, then a broken back wall in shadow.
        phase=F(ramp((f-p.birth+2.)/2.))
        latch=np.exp(-((np.abs(u)-half*.76)/3.3)**2)
        diagonal=line-.43*(np.abs(u)-half*.76)
        bevel=latch*np.exp(-((diagonal-2.7)/1.3)**2)
        flank=np.exp(-((line+width-.7)/1.14)**2)*span*glint
        light+=phase*(bevel*138.+opened*flank*36.)
        light+=(1.-opened)*phase*span*np.exp(-((line-1.8)/.93)**2)*62.
        light=cv2.GaussianBlur(F(light),(0,0),.58)
        mat=(1.-opened*(.75*slot+.18*code))
        z[:]=np.rint(np.clip(z*mat[...,None]+light[...,None]*F([1.04,1.,.88]),0,255)).astype(np.uint8)
    # A small upward correction of the lip during the measured air gap.
    # Isolate the inner side of the body so painted road lines never bend.
    gap=max(0.,row(f)['closest_m']) if f>=70 else 0.
    if gap>.001:
        l=int(cx)-145;t=int(cy)-64
        a=b[t:t+115,l:l+300]
        y,x=np.indices(a.shape[:2],dtype=F)
        z=F(np.interp(x+l,*rail.T)-y-t)
        lift=ramp((z+5.)/8.)*ramp((53.-z)/29.)*ramp((136.-abs(x-145.))/48.)
        a[:]=cv2.remap(a,x,y+F(66.*gap*lift),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)


def park(b,anchor):
    l,t,h,d=roi(STOP,30)
    m=mask_of(STOP,l,t,h,d,1.)
    mask=cv2.dilate(m,np.ones((19,23),np.uint8))
    mask=cv2.GaussianBlur(mask,(0,0),2.6)
    mask[mask>.99]=1.
    a=b[t:d,l:h]
    a[:]=np.rint(a+(F(anchor[t:d,l:h])-a)*mask[...,None]).astype(np.uint8)


def water(b,f):
    """Wet sheet expelled by a loaded rail. No new sources while airborne."""
    if not 70<=f<=149:return
    cx,cy=contact(f)
    k=sample(f)['scale']
    l=max(0,int(cx)-323); t=int(cy)-57
    patch=b[t:t+136,l:int(cx)+80]
    y,x=np.indices(patch.shape[:2],dtype=F)
    dx=x+l-cx
    dy=y+t-cy-.065*dx
    speed=sample(f)['speed_mps']/17.
    mask=mask_of(f,l,t,l+patch.shape[1],t+patch.shape[0],1.2)
    impulse=sum(row(f)['impulse_Ns'])
    pressure=0. if row(f)['closest_m']>.001 else min(1.,impulse/750.)
    # The contact score is strongest close to the loaded strip. Keep the
    # pre-existing paint and body surface visible above the water.
    scuff=np.exp(-((dy-2.)/2.1)**2)+.41*np.exp(-((dy+5.)/1.4)**2)
    scuff*=ramp((-dx-14.)/31.)*ramp((dx+248.)/137.)*(1.-mask)
    shadow=.28*pressure*scuff*speed
    glints=np.zeros_like(x)
    # Render the drips integrated over their short trajectories. The same
    # launch is followed for up to three source intervals after impact.
    for j in range(max(70,f-3),f+1):
        a=row(j)
        if a['closest_m']>.001:continue
        burst=min(1.,sum(a['impulse_Ns'])/1600.)
        rng=np.random.default_rng(34300+j)
        for _ in range(round((11.+43.*burst)*speed**1.8)):
            age=f-j+rng.random()
            drift=rng.uniform(16,59.)
            h=rng.uniform(2.8,11.6)
            u=cx-l-rng.uniform(3,55.)-drift*age
            v=cy-t+.065*(u+l-cx)+rng.uniform(-1,6)+age*rng.uniform(1,8)-h*age*(2.6-age)
            dec=rng.uniform(.72,1.24)
            light=rng.uniform(26.,120.)*burst**.51*np.exp(-age*dec)
            length=drift*.39
            cv2.line(glints,(round(u*4),round(v*4)),
                     (round((u-length)*4),round((v+1.6*age-2.5)*4)),float(light),
                     1,cv2.LINE_AA,2)
    spray=cv2.GaussianBlur(glints,(0,0),.72)*(1.-.94*mask)
    patch[:]=np.rint(np.clip(patch*(1.-shadow[...,None])+spray[...,None]*F([1.04,1.,.9]),0,255)).astype(np.uint8)


def reflection(b,f):
    """Short wet returns from projected volume, with footprint at the same time."""
    if not 73<=f<128:return
    for i,p in enumerate(PARTS[:2]):
        if f<=p.birth:continue
        q,g,_,_,height=pose(p,f)
        if g[:,0].max() < -32 or g[:,1].min()>780:continue
        l,t=np.maximum([0,0],np.floor(g.min(0)-[54,28]).astype(int))
        h,d=np.minimum([1344,768],np.ceil(g.max(0)+[46,62]).astype(int))
        if l>=h or t>=d:continue
        patch=b[t:d,l:h]
        y,x=np.indices(patch.shape[:2],dtype=F)
        film=np.zeros((*x.shape,4),F)
        shade=np.zeros_like(x)
        # The short reflection and shadow move with the part through exposure.
        # Use its projected underside, not a second copy of the actual image.
        for u in np.linspace(-.17,.17,5):
            q,g,r,faces,z=pose(p,f+u)
            local=g-[l,t]
            tile=np.zeros_like(film,dtype=np.uint8)
            below=local+(g-q)*[.81,.87]+[0,2.]
            pts=np.int32(np.rint(8.*below))
            for face,color in faces_at(p,r,faces):
                cv2.fillConvexPoly(tile,pts[face],color,cv2.LINE_AA,3)
            film+=tile*.2
            mat=np.zeros_like(shade)
            hull=cv2.convexHull(np.int32(np.rint(8.*(local+[2.,3.]))))
            cv2.fillConvexPoly(mat,hull,1.,shift=3)
            shade+=mat*.2
        # A floating piece produces a broader low-contrast footprint. A
        # settled edge darkens on contact and has a tiny bright water lip.
        blur=cv2.GaussianBlur(shade,(0,0),3.3+height*12.,sigmaY=2.1+height*13.)
        ellipse=cv2.GaussianBlur(shade,(0,0),8.6+height*9.,sigmaY=4.8+height*10.)
        shadow=(.34*blur+.32*ellipse)*np.exp(-height*4.1)
        rng=np.random.default_rng(830+i)
        distortion=cv2.resize(rng.standard_normal((d-t,max(2,(h-l)//11)),dtype=F),x.shape[::-1])
        spread=1.85+height*6.
        film=cv2.GaussianBlur(film,(0,0),spread,sigmaY=2.3+height*17.)
        film=cv2.remap(film,x+distortion*1.8,y+distortion*.47,cv2.INTER_LINEAR)
        vis=.44*np.exp(-height*7.)*np.clip(1.+distortion*.31,.12,1.65)
        offset=np.maximum(0.,y-(g[:,1].mean()-t))
        vis*=np.exp(-offset/17.)
        back=patch*(1.-shadow[...,None])
        return_light=film[:,:,:3]*F([.74,.70,.61])-back*film[:,:,3:]/255.
        back+=return_light*vis[...,None]
        # Short, broken highlights just outside the contact patch.
        rim=np.maximum(0.,cv2.GaussianBlur(shade,(0,0),1.5)-shade)
        rim*=np.clip(.6+distortion,.0,2.)*np.exp(-height*21.)
        back+=rim[...,None]*F([31.,29.,24.])
        patch[:]=np.rint(np.clip(back,0,255)).astype(np.uint8)
