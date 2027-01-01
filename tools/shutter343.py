"""Single-view wet-road projection and separate travelling-camera exposures."""
from functools import lru_cache
from lab136 import cv2, np
from road009 import chart_speed, noise
from slide009 import sample, SLOPE, STOP, A
from shutter341 import estimate, outline, ramp, kick, F, W, H
from scrape337 import step
from shell007 import FRONT, observed
from body009 import GREY

Y,X=np.indices((H,W),dtype=F)
y,x=np.indices((H//2,W//2),dtype=F)*2.+.5
# Horizontal travel in the plate's road coordinate system. The airborne
# approach is estimated, the continuation uses the original camera chart.
STATION=np.r_[-np.cumsum([step(i+.5) for i in range(94,-1,-1)])[::-1],0.]
# Areas enclosing the moving cars, measured on development frames only.
AIR={
    44:(373,309,985,533),51:(313,151,911,406),57:(292,108,829,382),
    62:(297,103,775,392),67:(297,133,731,391),69:(290,119,712,365)}
PASS={0:(394,222,771,371),34:(207,239,616,409),44:(170,225,656,414),
      51:(170,193,635,388),57:(194,163,622,355),62:(231,152,625,325),
      67:(287,127,657,300),69:(320,121,670,290),72:(360,112,709,271),
      74:(383,108,737,254),77:(418,99,770,239),80:(449,97,796,229),
      85:(499,86,847,219),93:(608,82,938,207),95:(639,87,962,203)}


def polygon(f):
    if f>=69:return outline(f)
    if f<44:
        rear,front,*_,nose=observed(FRONT,f)
        l,t=rear-[81,165];h,d=nose[0]+28,front[1]+51
        if f>=41:
            t=min(t,309); d=max(534,d)
    else:
        l,t,h,d=observed(AIR,f).ravel()
    shape=F([[.0,.43],[.04,.23],[.22,.03],[.51,-.04],[.86,.12],[.99,.36],
             [1.,.77],[.92,.97],[.71,1.],[.20,.95],[.012,.79]])
    if f<44:
        shape=F([[.0,.31],[.17,.06],[.41,0.],[.58,.04],[.74,.25],[.99,.46],
                 [1.,.78],[.82,1.],[.6,1.],[.08,.81],[.0,.67]])
    return shape*[h-l,d-t]+[l,t]


def masks(f):
    blue=np.zeros_like(x)
    silver=np.zeros_like(x)
    cv2.fillPoly(blue,[np.rint(polygon(f)*.5).astype(np.int32)],1.)
    if f<=95:
        l,t,h,d=observed(PASS,f).ravel()
        car=(F(GREY)-[640.,88.])*[(h-l)/321.,(d-t)/114.]+[l,t]
    else:
        age=f-95
        car=(F(GREY)-[799.,201.])*(1.-age*.0017)+[799.+12.8*age+.237*age**2,
                                                  201.-.62*age+.058*age**2]
    cv2.fillPoly(silver,[np.rint(.5*car).astype(np.int32)],1.)
    def guard(a,pad,feather):
        a=cv2.dilate(a,np.ones((pad,pad+4),np.uint8))
        return cv2.GaussianBlur(a,(0,0),feather)
    blue=guard(blue,13 if f<69 else 5,6.5 if f<69 else 2.3)
    return blue,guard(silver,13,6.)


@lru_cache(1)
def surface():
    """One fixed scalar atlas for dark tyre paths, aggregate and shallow water."""
    rng=np.random.default_rng(343011)
    w,h=6100,1088
    u=np.arange(w,dtype=F)[None,:]
    v=np.arange(h,dtype=F)[:,None]-170.
    def field(a,b):
        return noise(rng,w,h,a,b)
    # Stipple broken up by patches of standing water, with highlights
    # concentrated on the ridges between puddles. No per-frame noise.
    basin=.82*field(163,48)+.53*field(67,21)+.25*field(15,5)
    wet=ramp((basin-.19)*1.26)
    grain=field(1.,1.)
    stone=field(2.9,1.45)
    facets=np.maximum(0.,grain+.72*stone+.38*field(5.,2.3)-1.39)
    film=(2.9*field(88,7)+3.2*field(30,3)+2.2*field(8.,1.3))
    ripple=field(9.,4.)+.71*field(3.,2.)+.65*field(2.,1.)
    bed=2.35*basin+film*(.41+.23*wet)+(2.8*grain+3.4*stone)*(1.-.55*wet)
    bed+=ripple*(2.5+2.1*wet)+4.2*field(28.,21.)*wet
    bed+=np.minimum(62.,facets**2*(6.4+8.*wet))
    bed+=wet*(-6.+6.9*field(34.,1.8)+2.8*field(6.,1.))
    # Long grazing-light returns broken into discontinuous glitter. Their
    # positions are fixed on the wet surface, not sampled in screen space.
    ridges=np.maximum(0.,field(25.,1.35)-1.42)
    bed+=np.minimum(40.,ridges**2*16.)*(.29+.71*wet)
    del ridges,facets,stone,grain,film,wet,basin
    # Broken wheel polish and oil-dark runs. Breaks track the same material
    # coordinates as the grit; reflected light is modulated by local wetness.
    for base in (13,49,93,151,206,272,346,417,520,659):
        bend=noise(rng,w,1,290.,1)*3.8
        tracks=noise(rng,w,1,152.,1)
        for off in (0.,rng.uniform(17,32)):
            j=int(base+off)+170
            lo=max(0,j-42);hi=min(h,j+42)
            dist=v[lo:hi]-base-off-bend
            strength=ramp((tracks+.86)*.75)
            bed[lo:hi]-=strength*(6.5*np.exp(-(dist/7.4)**2)+
                                  3.5*np.exp(-((dist-5.2)/1.5)**2))
    # Occasional wandering sealant lines, some with small side branches.
    seam=np.zeros((h,w),np.uint8)
    for j in range(68):
        pt=rng.uniform([0,151],[w,h])
        angle=rng.uniform(-.5,.5) if j%4 else rng.uniform(1.,2.)
        poly=[pt]
        for k in range(int(rng.integers(5,35))):
            angle=.92*angle+rng.normal(0,.20)
            pt=pt+F([np.cos(angle),.52*np.sin(angle)])*rng.uniform(3.,20.)
            poly.append(pt)
        cv2.polylines(seam,[np.rint(poly).astype(np.int32)],False,int(rng.integers(9,27)),
                      2 if j%5==0 else 1,cv2.LINE_AA)
    bed-=cv2.GaussianBlur(F(seam),(0,0),.64)
    bed+=np.roll(F(seam),1,axis=0)*.18
    # Keep some tiny sparkles at full stop, integrate them during travel.
    return np.clip(bed-1.9,-28.,66.).astype(F)


def ground(f):
    if f<95:
        phase=[0,34,44,51,57,62,67,69,74,80,85,93,95]
        angle=np.interp(f,phase,[.102,.101,.092,.073,.063,.048,.043,.042,.045,.051,.05,.051,.0525])
        origin=np.interp(f,phase,[175,168,179,188,196,201,211,214,229,242,249,262,268])
        return A,origin,1.,0.,float(STATION[f]),angle
    m=sample(f)
    return m['x'],m['y'],m['scale'],m['side'],m['forward'],SLOPE


def project(f):
    """Inverse of the continuation camera. Transport a roughness field with the lane."""
    cx,cy,k,side,travel,slope=ground(f)
    offset=X-F(cx)
    v=(Y-F(cy)-F(slope)*offset)/(F(k)+.000107*offset)+F(245.+side)
    gain=chart_speed(v)
    u=offset/(F(k)*gain)+F(travel+1300.)
    relief=cv2.remap(surface(),u,v+170.,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    return relief,v


def lane_flow(f):
    cx,cy,k,side,travel,slope=ground(f)
    v=(y-F(cy)-F(slope)*(x-F(cx)))/(F(k)+.000107*(x-F(cx)))+F(245.+side)
    gain=chart_speed(np.maximum(-22.,v))
    # The distant rail and buildings recede more slowly than the wet road.
    gain*=.59+.41*ramp((v+94.)/90.)
    if f<95:
        dx=-F(step(f))*gain
        dy=dx*(F(slope)+.000107*(v-245.))
    else:
        a,b=sample(f-.5),sample(f+.5)
        dx=(x-cx)*F((b['scale']-a['scale'])/k)+F(b['x']-a['x'])-F(k*(b['forward']-a['forward']))*gain
        dy=(y-cy)*F((b['scale']-a['scale'])/k)+F(b['y']-a['y']-k*(b['side']-a['side']))
        dy+=(dx-F(b['x']-a['x']))*(F(slope)+.000107*(v-F(side+245.)))
    return np.dstack((dx,dy)).astype(F),v


def wet(b,f,guard):
    relief,v=project(f)
    # Existing wet specular streaks brighten where standing water has
    # collected. Confine the texture to asphalt and protect white paint.
    green=F(b[:,:,1])
    gain=ramp((v+22.)/54.)*ramp((green-8.)/29.)*ramp((182.-green)/70.)
    gain*=1.-cv2.resize(guard,(W,H))
    gain*=F(.91+.29*ramp((f-76.)/32.)-.38*ramp((f-146.)/38.))
    gain*=.73+.39*ramp((v-70.)/325.)
    delta=relief*gain
    raw=np.clip(b+delta[...,None]*F([1.02,1.,.94])+.5,0.,255.).astype(np.uint8)
    return raw,delta


def water_exposure(b,depth,blue,silver,guard):
    # Paint and rail keep their long streaks. The wet film also carries light
    # from the two moving cars. A reflected lamp moves with its emitter and
    # a short-lived glint need not persist throughout the camera shutter.
    color=F(cv2.resize(b,(W//2,H//2),interpolation=cv2.INTER_AREA))
    intensity=color[:,:,1]
    near=ramp((depth-72.)/166.)
    # Distance to either side silhouette, including the reflection below it.
    vicinity=cv2.dilate(np.maximum(blue,silver),np.ones((45,69),np.uint8))
    vicinity=cv2.GaussianBlur(vicinity,(0,0),12.,sigmaY=11.)
    spill=np.zeros_like(vicinity)
    spill[34:]=vicinity[:-34]
    spill=np.maximum(spill,vicinity)
    paint=ramp((intensity-117.)/58.)
    paint=cv2.dilate(paint,np.ones((3,13),np.uint8))
    paint=cv2.GaussianBlur(paint,(0,0),1.8)
    wet=near*(1.-.87*paint)
    short=np.maximum(wet*.63,spill*.82)
    return short*(1.-guard),wet*(1.-guard)


def expose(prev,b,after,f):
    blue,silver=masks(f)
    guard=np.maximum(blue,silver)
    plate,detail=wet(b,f,guard)
    if f>=STOP:
        return plate,(0.,)*5
    flow=estimate(prev,b,after)
    road,depth=lane_flow(f)
    if f>=95:
        a,bm=sample(f-.5),sample(f+.5)
        motion=F([bm['x']-a['x'],bm['y']-a['y']])
        flow+=(motion-flow)*(.65*blue)[...,None]
    # Keep the tracking subject legible, but leave real rotational blur.
    # Limit the silver sedan to its own crossing speed, independent of pan.
    fg=flow*(.39+.13*silver*(1.-blue))[...,None]
    size=np.hypot(fg[:,:,0],fg[:,:,1])
    fg*=np.minimum(1.,11./np.maximum(size,.01))[...,None]
    # Long, continuous camera-space shutter. A distance guard shortens the
    # background integration near silhouettes rather than smearing through.
    speed=np.hypot(road[:,:,0],road[:,:,1])
    target=F(63.*np.tanh(speed*.78/63.))
    close,water=water_exposure(b,depth,blue,silver,guard)
    target*=(1.-close)*F(ramp((STOP-f)/5.))
    base=road*(target/np.maximum(.01,speed))[...,None]
    halo=cv2.dilate(guard,np.ones((5,15),np.uint8))
    halo=cv2.GaussianBlur(halo,(0,0),2.1)
    v=base*(1.-halo[...,None])+fg*guard[...,None]
    length=np.hypot(v[:,:,0],v[:,:,1])
    p=length[::6,::6]
    stats=(float(np.median(p)),float(np.percentile(p,95)),float(np.max(length)),
           float(np.median(length[blue>.93])),float(np.median(length[guard<.02])))
    # Blur only the moving background in depth before shutter integration.
    # This also prefilters fine wet aggregate under long motion.
    focus=(1.-guard)*ramp(speed/27.)*(.22+.76*ramp((252.-depth)/337.))
    focus=cv2.resize(focus*(1.-.93*close),(W,H))
    soft=cv2.GaussianBlur(plate,(0,0),2.05,sigmaY=1.5)
    raw=F(plate)+(F(soft)-plate)*focus[...,None]
    current=(raw/255.)**2
    out=np.zeros_like(current)
    vel=cv2.resize(v,(W,H))
    n=21 if stats[1]>29. else 13 if stats[1]>13. else 7
    for dt in (np.arange(n)+.5)/n-.5:
        dx,dy=kick(f+dt*.64)
        u=X-vel[:,:,0]*F(dt)-F(dx)
        w=Y-vel[:,:,1]*F(dt)-F(dy)
        out+=cv2.remap(current,u,w,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    result=255.*np.sqrt(np.minimum(1.,out/n))
    # Rough-water glints are short highlights. Restore only the local,
    # short-aperture band, never an unblurred duplicate of the cars or paint.
    ripple=cv2.GaussianBlur(detail,(0,0),.83,sigmaY=.57)
    ripple-=cv2.GaussianBlur(detail,(0,0),6.3,sigmaY=2.9)
    fast=F(ramp(speed/25.)*ramp((STOP-f)/5.))
    weight=cv2.resize((.38*water+.15*close)*fast,(W,H))
    weight*=.47+.53*ramp((result[:,:,1]-9.)/36.)
    result+=((ripple*weight)[...,None])*F([1.02,1.,.94])
    return np.rint(np.clip(result,0.,255.)).astype(np.uint8),stats
