"""344. Shape and material of the two loaded roof edges in the 342 shot."""
from print342 import Shell
from contact342 import EYE, F, LOAD, RAILS, Vehicle, cam, cv2, idx, np, raster, smooth


def bell(x):
    return np.exp(-x*x)


def grain(rng, shape, cell):
    h,w=shape
    a=rng.normal(size=(max(2,h//cell),max(2,w//cell))).astype(F)
    return cv2.resize(a,(w,h),interpolation=cv2.INTER_CUBIC)


# Broken lips in the source plate. Each station is u, v and half width.
# The remnants taper into the trim at both ends. No screen-space decals.
LIPS=(
    (5,[(933,675,0),(942,671,4),(958,666,5),(977,658,7),(1004,649,6),
        (1031,637,5),(1045,629,0)]),
    (12,[(1105,568,0),(1114,563,6),(1129,559,12),(1140,551,12),
         (1157,540,9),(1172,531,5),(1182,523,0)]),
    (22,[(477,649,0),(483,655,9),(494,658,13),(515,666,12),(533,668,14),
         (548,668,8),(554,672,0)]),
    (32,[(843,714,0),(858,707,5),(874,701,8),(889,694,7),
         (901,681,5),(910,676,0)]),
    (47,[(787,721,0),(803,717,4),(811,712,6),(827,715,6),(838,711,5),(848,707,0)]))


def opening(tex, frame, stations):
    """Recess, inner shadow, intermittent torn edge and exposed return tabs."""
    rng=np.random.default_rng(3440+frame)
    u,v,r=np.array(stations).T
    x0,x1=u.min()-4,u.max()+5
    y0,y1=v.min()-r.max()-6,v.max()+r.max()+7
    roi=np.s_[y0:y1,x0:x1]
    base=tex[roi].astype(F)
    y,x=np.mgrid[y0:y1,x0:x1].astype(F)
    fine=grain(rng,x.shape,1)
    chip=grain(rng,x.shape,3)
    slow=grain(rng,x.shape,9)
    width=np.interp(x,u,r).astype(F)
    h=y-np.interp(x,u,v).astype(F)+chip*.64+fine*.21
    edge=width-np.abs(h)+slow*.86
    length=(x-u.min())/(u.max()-u.min())
    layer=smooth((edge+2.1)/2.8)*smooth(width/3.)
    # Reflection at the bottom of the recess is attenuated by the folded lip.
    inside=np.array([10.,8.,7.],F)+base*(.072+.11*smooth((h+3.)/6.))[...,None]
    inside+=(slow*3.1+fine*2.2)[...,None]
    # Paired vertical fingers belong to the backing, not the detached shell.
    tab=bell((length-.27)/.036)+bell((length-.69)/.027)
    inside+=(tab*smooth((h+3.)/6.)*31)[...,None]
    if frame==22:
        # An exposed dull reflector and a few red returns inside the broken lens.
        inside+=bell((h-3.)/3.)[...,None]*np.array([11.,12.,23.],F)
        inside+=bell((h+5.)/1.8)[...,None]*np.array([2.,3.,13.],F)
    rim=bell((edge-.66)/1.15)*smooth((chip+.33*slow+.9)/1.63)
    light=(43.+50.*smooth((-h+1.)/4.)+fine*9.)
    inside+=(rim*light)[...,None]*np.array([1.02,1.,.94],F)
    # A thin shadow line follows the near wall, broken at the sheared ends.
    inside*=1.-(.51*bell((edge-2.8)/1.12))[...,None]
    delta=(inside-base)*layer[...,None]
    return frame,roi,cv2.GaussianBlur(delta,(0,0),.57)


class Wreck(Shell):
    """Keep the 342 mesh and body anchors in their undeformed local frame."""
    def __init__(self,source,hero):
        super().__init__(source,hero)
        if not hero:
            raise ValueError('Wreck is the inverted hero only')
        bottom=self.mask.shape[0]-1-np.argmax(self.mask[::-1]>.50,axis=0)
        x,y=self.texels.transpose(2,0,1)
        d=bottom[x.astype(int)].astype(F)-y
        # Leave a full undeformed interval around the 342 attachment rows.
        # Force-dependent deformation is confined to the lower web.
        self.web=[]
        for i,(lo,hi,feather,depth) in enumerate([(561,817,49,64),(959,1081,26,21)]):
            span=smooth((x-lo)/feather)*smooth((hi-x)/feather)
            weight=span*smooth((depth-d)/(.66*depth))*smooth((d+20.)/12.)
            use=weight>0
            self.web.append((use,d[use],weight[use],x[use]))
        self._finish(bottom)
        self.openings=[opening(self.tex,f,points) for f,points in LIPS]
        self.last=None

    def _finish(self,bottom):
        """Buckle reflections into a broad valley, then abrade its raised ribs."""
        rng=np.random.default_rng(344)
        self.burnish=[]
        for i,(x0,x1,y0,y1) in enumerate([(522,866,666,766),(939,1103,598,686)]):
            roi=np.s_[y0:y1,x0:x1]
            y,x=np.mgrid[y0:y1,x0:x1].astype(F)
            d=bottom[x.astype(int)].astype(F)-y
            n=grain(rng,x.shape,1)
            pits=grain(rng,x.shape,3)
            clouds=grain(rng,x.shape,13)
            cx,scale,depth=(688,126,1.) if not i else (1027,54,.48)
            u=(x-cx)/scale
            q=d/depth
            fade=smooth((1.34-np.abs(u))/.57)*smooth((75.-q)/28.)
            # Irregular pressed channels and short diagonal creases join the
            # horizontal fold. Both lighting and displaced texels use this field.
            ridge=16.+5.*np.sin(4.8*u)+2.25*np.sin(13.*u)+.9*clouds
            z=(5.8*bell((q-ridge)/5.8)-5.7*bell((q-ridge-10.)/8.5)
               +3.1*bell((q-ridge-21.)/6.7)*bell((u+.27)/.65))
            for at,bend in [(-.64,-.007),(-.26,.012),(.36,-.011),(.74,.006)]:
                a=u-at-bend*(q-23.)+.01*clouds
                z+=(4.6*bell(a/.054)-4.1*bell((a-.063)/.095))*bell((q-24.)/25.)
            z*=fade*depth
            gy,gx=np.gradient(z)
            mapped=cv2.remap(self.tex,x+1.35*z,y-.87*z,cv2.INTER_LINEAR).astype(F)
            diffuse=cv2.GaussianBlur(mapped,(0,0),1.7)
            light=np.clip(.54*gy-.31*gx,-.68,.95)
            tint=np.array([1.04,1.,.92],F)
            dent=mapped+diffuse*light[...,None]+(17.*light)[...,None]*tint
            # Cold reflected sky catches only small, uneven metal facets.
            facet=bell((gy-1.02)/.40)*smooth((pits+.52*clouds+1.)/1.9)
            dent+=(facet*fade*46.)[...,None]*tint
            texture=self.tex[roi]
            texture[:]=np.rint(dent).clip(0,255).astype('uint8')
            wear=np.zeros_like(q)
            for _ in range(39 if not i else 15):
                start=rng.uniform(-1.,.76)
                length=rng.uniform(.09,.72)
                track=rng.uniform(3.5,27.)
                slope=rng.uniform(-13.,7.)
                run=(u-start)/length
                path=q-track-(u-start)*slope+1.6*np.sin(5.*u)+.5*pits
                width=rng.uniform(.41,1.86)
                active=smooth(run*6.)*smooth((1.-run)*7.)
                wear+=bell(path/width)*active*rng.uniform(.23,1.2)
            raw=(.26+.66*bell((q-11.)/7.)+.1*clouds)*smooth((32.-q)/11.)
            striae=np.clip((wear+raw)*(.54+.36*pits+.27*n),0,1.)*fade
            # Metal shows progressively as the car slides. A dark wet strip
            # immediately above the footprint gives the folded edge thickness.
            metal=tint*(112.+21.*clouds+17.*n)[...,None]
            scuff=(metal-texture)*striae[...,None]
            scuff-=texture*(.77*smooth((6.-q)/4.))[...,None]*fade[...,None]
            self.burnish.append((roi,cv2.GaussianBlur(scuff,(0,0),.48)))

    def xyz(self,m):
        points=super().xyz(m)
        load=LOAD[idx(m['time']*24)]
        for i,(use,d,weight,x) in enumerate(self.web):
            p=points[use]
            # The loaded bottom face rests on the same two road heights as
            # solve(). Leave room for the compressed upper web instead of
            # projecting all penetrated texels onto the same line.
            floor=EYE-np.interp(self.points[use,0],RAILS[:,0],load[2:4])
            pressure=load[4+i]/(1460.*9.81*.5)
            thickness=(.0036 if not i else .0026)*(1.-.094*(pressure-1.))
            target=floor-thickness*np.maximum(0.,d-1.5)
            p[:,1]+=weight*(target-p[:,1])
            # Bulging rib on the camera-facing wall of the pressed section.
            ridge=(15.+4.*np.sin((x-688.)*.041)) if not i else 7.
            lip=bell((d-ridge)/(8. if not i else 4.))
            dz=0.
            if i==0:
                # The outer face projects ahead of the inset valley. Otherwise
                # the old plate depth can hide the entire narrow contact strip.
                front=4.653+.00068*(x-676.)-.0031*np.maximum(0.,d)
                dz=weight*smooth((49.-d)/28.)*(front-self.points[use,2])
            bow=weight*(.011+.006*pressure)*lip
            # Apply a *local* displacement through the same yaw as Vehicle.
            # The camera offset is already present in p and must be preserved.
            dx=bow*(.32 if not i else .67)
            dz=dz-bow
            co,si=np.cos(m['yaw']),np.sin(m['yaw'])
            p[:,0]+=co*dx-si*dz
            p[:,2]+=si*dx+co*dz
            points[use]=p
        return points

    def texture(self,m):
        # The mirror and the direct pass must show the same missing lens.
        key=(m['time'],m['v'],m['phase'],m['travel'])
        if self.last is not None and self.last[0]==key:
            return self.last[1]
        tex=Vehicle.texture(self,m)
        scrub=.54+.46*float(smooth(m['travel']/19.))
        for roi,delta in self.burnish:
            tex[roi]=np.rint(tex[roi]+scrub*delta).clip(0,255).astype('uint8')
        for frame,roi,delta in self.openings:
            loss=float(smooth((m['time']*24-frame+.3)/1.6))
            if loss:
                tex[roi]=np.rint(tex[roi]+delta*loss).clip(0,255).astype('uint8')
        self.last=(key,tex)
        return tex

    def draw(self,m,mirror=False):
        if not mirror:
            return super().draw(m)
        pts=self.xyz(m)
        pts[...,1]=2*EYE-pts[...,1]
        lookup,z=raster(cam(pts,m),self.texels)
        mask=cv2.remap(self.mask,lookup,None,cv2.INTER_LINEAR)
        return cv2.remap(self.texture(m),lookup,None,cv2.INTER_LINEAR),mask,z
