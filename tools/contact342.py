"""342. SI units, x right, y down, z away. Moving observer in the 340 world."""
from mesh340 import *
from skin342 import skin
DT=1/480
D=np.array([.717,0.,.697])
SIDE=np.array([.697,0.,-.717])
G=9.81
STEPS=2160
# Two crushed roof boxes, each expressed by center of its lower contact face,
# footprint and thickness. Translation and roll stay coupled through the springs.
RAILS=np.array([[-.50,4.70,.42,.12,.084],[.70,5.49,.36,.085,.069]])
def suspension():
    x=RAILS[:,0]-.1
    # Integrate the four lower face corners separately. Forces are summed
    # per rail, torques use the actual lever arm of each loaded corner.
    corners=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    dx=x[:,None]+corners[:,0]*RAILS[:,2:3]*.5
    dz=RAILS[:,1:2]-5.1+corners[:,1]*RAILS[:,3:4]*.5
    station=.717*dx+.697*dz
    out=[];v=w=a=0.;q=1460*G/(2*355000)
    for i in range(STEPS+1):
        m=state(i/20)
        s=m['travel']
        if i>=1680:q=1460*G/(2*355000);v=w=a=0.
        rough=np.sin(3.8*(s+station))*.0038+np.sin(8*(s+station))*.0016
        for c,length,height in [(1.4,.31,.021),(5.7,.46,.026),(11.,.41,.019),(16.2,.42,.012),(20.9,.37,.008)]:
            rough+=height*np.exp(-((s-c+station)/length)**2)
        rough*=float(smooth(m['v']/3))
        pen=q+dx*a+rough
        load=.25*np.maximum(0,355000*np.minimum(pen,RAILS[:,4:])+15400*(v+w*dx))*(pen>0)
        out.append([q,a,*rough.mean(1),*load.sum(1)])
        v+=(G-load.sum()/1460)*DT
        w+=(-(load*dx).sum()/635)*DT
        q+=v*DT;a+=w*DT
    return np.array(out)
LOAD=suspension()
def idx(f):return int(np.clip(round(f*20),0,STEPS))
def yaw(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def pitch(a):
    c,s=math.cos(a),math.sin(a)
    return np.array([[c,s,0],[-s,c,0],[0,0,1]])
def move(p,pivot,m):return (p-pivot)@yaw(m['yaw'])+pivot
def project(p,m):
    return cam(p-m['travel']*D+m['offset']*[1,0,1],m)
def solve(y0,z0,x0,at):
    q,r,ha,hb=LOAD[at,:4]
    disp=q+r*(x0-.1)
    h=np.interp(x0,RAILS[:,0],[ha,hb])
    # Compress the lower web over its depth. The contact face stays on the deck.
    return np.minimum(EYE-h,y0+disp)
def attached(point,pivot,f):
    m=state(f);p=point.copy()
    p[1]=solve(p[1],p[2],p[0],idx(f))
    return move(p,pivot,m)+D*m['travel']
def parts():
    # name, frame, texel anchor, box dimensions, yaw, pitch, lateral separation,
    # forward loss, upward speed, pitch rate, yaw rate, material.
    yield ('rail',5,989,641,.403,.066,.051,.69,-.035,3.18,1.47,1.06,-5.4,-4.3,0)
    yield ('valance',12,1147,545,.313,.114,.072,.82,-.12,3.42,1.05,1.10,5.7,-4.2,1)
    yield ('lamp',22,514,670,.18,.075,.046,.24,.16,.33,4.25,.42,9.,-4.,2)
    yield ('sill',32,879,676,.294,.073,.046,.64,-.07,2.54,1.37,.93,-6.6,5.,1)
    yield ('clip',47,821,691,.172,.047,.043,.58,-.12,2.16,1.27,.73,-8.,5.4,0)
    rng=np.random.default_rng(342)
    for i in range(19):
        t=int(rng.choice([5,6,12,13,32,33,47]))+int(rng.integers(3))
        x,y=[(885,670),(935,644),(862,680)][i%3]
        yield ('glass%02d'%i,t,x,y,rng.uniform(.026,.077),rng.uniform(.012,.03),.007,
               rng.uniform(.3,1.3),rng.uniform(-1.,1.),rng.uniform(.54,3.9),rng.uniform(.8,4.2),
               rng.uniform(.55,2.7),rng.uniform(-25,25),rng.uniform(-12,12),3)
class Body:
    def __init__(self,car,spec):
        (self.name,self.birth,x,y,L,h,b,angle,tilt,side,loss,up,w,spin,self.kind)=spec
        self.dim=np.array([L,h,b])
        self.geom=skin(self.name,self.kind,self.dim)
        # The oriented enclosing box is the broad phase. Its convex section
        # supplies the exact ground support, including the broken ends.
        self.corners=np.indices((2,2,2)).reshape(3,8).T*self.dim-self.dim/2
        self.hull=self.geom[0][cv2.convexHull(np.ascontiguousarray(self.geom[0][:,:2],F),returnPoints=False).ravel()]
        self.source=car.points[round((y-168)/4),round((x-80)/4)].astype(float)
        self.pivot=car.pivot
        self.source+=SIDE*(.045 if self.kind!=2 else .035)
        self.start=np.array([tilt,angle])
        t=self.birth*20;m=state(self.birth)
        p=attached(self.source,self.pivot,self.birth)
        v=D*(m['v']-loss)+SIDE*side
        v[1]=-up
        # Vertical impulse at the lowest OBB corner changes both COM and pitch.
        # Yaw is damped by slip. Roll about the long axis is constrained.
        angle+=m['yaw']
        inertia=(L**2+h**2)/12
        self.hits=[];self.path=[];sleep=False
        for i in range(t,STEPS+1):
            if not sleep and i>t:
                v[1]+=G*DT
                v[::2]*=1-DT*(.64 if self.kind==3 else .21)
                p+=v*DT;tilt+=w*DT;angle+=spin*DT
            rot=pitch(tilt)
            gap=EYE-p[1]-(self.corners@rot)[:,1].max()
            if gap<0:
                corners=self.hull@rot
                low=corners[np.argmax(corners[:,1])]
                gap=EYE-p[1]-low[1]
            if gap<0 and not sleep:
                p[1]+=gap
                # On a flat resting face the two opposing corners share the
                # load and the resultant acts through the centre.
                if abs(math.sin(tilt))<1e-8 and abs(w)<1e-8:low[0]=0.
                approach=v[1]+low[0]*w
                if approach>0:
                    rest=.27 if approach>.63 else 0.
                    j=(1.+rest)*approach/(1+low[0]**2/inertia)
                    v[1]-=j;w-=j*low[0]/inertia
                    v[::2]*=max(0,1-.68*j/max(1e-7,np.linalg.norm(v[::2])))
                    spin*=math.exp(-.55*j)
                    if approach>.65 and (not self.hits or self.hits[-1][0]<i-7):
                        self.hits.append([i,float(approach),float(j),p.tolist()])
                    if abs(w)*L<.28 and abs(v[1])<.135 and abs(math.sin(tilt))<.04:
                        w=v[1]=0;tilt=round(tilt/math.pi)*math.pi;p[1]=EYE-h/2
                        if np.linalg.norm(v)<.03:spin=0.;v[:]=0.;sleep=True
            self.path.append([*p,tilt,angle])
        self.path=np.array(self.path)
    def pose(self,f):
        step=(f-self.birth)*20
        if step<0:
            if self.kind==3:return None
            tilt,angle=self.start
            return attached(self.source,self.pivot,f),pitch(tilt)@yaw(angle+state(f)['yaw'])
        i=min(len(self.path)-1,int(step));j=min(len(self.path)-1,i+1)
        a=self.path[i]+(self.path[j]-self.path[i])*(step-i)
        return a[:3],pitch(a[3])@yaw(a[4])
