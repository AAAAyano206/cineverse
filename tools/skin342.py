"""Thin folded sheet profiles, retained tabs and torn edges. Local metres."""
import numpy as np

def skin(name,kind,dim):
    vertices=[];faces=[]
    def add(rows,material):
        # Sweep closed strips down the length of the part.
        n=len(rows[0]);start=len(vertices)
        for row in rows:vertices.extend(row)
        def face(i,j,k,mat):faces.append((i,j,k,mat))
        for i in range(len(rows)-1):
            for j in range(n):
                a=start+i*n+j;b=start+i*n+(j+1)%n
                m=material[j]
                face(a,b,a+n,m);face(a+n,b,b+n,m)
        end=start+(len(rows)-1)*n
        for j in range(1,n-1):
            face(start,start+j,start+j+1,2)
            face(end,end+j+1,end+j,2)
    if kind==3:
        rim=[[-.50,-.43],[-.10,-.12],[.5,-.18],[.14,.48],[-.32,.26]]
        add([[[x,y,z] for x,y in rim] for z in [-.48,.48]],[0,1,2,0,2])
    else:
        # 0 painted shell, 1 weathered back, 2 exposed metal, 3 chamfer,
        # 4 rubber gasket. Variable depth, width and twist break the silhouette.
        for_lens=kind==2
        if for_lens:
            contour=[(-.31,-.12),(-.29,-.28),(-.11,-.39),(.21,-.31),(.25,-.16),(.17,.24),(-.25,.39)]
            mat=[2,3,0,3,0,1,1]
        else:
            contour=[(-.24,.29),(-.26,-.15),(-.18,-.37),(-.08,-.42),(.13,-.39),(.21,-.26),(.23,-.08),(.17,.25),(.12,.29),(.105,-.2),(-.12,-.22),(-.16,.23)]
            mat=[1,3,3,0,0,2,4,4,1,1,1,4]
        rows=[]
        for i,x in enumerate([-.48,-.43,-.32,-.20,-.07,.06,.19,.28,.36,.43,.49]):
            bend=np.interp(x,[-.5,-.32,.07,.28,.5],[.14,-.13,-.20,-.11,.25])
            if name=='valance':bend=.17*np.sin(7*x-.8)
            if name=='sill':bend=-.66*bend
            if for_lens:bend=.10*np.cos(5.3*x)
            row=[]
            twist=(.18+.56*x+.28*np.sin(5*x))*(-1 if name=='clip' else 1)
            taper=np.interp(x,[-.5,-.35,.17,.33,.5],[.48,.89,1.,.86,.46 if not for_lens else .73])
            for j,(y,z) in enumerate(contour):
                torn=0.
                if i in (0,10):torn=(-1 if i else 1)*(.031*np.sin(9*j+kind)+.025*np.cos(j*2))
                row.append([x+torn,bend+taper*(np.cos(twist)*y-np.sin(twist)*z),
                            .12*np.sin(5*x)+np.cos(twist)*z+np.sin(twist)*y])
            rows.append(row)
        add(rows,mat)
        if not for_lens:
            for x,y in [(-.255,-.15),(.259,-.08)]:
                # Two small return clips, folded inward at different offsets.
                add([[[x+u,y+v,z] for v,z in [(-.10,.11),(-.12,.53),(.08,.61),(.10,.43),(.01,.37),(.04,.14)]]
                     for u in [-.042,.042]],[1,2,1,1,4,1])
    verts=np.asarray(vertices)
    verts=((verts-verts.min(0))/np.ptp(verts,axis=0)-.5)*dim
    return verts,np.array(faces,dtype=np.int32)

def build_raster(folder,root):
    import ctypes,subprocess
    path=folder/'pieces342.dylib'
    if not path.exists():
        subprocess.run(['clang++','-std=c++17','-fPIC','-shared','-O3',str(root/'tools/pieces342.cpp'),'-o',str(path)],check=True)
    draw=ctypes.CDLL(str(path)).pieces342
    ptr,num=ctypes.c_void_p,ctypes.c_int
    draw.argtypes=[ptr,ptr,num,num,ptr,num,num,num,ptr,ptr]
    draw.restype=None
    return draw

def albedo(body):
    # Original plate regions: metalwork, door paint, red lens and broken glass.
    x,y,w,h=[(530,343,78,24),(854,466,96,84),(484,635,73,47),(973,628,42,22)][body.kind]
    u=body.geom[0][:,:2]/body.dim[:2]+.5
    return np.asarray(u*[w,h]+[x,y],dtype=np.float32)
