"""Post-print static contact check. Does not feed back into either movie."""
from lab136 import cv2, np
import contact341 as model


def static_patch(row):
    """Find a stationary contact with the same plastic stroke and a pressure
    centre inside each loaded face. A lowest-corner derivative is discontinuous
    at zero pitch. Use a longitudinal pressure centre only on that flat face.
    """
    q=np.array(row['pose'])
    q[2]=0.
    p=np.asarray(row['plastic'])
    gravity=model.MASS*9.81
    for _ in range(16):
        h,J=model.support(q[1],q[2])
        load=np.maximum(0.,-model.K*(q[0]+h+p))
        defect=J.T@load-[gravity,0.,0.]
        if np.max(abs(defect[:2]))<1e-6:break
        a=J[load>0,:2]
        q[:2]+=np.linalg.solve(model.K*a.T@a,defect[:2])
    else:
        raise ArithmeticError('No equilibrium')
    # At zero pitch the entire lateral low edge may carry pressure, not
    # just one end. Pick a feasible point, common relative to each centre.
    x=model.SECTORS[:,0]
    shift=-float(x@load/load.sum())
    extent=np.ptp(model.BOXES[:,:,0],axis=1)*.5
    if np.any(abs(shift)>extent) or np.any(load>model.YIELD+model.HARDEN*p):
        raise ArithmeticError('support not feasible')
    J[:,2]=-(x+shift)
    residual=J.T@load-[gravity,0.,0.]
    return dict(pose=q.tolist(),pressure_offset_m=shift,loads_N=load.tolist(),
                equilibrium_error=residual.tolist(),velocity=[0.,0.,0.])


def rests(velocity,weight_error):
    return max(abs(np.array(velocity)))<1.e-4 and abs(weight_error)<=.5


def screen_hold(path,n):
    """Translation of four decoded features per held frame, integer pixels."""
    points,start=([(525,281),(623,360),(703,367),(790,396)],186) if n==341 else (
        [(484,308),(660,325),(402,447),(844,251)],84)
    capture=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    peaks=[]; matches=[]
    try:
        for f in range(216 if n==341 else 108):
            ok,b=capture.read()
            if not ok:raise IOError('short print')
            if f<start: continue
            grey=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
            if f==start:ref=grey.copy()
            for x,y in points:
                a=ref[y-25:y+26,x-25:x+26]
                z=grey[y-33:y+34,x-33:x+34]
                _,r,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(z,a,cv2.TM_CCOEFF_NORMED))
                peaks.append(max(abs(u-8),abs(v-8)))
                matches.append(r)
    finally:
        capture.release()
    return dict(checked=len(peaks),min_ncc=round(min(matches),6),peak_integer_px=max(peaks),
                start=start,points=[list(p) for p in points])


def residuals():
    rows=model.solve()
    last=rows[-1]
    diff=model.FPS*sum(last['impulse_Ns'])-model.MASS*9.81
    fixed=static_patch(last)
    return dict(initial_velocity=last['velocity'],initial_weight_error_N=diff,
                original_pass=bool(rests(last['velocity'],diff)),
                peak_to_peak=np.ptp([r['pose'] for r in rows[-30:]],axis=0).tolist(),
                alternative=fixed,alternative_used_in_film=False)
