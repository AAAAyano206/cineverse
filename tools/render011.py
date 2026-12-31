"""Render the preregistered native replay and independent visibility sweep, once per slot."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

import cv2
import numpy as np

import asset011
from scan011 import Capture, SHA
from audit import file_hash, media
from cloud011 import Raster, SIZE, ANGLES, binding, camera, metric, pack, require

BASE = Path(__file__).resolve().parents[1]
PUBLIC = BASE/'research/011'
WORK = BASE/'.local/011/screening'
W, H = SIZE
INK = (36, 30, 25)
LIGHT = (240, 239, 233)
TEAL = (184, 199, 69)
GOLD = (62, 157, 250)
GRAY = (175, 167, 151)
cv2.setNumThreads(1)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def background():
    yy, xx = np.mgrid[-1:1:complex(H), -1:1:complex(W)]
    g = .92 - .065*xx**2 - .024*yy**2 - .05*yy
    return np.float32(g[:, :, None] * np.array([.963, .989, 1.]))


STUDIO = background()


def finish(buf):
    rgb = buf[:, :, :3] + (1 - buf[:, :, 3:]) * STUDIO
    return np.ascontiguousarray(np.clip(rgb[:, :, ::-1]*255+.5, 0, 255).astype(np.uint8))


def label(f, s, x, y, scale=.6, color=LIGHT, weight=1):
    cv2.putText(f, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def canvas(width):
    return np.full((H+152, width, 3), INK, np.uint8)


def spread(seen, full, deg, stats, anon=None):
    img = canvas(W*2)
    img[76:76+H] = np.hstack([seen, full])
    img[76:76+H, W-1:W+1] = INK
    if anon:
        for i, name in enumerate(anon):
            label(img, name, 32+W*i, 49, .96, LIGHT, 2)
        label(img, f'{deg:03} DEG', 32, H+122, .78, LIGHT, 2)
        return img
    for i, (name, sub, color) in enumerate([
        ('01   UPRIGHT VIEWS', '72 CAMERAS', GOLD), ('02   FULL SURFACE', 'REFERENCE', TEAL)]):
        x = i*W
        img[23:53, x+30:x+35] = color
        label(img, name, x+50, 48, .82, LIGHT, 2)
        label(img, sub, x+W-185, 47, .61, GRAY)
    label(img, f'ROLL   {deg:03} DEG', 30, H+124, .82, LIGHT, 2)
    start, end, y = 295, 1050, H+115
    cv2.line(img,(start,y),(end,y), (82, 74, 68), 2)
    for d in range(0,361,90):
        x = round(start+(end-start)*d/360)
        cv2.line(img,(x,y-6),(x,y+6), GRAY, 1)
    cv2.circle(img, (round(start+(end-start)*deg/360),y), 7, TEAL, -1, cv2.LINE_AA)
    label(img, 'OPEN GAPS', 1120, H+122, .61, GRAY)
    label(img, f"{stats['hole_pct']:5.2f}%", 1253, H+125, .84, GOLD, 2)
    label(img, 'CV  /  011    +    G3', 1495, H+122, .62, LIGHT)
    return img


def trace(car, states, i):
    img = canvas(1280)
    img[76:76+H,:W] = car
    label(img, 'CINEVERSE     /     011', 31, 48, .77, LIGHT, 2)
    label(img, 'PHYSON     +     RIGID BODY', W+28, 48, .68, TEAL, 2)
    t = np.array([s['center'] for s in states])
    dist = np.linalg.norm(t[i]-t[0])
    label(img, 'CAMERA FOLLOWS CENTER', 32, H+122, .63, GRAY)
    label(img, f'SAMPLE   {i:02}  /  40', 566, H+122, .69, LIGHT)
    label(img, 'PLAN VIEW     /     XY', W+30, 135, .6, GRAY)
    x0, y0 = W+31, 215
    for k in range(11):
        x = x0+34*k
        cv2.line(img,(x,166),(x,292),(68, 63, 53))
    for k in range(-1,3):
        y = y0+34*k
        cv2.line(img,(x0,y),(x0+340,y),(68, 63, 53))
    points = np.int32(np.array([x0,y0]) + (t[:,:2]-t[0,:2])*[3.4,-3.4])
    cv2.polylines(img,[points],False,GRAY,1,cv2.LINE_AA)
    cv2.polylines(img,[points[:i+1]],False,TEAL,3,cv2.LINE_AA)
    cv2.circle(img,tuple(points[i]),7,GOLD,-1,cv2.LINE_AA)
    label(img,'0 m',x0,320,.54,GRAY)
    label(img,'100 m',x0+277,320,.54,GRAY)
    for k,(key, val) in enumerate((('NATIVE TIME',f'{i/10:3.1f} s'),
                                    ('DISPLACEMENT',f'{dist:.2f} m'),
                                    ('CENTER Z',f'{t[i,2]:.3f} m'))):
        y = 386+80*k
        label(img,key,x0,y,.58,GRAY)
        label(img,val,x0+170,y,.83,LIGHT,2)
    label(img,'10 Hz   /   NO INTERPOLATION',x0,H+121,.60,TEAL)
    return img


class Movie:
    def __init__(self, path, width, fps):
        self.path, self.width, self.fps = path, width, fps
        self.pixel_hash = hashlib.sha256()
        self.child = subprocess.Popen(['ffmpeg','-hide_banner','-nostdin','-v','error','-xerror','-n',
            '-f','rawvideo','-pix_fmt','bgr24','-s', f'{width}x{H+152}', '-r', str(fps), '-i','pipe:0',
            '-an','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
            '-c:v','libx264','-preset','fast','-crf','14','-threads','3','-colorspace','bt709',
            '-color_primaries','bt709','-color_trc','bt709','-movflags','+faststart',str(path)],
            stdin=subprocess.PIPE)

    def __enter__(self):
        return self

    def write(self, bgr):
        require(bgr.shape == (H+152,self.width,3) and bgr.dtype == np.uint8,'frame layout')
        raw = bgr.tobytes()
        self.pixel_hash.update(raw)
        self.child.stdin.write(raw)

    def __exit__(self, typ, value, tb):
        try:
            self.child.stdin.close()
        finally:
            code = self.child.wait()
        require(code == 0,'encoder')

    def audit(self, count):
        record = media(self.path,count=count,fps=self.fps,size=(self.width,H+152),compare=True)[0]
        require(record.get('media_contract') and record['unique_decoded_frames']==count,'media verification')
        record['raw_sha256'] = self.pixel_hash.hexdigest()
        return record


def frame_pair(raster, pose, keep):
    full = raster.draw(**pose)
    limited = raster.draw(**pose, keep=keep)
    stats = metric(full, limited, raster.p[:,19])
    return finish(limited[0]), finish(full[0]), stats


def scan_view(img, deg):
    f = canvas(W)
    f[76:76+H] = img
    label(f,'CINEVERSE    /    011',26,48,.72,LIGHT,2)
    label(f,'3DGS    +    CONTROLLED ROLL',361,47,.56,GRAY)
    label(f,f'{deg:03} DEG',718,48,.74,TEAL,2)
    label(f,'CAMRY    /    PHONE CAPTURE',26,H+117,.59,LIGHT)
    label(f,'Neel Gajera    /    CC BY 4.0',524,H+117,.55,GRAY)
    x = int(W*deg/360)
    f[H+76:H+80,:x] = TEAL
    return f


def real_prints(folder, poses, record):
    work = folder/'scan'
    work.mkdir()
    capture = Capture(work, WORK.parent/'camry.ply')
    cloud = capture.cloud
    record['scan_binding'] = binding(cloud,poses)
    record['scan_points'] = len(cloud)
    record['scan_xyz_cov_sha256'] = digest(cloud[:,:12])
    with Movie(folder/'native.mp4',1280,10) as film:
        for i, pose in enumerate(poses['native']):
            cam = camera(target=np.asarray(pose['center']))
            buf, _ = capture.draw(**pose, cam=cam)
            film.write(trace(finish(buf),poses['native'],i))
    record['native'] = film.audit(41)
    with Movie(folder/'scan.mp4',W,24) as film:
        for i, pose in enumerate(poses['sweep']):
            buf, _ = capture.draw(**pose)
            img = finish(buf)
            if i==0:
                start = img
            if i==120:
                record['scan_closure_mae_8bit'] = float(cv2.absdiff(start,img).mean())
                break
            if 3*i in ANGLES:
                require(cv2.imwrite(str(folder/f'scan-{i*3}.png'),img),'scan image')
            film.write(scan_view(img,i*3))
    record['scan'] = film.audit(120)


def run(folder, poses):
    p = pack(asset011.build())
    r = Raster(folder, p)
    keep = r.observed()
    parts = {}
    for code in np.unique(p[:,19]):
        mask = p[:,19]==code
        parts[str(int(code))] = [int(mask.sum()),int(keep[mask].sum())]
    record = dict(cloud_sha256=digest(p), visibility_sha256=digest(keep),
                  samples=len(p), kept=int(keep.sum()), parts_total_kept=parts,
                  bounds_m=[p[:,:3].min(0).tolist(),p[:,:3].max(0).tolist()],
                  binding=binding(p,poses))
    metrics = []
    with Movie(folder/'sweep.mp4',W*2,24) as film:
        for i, pose in enumerate(poses['sweep']):
            limited, full, stats = frame_pair(r,pose,keep)
            metrics.append(dict(deg=i*3, **stats))
            if i == 0:
                start = limited.copy(), full.copy()
            if i == 120:
                record['closure_mae_8bit'] = [float(cv2.absdiff(x,y).mean())
                                             for x,y in zip(start,(limited,full))]
                break
            if i*3 in ANGLES:
                for name, img in [('limited',limited), ('full',full)]:
                    require(cv2.imwrite(str(folder/f'{name}-{i*3}.png'),img),'review image')
            film.write(spread(limited,full,i*3,stats))
    record['sweep'] = film.audit(120)
    record['measurements'] = metrics
    real_prints(folder,poses,record)
    return record


def sources():
    return {n:file_hash(Path(__file__).with_name(n)) for n in
            ('asset011.py','scan011.py','cloud011.py','splat011.cpp','render011.py','pose011.py','audit.py')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('slot',choices=['candidate','replay'])
    args = parser.parse_args()
    inputs = dict(scripts=sources(), poses=file_hash(PUBLIC/'poses.json'),
                  protocol=file_hash(PUBLIC/'protocol.md'),supplement=file_hash(PUBLIC/'scan.md'),
                  source_scan=SHA)
    require(file_hash(WORK.parent/'camry.ply')==SHA,'check capture before reserving')
    if args.slot == 'replay':
        prior = json.loads((WORK/'candidate/receipt.json').read_bytes())
        require(prior['inputs']==inputs,'inputs changed')
    folder = WORK/args.slot
    folder.mkdir(parents=True,exist_ok=False)
    receipt = dict(slot=args.slot,reserved_utc=datetime.now(timezone.utc).isoformat(),inputs=inputs)
    (folder/'reservation.json').write_text(json.dumps(receipt)+'\n')
    t0, c0 = time.monotonic(), time.process_time()
    try:
        result = run(folder,json.loads((PUBLIC/'poses.json').read_bytes()))
        require(inputs['scripts']==sources(),'changed while running')
        if args.slot == 'replay':
            require(prior['result']==result,'replay difference')
        receipt.update(result=result,status='complete')
    except BaseException as e:
        receipt.update(status='failed',error=type(e).__name__)
        raise
    finally:
        receipt.update(wall_s=round(time.monotonic()-t0,4),process_cpu_s=round(time.process_time()-c0,4),
                       peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                      (1048576 if sys.platform=='darwin' else 1024),2))
        (folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(args.slot,receipt['status'],receipt['wall_s'],result['sweep']['sha256'])


if __name__ == '__main__':
    main()
