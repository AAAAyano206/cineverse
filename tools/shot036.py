"""One continuous seven-second shot. Original road, body dynamics and synchronized Foley."""
from batch017 import launch,save,require,sha,write
import numpy as np
import cv2
import hashlib
import subprocess
import json
import sys

from audit import media
from mirror034 import Shot,project,rx,X,Y,W,H
from sparks035 import Scrape,SPARKS
from foley036 import write_wav
from motion029 import roof_crush_weight

PICKS=[0,24,28,33,39,44,50,52,56,70,114,167]
FINALE=SPARKS+['foley036.py','shot036.py']
VIGNETTE=np.float32(1.025-.134*((X/W-.5)**2+(Y/H-.5)**2)*2.0)
# No in-frame time labels, fades or cuts. The companion record identifies every sample.


class Finish:
    def __init__(self,scratch,scan):
        self.shot=Shot(scratch,scan)
        self.path=self.shot.data
        self.states=self.path['frames']
        self.scrape=Scrape(self.states)
        self.spray=self.spray_sources()
        rig=self.shot.rig
        f=rig.f
        self.dc=f.dc.copy()
        self.rest=f.rest.copy()
        self.points=f.local.copy()
        self.spin=np.gradient([r['spin'] for r in self.states])*24
        self.update=rig.update
        rig.update=self.expose
        self.wear=np.zeros(len(self.points))
        x,y,z=self.points.T
        self.tooth=np.clip(.45+.25*np.sin(y*273+z*416+2*np.sin(6*x))+.23*np.cos(175*z-7*x)+
                           .18*np.cos(11*x+78*y),.05,1)
        self.paint=(abs(x)<1.92)&((abs(y)>.67)|(z>.42))&(z>-.225)
        self.sky=np.float32([1.054,1.017,.972])

    def expose(self,state):
        # Accumulated abrasion belongs to material points that have approached the road.
        self.update(state)
        rig=self.shot.rig
        f=rig.f
        i=round(state['t']*24)
        if abs(self.spin[i])>3:
            # Convolution with local tangent motion of the measured hub faces, at 1/72 s.
            ids,_,d=rig.wheels[0]
            rel=d@self._spin_matrix(state).T
            tangent=np.stack([rel[:,2],np.zeros(len(d)),-rel[:,0]],axis=1)@rig.A.T
            cov=tangent[:,:,None]*tangent[:,None,:]*(self.spin[i]/72)**2/12
            for p in (f.raw,f.trimmed):
                p[ids,3:12]+=cov.reshape(-1,9)
        if state['contact'] and state['speed']>.4:
            pos=self.points.copy()
            pos[rig.top]+=rig.delta*(state['crush']+state['roof_flex'])
            gap=pos@rx(state['roll'])[2]+state['z']
            density=np.clip(1-np.abs(gap)/.105,0,1)
            self.wear=np.maximum(self.wear,self.paint*density)
        if np.any(self.wear):
            level=(self.wear*self.tooth)[:,None]
            f.dc[:]=self.dc*(1-.78*level)+np.array([.135,.133,.128])*.78*level
            f.rest[:]=self.rest*(1-.68*level[:,:,None])

    @staticmethod
    def _spin_matrix(s):
        from body031 import ry
        return ry(s['spin'])

    def spray_sources(self):
        rng=np.random.default_rng(368)
        particles=[]
        for s in self.states:
            if s['speed']<2:
                continue
            sources=[]
            for sign,label in ((-1,'tire_neg'),(1,'tire_pos')):
                if label in s['contact'] and abs(s['roll'])<.58:
                    sources.extend([(s['x']+x,s['y']+.75*sign,.45) for x in (-1.36,1.36)])
            if s['roof_load']>0 or 'flank_neg' in s['contact']:
                sources.append((s['x']-.33,s['y']+.04,.75))
            for x,y,k in sources:
                for _ in range(int(31*s['speed']/16)):
                    particles.append((s['t'],x+rng.uniform(-.21,.02),y+rng.uniform(-.1,.1),
                               s['speed']*rng.uniform(.18,.68),rng.normal(0,1.1),
                               rng.uniform(.2,2.2),rng.uniform(.08,.36),k))
        return np.array(particles)

    def vapor(self,pic,c,depth,t):
        p=self.spray
        p=p[(p[:,0]<=t)&(t-p[:,0]<p[:,6])]
        if not len(p):
            return pic
        a=p[:,0]*-1+t
        z=.06+p[:,5]*a-4.905*a*a
        xyz=np.stack([p[:,1]+a*p[:,3],p[:,2]+a*p[:,4],z],axis=1)
        xy=np.rint(project(xyz,c)).astype(int)
        d=(xyz-c[:3])@c[9:12]
        mist=np.zeros((H//2,W//2),np.float32)
        for j,(x,y) in enumerate(xy):
            if not (0<=x<W and 0<=y<H and z[j]>=.003 and .5<d[j]<depth[y,x]+.01):
                continue
            r=int(1+27*a[j])
            cv2.circle(mist,(x//2,y//2),r,float(p[j,7]*(1.-a[j]/p[j,6])), -1)
        alpha=cv2.resize(cv2.GaussianBlur(mist,(0,0),2.6),(W,H))[:,:,None]*.39
        return np.uint8(np.clip(pic*(1-alpha)+alpha*np.float32([190,186,180]),0,255))

    def draw(self,i):
        pic,depth,c=self.shot.frame(i)
        s=self.states[i]
        pic=self.vapor(pic,c,depth,s['t'])
        pic=self.scrape.draw(pic,depth,c,s)
        # A single exposure response for the entire scene, including the last second.
        rgb=pic.astype('f')*self.sky
        luma=rgb.mean(axis=2,keepdims=True)
        rgb=luma+(rgb-luma)*.935
        bloom=cv2.GaussianBlur(np.maximum(rgb-172.,0.),(0,0),4.3)
        rgb=(rgb-94.)*1.125+94.+.27*bloom
        rgb+=np.float32([4.,1.,-2.])*(1-np.clip(luma/125.,0.,1.))
        rgb*=VIGNETTE[:,:,None]
        grain=np.random.default_rng(7311+i).normal(0,1.18,(H,W,1)).astype('f')
        return np.ascontiguousarray(np.clip(rgb+grain+.5,0,255).astype(np.uint8))


def check_movie(path):
    receipt=media(path,count=168,fps=24,size=(W,H),compare=True)[0]
    # audit.media's inherited media_contract is a video-only predicate.
    require(receipt.get('status')=='decoded','decode')
    result=subprocess.check_output(['ffprobe','-v','error','-show_entries',
           'stream=codec_type,codec_name,sample_rate,channels,duration,nb_frames','-of','json',str(path)])
    streams=json.loads(result)['streams']
    audio=[s for s in streams if s['codec_type']=='audio']
    receipt['streams']=streams
    receipt['av_contract']=(len(streams)==2 and len(audio)==1 and audio[0]['sample_rate']=='48000'
       and audio[0]['channels']==2 and abs(float(audio[0]['duration'])-7)<.001
       and receipt['frames']==receipt['unique_decoded_frames']==168 and receipt['size']==[W,H]
       and receipt['video_rate']=='24' and receipt['pts_zero_based_uniform']
       and receipt['duration_seconds']==receipt['container_duration_seconds']=='7')
    pcm=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(path),
                                 '-map','0:a:0','-f','s16le','-'])
    receipt['decoded_samples_per_channel']=len(pcm)//4
    receipt['audio_pcm_sha256']=hashlib.sha256(pcm[:336000*4]).hexdigest()
    require(336000<=receipt['decoded_samples_per_channel']<337024,'audio samples')
    return receipt


def test(n,out,scratch,scan):
    require(n==36,'stage')
    film=Finish(scratch,scan)
    wave=scratch/'field.wav'
    sound=write_wav(wave,film.path)
    sound['master']=sha(wave)
    path=out/'runout.mp4'
    args=['ffmpeg','-nostdin','-v','error','-xerror','-n','-f','rawvideo','-pix_fmt','bgr24',
          '-s','1024x576','-r','24','-i','pipe:0','-i',str(wave),'-map','0:v:0','-map','1:a:0',
          '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264',
          '-crf','15','-preset','fast','-threads','3','-colorspace','bt709','-color_primaries','bt709',
          '-color_trc','bt709','-c:a','aac','-b:a','192k','-movflags','+faststart',
          '-metadata','title=Cineverse 036 | Runout',
          '-metadata','comment=Adapted Camry scan by Neel Gajera, CC BY 4.0. Motion, setting and Foley by Cineverse.',str(path)]
    digest=hashlib.sha256()
    enc=subprocess.Popen(args,stdin=subprocess.PIPE)
    try:
        for i in range(168):
            pic=film.draw(i)
            if i in (0,28,39,52,65,79,114,167):
                save(out/f'frame-{i:03}.jpg',pic)
            digest.update(pic.data)
            enc.stdin.write(pic.tobytes())
    finally:
        enc.stdin.close()
        code=enc.wait()
    require(code==0,'encoding')
    receipt=check_movie(path)
    events=film.path['events']
    timing=max(abs(sound['triggers_s'][k]-events[k]) for k in ['side_contact','roof_impact'])
    still=np.array([[r[k] for k in ('x','y','z')] for r in film.states[-13:]])
    drift=float(np.max(np.linalg.norm(still-still[0],axis=1)))
    gate=receipt['av_contract'] and timing<=1/24 and drift<.01
    return dict(movie=receipt,seed=7311,raw_sha256=digest.hexdigest(),sound=sound,events=events,
                drift=drift,max_trigger_error=timing,gate=bool(gate),film_accepted=False,
                finding=f"原速片 {receipt['frames']} 帧、{receipt['duration_seconds']} 秒，PCM 触发误差上限 {timing*1000:.3f} ms，末半秒车体位移 {drift*1000:.2f} mm。")


if __name__=='__main__':
    launch(test,FINALE)
