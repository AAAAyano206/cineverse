from rgbd187 import *
def questions(name):
    return {line.split('|')[0]:line.split('|')[1:] for line in (PUB/name/'protocol.md').read_text().splitlines()
            if line[:3].isdigit() and line[3:4]=='|'}

class Book:
    def __init__(self,name,first):
        self.spec=questions(name)
        self.start=first
        self.rows={}
    def add(self,n,valid,**values):
        key=str(n)
        assert n==self.start+len(self.rows) and key in self.spec
        question,rule=self.spec[key]
        self.rows[key]=dict(question=question,rule=rule,measured=values,decision='达到本项条件' if valid else '未达到本项条件')

def focus(cams):
    v=np.array([c.R[:,2] for c in cams])
    a=np.eye(3)-v[:,:,None]*v[:,None,:]
    return np.linalg.solve(a.sum(0),(a@np.array([c.t for c in cams])[...,None]).sum(0).ravel())

def angle(a,b):
    return np.rad2deg(np.arccos(np.clip((a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1),-1,1)))

def percentile(a,p=50):
    return float(np.percentile(a,p))

