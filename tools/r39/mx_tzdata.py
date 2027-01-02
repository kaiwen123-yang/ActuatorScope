"""Generate additional histories under changes of the feedback rule independent of true stiffness."""
from mx_trdata import (FILES,material,noise,play,law,plant,np,bound,moved,DIR,TOP,Task,verify,dep,
        result,export,Path,os,sys,json)
from tl_plant import pack
from mx_trfit import inputs
from mx_core import Geometry
from mx_policy import Pad
ROOT=4910011
GROUP=16
COUNT=1536
F=FILES+("mx_trfit.py","mx_trdata.py","mx_tzdata.py","mx_policy.py",
        TOP/"experiments/r39/tz_data.md",DIR/"trdata/summary/done.json",DIR/"trgrade/summary/done.json")
class Surrogate(Pad):
    def __init__(self,tr,r,i):
        super().__init__(Geometry(tr.q0),"damped",tr.target[:,3],False,.35)
        rng=np.random.default_rng([r,i,976507])
        self.stiff=rng.uniform(540.,1280.)
        use=i//4%2
        self.mix=.33*use;self.b=5.*use;self.last_height=None;self.smooth=0.
    def act(self,t,q,amps,seen):
        dz=self.g.terms(q)[-1][2]
        v=0. if self.last_height is None else (dz-self.last_height)/.05
        self.last_height=dz
        dist=self.g.p0[2]-dz
        force=max(0.,self.stiff*dist-self.b*v) if dist>0 else 0.
        self.smooth=self.mix*self.smooth+(1.-self.mix)*force
        self.sensor=True
        z=super().act(t,q,amps,self.smooth)
        self.sensor=False
        return z
def sample(r,i,h,shift,dose):
    tr,pr,g=material(r,i,"pad",h,"fit")
    if shift:tr,_=moved(tr,r,i)
    factor=np.random.default_rng([r,i,2,89852]).uniform(.85,2.05)if shift else 1.
    op=bound(play,noise=lambda *a,**kw:factor*noise(*a,**kw))
    ctrl=Surrogate(tr,r,i)
    d=op(tr,pr,g,r,i,dose,policy=ctrl)
    return {k:d[k]for k in ("x","prior","physics","y")},float(tr.e[0,3]),ctrl.stiff
def one(i):
    a=[];targets=[];prior=[]
    for shift in (0,1):
        b=[]
        for h in (0,1):
            c=[]
            for dose in (0.,.0016*(1. if (i//4+2)%2 else -1.)):
                d,z,k=sample(ROOT,i,h,shift,dose)
                c.append(d);targets.append(z);prior.append(k)
            v=pack(c)
            np.testing.assert_array_equal(v["x"][0,:4],v["x"][1,:4]);b.append(v)
        w=pack(b)
        np.testing.assert_array_equal(w["x"][0,:,:3],w["x"][1,:,:3]);a.append(w)
    assert len(set(targets))==len(set(prior))==1
    return pack(a),targets[0],prior[0]
def tag(i):return "p"+str(i)
def plan():
    q={tag(i):Task("mx_tzdata.py",(i,),files=F)for i in range(0,COUNT,GROUP)}
    q["summary"]=Task("mx_tzdata.py",("summary",),tuple(q));return q
def run(i,n=GROUP):
    cases,a,b=zip(*(one(j)for j in range(i,i+n)))
    z={k:v.astype("f") for k,v in pack(cases).items()}
    plant.robot.cache_clear()
    assert z["x"].shape==(n,2,2,2,76,98)and all(np.isfinite(x).all()for x in z.values())
    return z,a,b
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(tag(i))/"result.json").read_text())for i in range(0,COUNT,GROUP)]
        a,b=[np.concatenate([q[k] for q in v])for k in ("stiff","controller")]
        result(dict(parents=len(a),episodes=len(a)*8,correlation=np.corrcoef(a,b)[0,1]))
    else:
        i=int(sys.argv[1])
        z,a,b=run(i)
        np.savez(out/"pad.npz",**z,k=np.asarray(a))
        result(dict(i=i,stiff=a,controller=b))
