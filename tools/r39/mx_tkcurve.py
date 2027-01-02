"""Change only the finite-response operator. Use the TJ reference coordinate and fallback."""
from mx_tjplan import (SOURCE_J,POP,TOP,DIR,Task,verify,dep,result,link,plans,tag,export,os,sys,np,Path,json,initialize,
                      observe,record,envs,plant,sw_sample,packseq,setup)
from tj_law import coefficients,revise,observed,wire,T,amplitude,backtrack,direct,EPS
from mx_tkcheck import predict
from td_twin import torch,tensor,target
from tk_order import states,MODES
from mx_tkfit import models,paths,KF
from mx_tdfit import models as old
NEW=("cone","dispersion","fixed_mean","cone_fee","nodual","post")
KIND=(*NEW,"read_cone","cone_small")
CF=tuple(dict.fromkeys(SOURCE_J+KF+("mx_tkcheck.py","mx_tkfit.py","mx_tkcurve.py","mx_tjplan.py",
     TOP/"experiments/r39/tk_control.md",DIR/"tkfit/summary/done.json",DIR/"tgref/summary/done.json",
     *(p/"done.json"for k in NEW if k!="post" for p in paths(k)))))
def init():
    setup(86441)
    return initialize(),{k:(models(k)if k!="post"else old("paired"))for k in NEW}
def post(x,nets):
    moves=.55*x["alpha"][0]+EPS*np.concatenate([np.eye(48),-np.eye(48)])
    d=tensor(observed(x),"cpu")
    a=torch.as_tensor(moves[None],dtype=torch.float32)
    with torch.no_grad():
        raw=[m(*target(d),a)for m in nets]
        z={k:torch.stack([p[k]for p in raw]).mean(0)for k in raw[0]}
        v=states(z,d["prefix"],d["past"])["fee"][0].numpy().astype(float)
    return np.repeat(((v[:48]-v[48:])/(2.*EPS)).T[None],3,axis=0)
def step(s,m,w,n,r,i,den,x,nets):
    a,d,h=observe(s,m,w,r,i,den)
    np.testing.assert_array_equal(h,x["hist"])
    v,c,p,geo,*_=record(a,d,n)
    np.testing.assert_array_equal(p,x["past"])
    cases=envs(v,x);grads=coefficients(x,{k:nets[k]for k in NEW if k!="post"})
    grads["post"]=post(x,nets["post"]);plans=[];meta=[]
    for k in NEW:
        H=revise(x,grads[k]);d0,confirm=direct(H,geo,"coarse")
        q,t=backtrack(cases,p,d0)
        fallback=amplitude(q)<1.e-12
        if fallback:q=x["alpha"][0].copy()
        plans.append(q);meta.append(np.r_[confirm,t,int(fallback)])
    out=np.stack([*plans,plans[0],plans[0]*.36])
    H=np.einsum("tca,na->ntc",x["joint_M"].astype(float),out)
    H[-2]=wire(x,[plans[0]],nets["cone"])[0]
    assert np.isfinite(out).all() and np.isfinite(H).all()and not H[:,:6].any()
    assert abs(out@T.T).max()<=.00080001
    return dict(alpha=out,H=H,proof=np.stack(meta))
def run(r,i,inputs,b):
    (m,weights,n),nets=b
    s=sw_sample(r,i);data=[]
    for j in range(6):
        x={k:q[j]for k,q in inputs.items()}
        data.append(step(s,m,weights[j//2][0],n,r,i,2+2*(j%2),x,nets))
    plant.robot.cache_clear()
    return packseq(data)
def plan():
    jobs={tag(r,i):Task("mx_tkcurve.py",(r,i),files=CF+(link(r,i),))for r,i in POP}
    jobs["summary"]=Task("mx_tkcurve.py",("summary",),tuple(jobs));return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        result(dict(n=len(a),methods=KIND,fallback=np.sum([v["fallback"]for v in a],0).tolist(),
                    peak=max(v["peak"]for v in a)))
    else:
        r,i=map(int,sys.argv[1:]);d=run(r,i,plans(r,i),init())
        np.savez(out/"trial.npz",**d)
        result(dict(peak=float(abs(d["alpha"]@T.T).max()),fallback=d["proof"][...,-1].astype(int).sum(0).tolist()))
