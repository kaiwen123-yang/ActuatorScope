"""Control-equivalent forks. The true-state, future-noise and fresh-noise arms are scorer diagnostics."""
from mx_ubbranch import *
from ub_roll import ResponseArm,predicted_contact,environments,surface,OBS
from jx_episode import NOISE
from zk_io import load_control,weigh
G=("estimated_clean","estimated_tape","true_clean","true_tape","estimated_new","true_new")
DRAWS=4
def estimated(a,mu,z,noise):
    obj=ResponseArm(a.ref["q"],a.coef,a.j,True)
    obj.restore(a.obs.filter.obs.device.o.state());obj.fn=predicted_contact();obj.sub=2
    obj.x[:30]+=mu[11:41];obj.x[32:44]+=mu[41:53]
    obj.args[0][30:36]*=np.clip(1.+mu[:6],.55,1.55)
    e=environments(surface(a,dict(nominal=a.ref["nominal"]),mu)[:4],50)
    obj.step(a.ctrl.pi.last,e)
    return act(a,z,lambda t:obj.x[OBS].copy()+noise[t],lambda t,u:obj.step(u,e))
def single(r,i,m,w):
    s=sw_sample(r,i);p=tag(r,i)
    with np.load(verify(DIR/"vdmain"/p)/"live.npz")as f:d=dict(f)
    src,ref=pairs(verify(DIR/"ubbranch"/p))
    cases=[];error=0.
    for j in np.flatnonzero(src["role"]==1):
        h=src["h"][j];rep=src["rep"][j];wire=d["wire"][h,rep*2,1,:33]
        env=init_world(s,r,i,2,int(rep));prefix=[];packets=[]
        try:
            for k,u in enumerate(wire):
                packets.append(env.sensed(k).copy());prefix.append(env.advance(k,u))
            st=env.o.state();tr=np.vstack(prefix);goal=s[0]["ref"]["request"]
            old=ref[j];mu=src["state"][old]
            prior=np.stack([observer(s,m,w[h][0],packets,wire).sensor.estimate[-1]])
            np.testing.assert_array_equal(prior[0].astype("f"),src["raw"][old,53:66])
            original=env.c["noise"][33:64].copy()
            assert np.all(env.c["meter"][33:64]==1.)
            draws=np.random.default_rng([73051,r,i,int(rep)]).normal(size=(DRAWS,31,12))*NOISE
            data=[]
            for l in (old,j):
                z=src["cmd"][l];values=[]
                for kind in (0,1):
                    item=[]
                    for noise in [np.zeros_like(original),original,*draws]:
                        a=observer(s,m,w[h][0],packets,wire)
                        if not kind:u,y=estimated(a,mu,z,noise)
                        else:
                            env.o.restore(st)
                            u,y=act(a,z,lambda t:env.o.x[OBS].copy()+noise[t],lambda t,c:env.advance(t+33,c))
                        v=actual(np.vstack((tr,y)),goal)
                        if not kind and len(item)==0:error=max(error,float(abs(u-src["uv"][l]).max()))
                        if kind and len(item)==1:error=max(error,float(abs(u-src["wire"][l]).max()),float(abs(v-src["true"][l]).max()))
                        item.append(v)
                    values.append(item)
                data.append(values)
            cases.append(np.stack(data))
        finally:env.reset_parameters()
    plant.robot.cache_clear();assert error<1.e-7,error
    return cases,dict(n=len(cases),gap=error)
def plan():
    f=BFILES+("mx_ufnoise.py","mx_uawire.py","jx_episode.py",TOP/"experiments/r39/uf_noise.md",DIR/"ubbranch/summary/done.json")
    q={tag(r,i):Task("mx_ufnoise.py",(r,i),files=f+tuple(DIR/g/tag(r,i)/"done.json"for g in ("ubbranch","vdmain")))for r,i in POP}
    q["summary"]=Task("mx_ufnoise.py",("summary",),tuple(q));return q
def join(out):
    rows=[];d=[];ids=[];gaps=[];var=[]
    for j,(r,i)in enumerate(POP):
        p=dep(tag(r,i));a=json.loads((p/"result.json").read_text());gaps.append(a["gap"])
        if a["n"]:ids.extend([j]*a["n"]);d.append(np.load(p/"fork.npz")["y"])
    x=np.concatenate(d);ids=np.array(ids);assert x.shape==(833,2,2,DRAWS+2,30)
    for group,idx in (("all",ids>=0),("known",ids%4<2),("novel",ids%4>=2)):
        y=x[idx];s=y[:,1]-y[:,0];t=s[:,1,1];base=y[:,0,1,1]
        risk=(t[:,6:]>1.e-7).any(-1);high=(t[:,6:]>1.e-7+.05*base[:,6:]).any(-1)
        for name,k,l in zip(G,(0,0,1,1,0,1),(0,1,0,1,2,2)):
            v=s[:,k,l]if l<2 else s[:,k,l:].mean(1)
            m=y[:,0,k,l]if l<2 else y[:,0,k,l:].mean(1)
            warn=(v[:,6:]>1.e-7).any(-1);severe=(v[:,6:]>1.e-7+.05*m[:,6:]).any(-1);delta=abs(t-v)
            rows.append(dict(group=group,method=name,n=len(y),alarm=int(warn.sum()),increased=int(risk.sum()),miss=int((~warn&risk).sum()),
              false_alarm=int((warn&~risk).sum()),high=int(high.sum()),high_missed=int((~severe&high).sum()),high_false=int((severe&~high).sum()),
              force_mN=1000.*delta[:,:2].mean(),current_mA=1000.*delta[:,np.r_[6:12,18:24]].mean(),shaft_mNm=1000.*delta[:,np.r_[12:18,24:30]].mean()))
        for k,name in enumerate(("estimated","true")):
            a=s[:,k,2:,6:];u=y[:,0,k,2:,6:]
            for amount in (0.,.01,.05):
                hits=(a>amount*u+1.e-7).any(-1).sum(1)
                var.append(dict(group=group,model=name,threshold=amount,n=len(hits),never=int((hits==0).sum()),
                   sometimes=int(((hits>0)&(hits<DRAWS)).sum()),always=int((hits==DRAWS).sum()),cells=int(hits.sum())))
    export(out/"noise.csv",rows);export(out/"repeat.csv",var)
    result(dict(n=len(ids),calls=len(ids)*4*(DRAWS+2),draws=DRAWS,gap=max(gaps)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":join(out)
    else:
        v,b=single(*map(int,sys.argv[1:]),load_control(["fuse"]),weigh())
        if v:np.savez(out/"fork.npz",y=v)
        result(b)
