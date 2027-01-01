"""Swap controller-generated wires while keeping the physical kernel constant. Reuse only arrived histories."""
from mx_ubbranch import *
from mx_flow import DIR
TEST=("surrogate","native_level","native_change","native_both","native_integrator")
def study(r,i,b):
    m,w,nets=b;p=tag(r,i)
    with np.load(verify(DIR/"vdmain"/p)/"live.npz")as f:data=dict(f)
    d,ix=pairs(verify(DIR/"ubbranch"/p));s=sw_sample(r,i)
    items=[];gap=0.
    for k in np.flatnonzero(d["role"]==1):
        t=ix[k];h=d["h"][k];rep=d["rep"][k]
        issued=data["wire"][h,2*rep,1,:33];env=init_world(s,r,i,2,int(rep))
        a=controller(s,m,w[h][0],geometry=False);x=[]
        try:
            for j,u in enumerate(issued):
                y=env.sensed(j)
                if not j:a.start_step(y,s[0]["d"]["m0"],s[3])
                a.ctrl.pi.committed=u.copy();a.step(j,y)
                x.append(sense(a,j,y,u));env.advance(j,u)
            W,past,v=record(a,x,nets["paired"],d["cmd"][t])
            np.testing.assert_allclose(v,d["state"][k],atol=1.e-9,rtol=0)
            anchor=d["uv"][t];drift=d["uv"][k]-anchor
            rows=[]
            for j,q in enumerate(W):
                u=d["usim"][t,j];g=d["usim"][k,j]-u
                def simulate_pair(base,delta):
                    def score(v):return cost(evaluate(q,base,v,False),past)[0][:30]
                    return score(delta)-score(np.zeros_like(delta))
                z=np.stack([simulate_pair(u,g),simulate_pair(anchor,g),simulate_pair(u,drift),simulate_pair(anchor,drift),d["high"][k]-d["high"][t]])
                gap=max(gap,float(abs(z[0]-(d["pred"][k,j]-d["pred"][t,j])).max()))
                rows.append(z)
            items.append(dict(delta=np.mean(rows,0),truth=d["true"][k]-d["true"][t],old=d["true"][t]))
        finally:env.reset_parameters()
    plant.robot.cache_clear();assert gap<1.e-7
    return items,dict(n=len(items),gap=gap)
def plan():
    q={tag(r,i):Task("mx_ucswap.py",(r,i),files=BFILES+("mx_uawire.py","mx_ucswap.py",DIR/"ubbranch"/tag(r,i)/"done.json",
         DIR/"vdmain"/tag(r,i)/"done.json",DIR/"ubbranch/summary/done.json"))for r,i in POP}
    q["summary"]=Task("mx_ucswap.py",("summary",),tuple(q));return q
def grade(out):
    ids=[];data=[];gaps=[];rows=[]
    for j,(r,i)in enumerate(POP):
        p=dep(tag(r,i));c=json.loads((p/"result.json").read_text());gaps.append(c["gap"])
        if c["n"]:
            ids.extend([j]*c["n"]);data.append(dict(np.load(p/"impact.npz")))
    x={k:np.concatenate([a[k]for a in data])for k in data[0]};ids=np.array(ids);assert len(ids)==833
    for group,b in (("all",ids>=0),("known",ids%4<2),("novel",ids%4>=2)):
        t=x["truth"][b];v=x["old"][b];risk=(t[:,6:]>1.e-7).any(1);high=(t[:,6:]>.05*v[:,6:]+1.e-7).any(1)
        for j,k in enumerate(TEST):
            a=x["delta"][b,j];warn=(a[:,6:]>1.e-7).any(1);diff=abs(a-t)
            rows.append(dict(group=group,method=k,n=len(t),parents=len(set(ids[b])),alert=int(warn.sum()),correct=int((warn&risk).sum()),
                 false_alarm=int((warn&~risk).sum()),miss=int((~warn&risk).sum()),miss_high=int((high&~warn).sum()),
                 force_mN=1000.*diff[:,:2].mean(),current_mA=1000.*diff[:,np.r_[6:12,18:24]].mean(),
                 torque_mNm=1000.*diff[:,np.r_[12:18,24:30]].mean()))
    export(out/"swap.csv",rows);result(dict(n=len(ids),gap=max(gaps)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        items,b=study(*map(int,sys.argv[1:]),bank())
        if items:np.savez(out/"impact.npz",**packseq(items))
        result(b)
