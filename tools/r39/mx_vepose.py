"""Confirm actual command and position changes, leverage and time of first touch. Scorer only."""
from mx_vegrade import *
from zk_io import init_world
def measure(r,i):
    y,o,x=case(r,i)
    s=sw_sample(r,i);g=s[0]["geo"];ref=s[0]["ref"]["request"]
    hold=[];hand=[];touch=[];check=0.
    for h in range(3):
        for c in range(4):
            env=init_world(s,r,i,(2,4)[c%2],c//2)
            try:
                v=np.vstack([env.advance(j,u)for j,u in enumerate(o["wire"][h,c])])
                q=v[::50,12:18];hold.append(q)
                hand.append(np.stack([g.terms(p)[3]for p in q]))
                t=np.flatnonzero(v[:,50]>1.e-7)
                touch.append(int(t[0])if len(t)else 3200)
                err=v[1000:2300,50]-ref[1000:2300,3]
                check=max(check,abs(float((err@err/1300.)**.5-y[h,c,0,1])))
            finally:env.reset_parameters()
    plant.robot.cache_clear();assert check<1.e-8,check
    v=x["q"].reshape(12,-1,64,6);D=x["J"].reshape(12,-1,64,3,6)
    u=x["wire"].reshape(v.shape);a=o["wire"].reshape(12,1,64,6)
    q=np.stack(hold)[:,None];M=np.stack(hand)[:,None]
    t=np.array(touch)[:,None]
    tip=lambda x:abs(x[...,2,:]).max(-1)
    disp=v-q;n=np.eye(6)-np.linalg.pinv(M)@M
    null=np.einsum("bntij,bntj->bnti",n,disp)
    assert abs(np.einsum("bntij,bntj->bnti",M,null)).max()<1.e-8
    first=abs(u-a).max(-1)>1.e-12;steps=np.where(first.any(-1),first.argmax(-1),64)
    action=steps*50<np.minimum(t,x["touch"].reshape(12,-1))
    lever=1.e6*(tip(M)-tip(D))
    prior=x["estimate"]-x["truth"]
    results=[]
    for phase,l,h in (("entry",6,20),("slide",20,46),("after",38,46)):
        def av(x):return x[:,:,l:h].mean((0,2))
        def energy(z):return av((z*z).sum(-1))*1.e6
        results.append(np.stack((energy(disp),energy(null),av(lever),av(abs(lever)),energy(u-a),action.mean(0),
             av(abs(prior.reshape(12,-1,64)))*1000.,av(tip(M)).repeat(len(PRE+EXTRA))*1.e3),-1))
    q=x["detail"]
    assert np.all(q[...,0][q[...,0]>0]<=32)
    return np.stack(results),q,check
def run(out):
    rows=[];calls=[];allx=[];errs=[];count=0
    for j in range(0,len(POP),6):
        v=np.load(dep("c"+str(j))/"geometry.npz");allx.append(v["metrics"]);calls.append(v["detail"]);errs.append(v["error"])
    x=np.concatenate(allx);a=np.concatenate(calls)
    assert x.shape==(144,3,len(PRE+EXTRA),8)
    for group,I in sets().items():
        for j,k in enumerate(PRE+EXTRA):
            for l,phase in enumerate(("entry","slide","after")):
                z=x[I,l,j].mean(0)
                rows.append(dict(group=group,method=k,phase=phase,n=len(I),angle_rms_mrad=np.sqrt(z[0]),
                   null_rms_mrad=np.sqrt(z[1]),null_share=z[1]/max(z[0],1.e-20),arm_improvement_um=z[2],abs_um=z[3],
                   command_mrad=np.sqrt(z[4]),before=round(z[5]*len(I)*12),force_mae_mN=z[6],arm_mm=z[7]))
    timing=[]
    for j,k in enumerate(PRE+EXTRA):
        for t in range(3):
            d=a[:,:,:,j,t].reshape(-1,16);v=d[d[:,0]>0]
            if not len(v):continue
            p=v[v[:,2]>0,2]
            timing.append(dict(method=k,tick=int(v[0,0]),slots=len(v),solved=int(v[:,4].sum()),
                accepted=int((v[:,6]>0).sum()),second=int((v[:,12]>0).sum()),changed=int((v[:,3]>1.e-10).sum()),
                max_change_mrad=v[:,3].max()*1000.,computations=len(p),median_ms=float(np.median(p))if len(p)else "",
                p95_ms=float(np.quantile(p,.95))if len(p)else "",within=int((p<=275.).sum())))
    export(out/"geometry.csv",rows);export(out/"time.csv",timing);result(dict(n=len(x),checks=len(x)*12,gap=float(np.max(errs))))
def plan():
    f=FILES+("mx_vegrade.py","mx_vepose.py","mx_vcref.py",*(DIR/k/"summary"/"done.json"for k in BASE))
    q={"c"+str(j):Task("mx_vepose.py",(j,),files=f+tuple(q for r,i in POP[j:j+6]for q in refs(r,i)))for j in range(0,len(POP),6)}
    q["summary"]=Task("mx_vepose.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":run(out)
    else:
        j=int(sys.argv[1]);z,t,g=zip(*(measure(r,i)for r,i in POP[j:j+6]))
        np.savez(out/"geometry.npz",metrics=z,detail=t,error=g);result(dict(n=len(z),gap=max(g)))
