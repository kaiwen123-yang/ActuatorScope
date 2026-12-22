"""Control outcomes, feedback opportunities and paired mechanism effects over whole parents."""
from common import *
import abc_loop as l, abc_score as score
def read(tag):
    seed,n=l.TAGS[tag]
    sig=np.append(l.signature(),sha(l.ROOT/(tag+"_history.npz")))
    rows=[]
    for i in range(0,n,8):
        with np.load(l.ROOT/f"{tag}_{i:04d}.npz") as d:
            check(np.array_equal(d["sig"],sig),"history or rollout stale")
            rows.append(d["rows"])
    a=np.concatenate(rows)
    check(a.shape==(n,2,9,2,28) and np.isfinite(a).all(),"shape")
    np.testing.assert_array_equal(a[:,:,:,0,18:22],a[:,:,:,1,18:22])
    np.testing.assert_array_equal(a[:,:,1,:,18],a[:,:,2,:,18])
    np.testing.assert_allclose(a[...,0],a[...,1]+2*a[...,2]+2*a[...,3],atol=1.e-9)
    return a
def summarize(tag):
    x=read(tag);n=len(x);draws=score.draws(n)
    cases={}
    for ch,h in (("clean",x[:,:1]),("coarse",x[:,1:]),("balanced",x)):
        rows={k:h[:,:,i:i+1] for i,k in enumerate(l.POLICIES[:6])}
        rows["joint"]=h[:,:,6:]
        y={k:v.mean((1,2,3)) for k,v in rows.items()}
        desc={};pairs={}
        for name,q in y.items():
            desc[name]=dict(mean=q[:,:6].mean(0).tolist(),
                worst5=float(np.sort(q[:,0])[-int(np.ceil(.05*n)):].mean()),
                seedcost=rows[name][...,0].mean((0,1,3)).tolist(),
                bytask=[float(q[k::4,0].mean()) for k in range(4)],
                intervention_fraction=float((rows[name][...,18:]!=0).mean()))
        for ca,cb in [("hold","robust"),("lock","robust"),("map","robust"),("mean","robust"),
                      ("robust","joint"),("lock","joint"),("robust","known"),("mean","joint")]:
            d=y[ca][:,:5]-y[cb][:,:5]
            lo,hi=np.quantile(draws@d,[.025,.975],axis=0)
            different=(rows[ca][...,18:]!=rows[cb][...,18:]).any((1,2,3))
            first=np.where(different.any(1),different.argmax(1),10)
            pair=ca+"-"+cb
            pairs[pair]=dict(delta=d.mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist(),
                better=int((d[:,0]>1.e-7).sum()),worse=int((d[:,0]< -1.e-7).sum()),
                first=np.bincount(first,minlength=11).tolist(),worst=float(d[:,0].min()),worst_id=int(d[:,0].argmin()),
                wins_over_one=int((d[:,0]>1).sum()),losses_over_one=int((d[:,0]<-1).sum()))
        cases[ch]=dict(results=desc,comparisons=pairs)
        print(tag,ch,[(k,round(z["mean"][0],5)) for k,z in desc.items()],flush=True)
    report("abc_loop_"+tag,source=sha(Path(__file__)),physics=l.signature().tolist(),
           seed=l.TAGS[tag][0],parents=n,columns=["cost","tracking","current","shaft","saturation","terminal_mrad"],
           views=cases)
if __name__=="__main__":
    verify()
    for tag in ("match","offset"):summarize(tag)
