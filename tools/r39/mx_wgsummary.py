"""Correct the time dimension in the secondary motion table. Read-only recovery of all 288 signed nodes."""
from mx_wgtrial import (GRID,tag,NAMES,READ,EARLY,SOURCES,DIR,Task,verify,result,packseq,export,
         joint_contact,latent,adjust,tables,Path,np,os,json)
from mx_flow import digest,summary
G=DIR/"wgtrial"
def frozen(k):return verify(G/k)
def report(out):
    plans=[];scores=[];status=[]
    for r,i in GRID:
        t=tag(r,i);q=frozen("v"+t)
        scores.append(np.load(q/"actual.npz")["y"]);plans.append(dict(np.load(frozen(t)/"ready.npz")))
        status.append(json.loads((q/"result.json").read_text()))
    d=packseq(plans);y=np.stack(scores)
    idx=NAMES.index
    pairs=[("five",v)for v in ("physics","surface","small","single","seven","noise","late","equal","no_pose","hold_read","wide","nr")]
    pairs.extend([(a+"_"+v,b+"_"+v)for a,b in (("early","hold"),("active","hold"),("active","early"))for v in ("read","risk")])
    pairs.extend([(v+"_read",v+"_masked")for v in READ])
    s=tables(out,"ramp",y,NAMES,pairs,{"all":list(range(1,len(NAMES))),"early":list(range(1,len(EARLY)))})
    adjust(out,"g3")
    eta=np.array([latent(r,i)[2].mean()-1. for r,i in GRID])
    true=np.array([latent(r,i)[0] for r,i in GRID])
    rows=[]
    for i,name in enumerate(NAMES):
        z=d["z"][:,:,i];u=d["u"][:,:,i]
        assert u.shape==(144,3,49,6)and z.shape==(144,3,39,6)
        delta=u.copy();delta[:,:,10:]+=z
        rows.append(dict(method=name,histories=len(y)*3,early=(abs(u).max((-2,-1))>1.e-10).sum(),
                  late=(abs(z).max((-2,-1))>1.e-10).sum(),dose_mrad=abs(delta).max((-2,-1)).mean()*1000.,
                  first=int(joint_contact(y[:,0,0,i],y[:,0,0,0])["joint"].sum())))
    export(out/"motion.csv",rows)
    rows=[]
    for j,v in enumerate(READ):
        f=d["shift"][:,:,j]
        h=np.where(abs(f)<=.045,0,np.where(f>0,2,1))
        rows.append(dict(history=v,n=len(y),trials=f.size,correct=int((h==true[:,None]).sum()),mae=abs(f-eta[:,None]).mean()))
    export(out/"belief.csv",rows)
    effect=[];rng=np.random.default_rng(63047)
    W=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for r in ROOTS])/144.
    for metric in ("full_N","slide_N","task","joint","over5"):
        def fetch(k,t):return s[metric][:,idx(k+"_"+t)].astype(float)
        for a,b in (("early","hold"),("active","hold"),("active","early")):
            total=fetch(a,"read")-fetch(b,"read")
            direct=fetch(a,"masked")-fetch(b,"masked")
            extra=(fetch(a,"read")-fetch(a,"masked"))-(fetch(b,"read")-fetch(b,"masked"))
            assert abs(extra+direct-total).max()<1.e-9
            for q,delta in (("net",total),("masked",direct),("interaction",extra)):
                lo,hi=np.quantile(W@delta,[.025,.975])
                effect.append(dict(metric=metric,arm=a,reference=b,component=q,n=len(y),delta=delta.mean(),low=lo,high=hi))
    export(out/"effects.csv",effect)
    result(dict(roots=ROOTS,n=len(y),rules=len(NAMES),logical=len(y)*12*len(NAMES),calls=sum(q["calls"]for q in status),
          checks=sum(q["checks"]for q in status),gap=max(q["gap"]for q in status),direction=float(d["check"].max()),
          info_fd_median=float(np.median(d["gap"])),info_fd_max=float(d["gap"].max()),fd_over_01=int((d["gap"]>.01).sum())))
def plan():
    state=summary(G)
    assert state["done"]in (288,289)and state["failed"]in (["summary"],[])
    m=json.loads((G/"manifest.json").read_text())
    assert all(digest(Path(name))==key for name,key in m["inputs"].items())
    extra=[G/"manifest.json",G/"state.json"]
    for r,i in GRID:
        t=tag(r,i);x=G/t/"done.json";v=G/("v"+t)/"done.json"
        assert json.loads(v.read_text())["deps"]=={t:digest(x)}
        extra.extend([x,v])
    if state["failed"]:
        path=G/"summary/run001/log"
        assert "delta[:,10:]+=z"in path.read_text()and "could not be broadcast"in path.read_text()
        extra.append(path)
    return {"final":Task("mx_wgsummary.py",files=SOURCES+tuple(extra))}
if __name__=="__main__":report(Path(os.environ["MX_OUT"]))
