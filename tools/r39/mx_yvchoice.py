"""Hindsight selection ceilings and suffix-to-suffix transfer. Reuses existing trajectories."""
from mx_yvexec import POP,DIR,tag,LABELS,Task,np,verify,export,result,Path,os,TOP
from dx_contactctl import DRY,joint_contact
from itertools import combinations
def plan():
    f=tuple(DIR/"yvexec"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_yvchoice.py",files=("mx_yvexec.py","mx_yvplan.py","dx_contactctl.py","qx_stats.py",
                TOP/"experiments/r39/yv_ceiling.md",DIR/"yvgrade/summary/done.json",*f))}
def levels(x):
    a=x.all((1,2,3)).any(1)
    b=x.all((2,3)).any(-1).all(1)
    c=x.all(3).any(-1).all((1,2))
    d=x.any(-1).all((1,2,3))
    assert np.all(a<=b)and np.all(b<=c)and np.all(c<=d)
    return dict(fixed=int(a.sum()),history=int(b.sum()),suffix=int(c.sum()),unlimited=int(d.sum()))
def select(u,g):
    f=u[:,:,:2].all((1,2,3));survive=u[:,:,2:].all((1,2,3))
    gain=g[:,:,:2].min((1,2,3))
    chosen=np.where(f,gain,-np.inf).argmax(1)
    offered=f.any(1);good=survive[np.arange(len(chosen)),chosen]&offered
    anyok=(f&survive).any(1)
    assert np.all(good<=anyok)
    return dict(offered=int(offered.sum()),transferred=int(good.sum()),other_available=int((anyok&~good).sum()),
      none_available=int((offered&~anyok).sum()),no_start=int((~offered).sum()))
def rank(x,slots,draws):
    i,j=np.array(list(combinations(slots,2))).T
    d=x[:,:,:,:,i]-x[:,:,:,:,j]
    p=(d>DRY).sum(2);q=(d< -DRY).sum(2)
    a=(p*q).sum((1,2,3));b=(((p+q)*(p+q-1))//2).sum((1,2,3))
    assert a.shape==(len(x),)and np.all(a<=b)
    rate=a[draws].sum(1)/b[draws].sum(1)
    assert np.isfinite(rate).all()
    return dict(reversed=int(a.sum()),decisive=int(b.sum()),rate=a.sum()/b.sum(),
                 low=np.quantile(rate,.025),high=np.quantile(rate,.975))
def run(out):
    x=[]
    for r,i in POP:
        with np.load(verify(DIR/"yvexec"/tag(r,i))/"repeated.npz")as z:x.append(z["y"])
    y=np.stack(x);assert y.shape==(144,3,10,2,len(LABELS),40)and np.isfinite(y).all()
    assert [i for r,i in POP]==list(range(72))*2 and len(set(r for r,i in POP))==2
    rows=[];transfer=[];ranks=[];rng=np.random.default_rng(68071)
    for group,h in (("all",np.ones(len(y),bool)),("known",np.arange(len(y))%4<2),("novel",np.arange(len(y))%4>=2)):
        U=y[h];b=U[...,:1,:]
        for panel,start in (("five",2),("with_wa",1)):
            v=U[...,start:,:];p=joint_contact(v,b);d=v-b;g=-d[...,1]
            vals=dict(force=p["force"],task=p["task"],rms=p["task"]&(d[...,16:28]<=DRY).all(-1),
                 peaks=p["task"]&(d[...,28:]<=DRY).all(-1),full=p["joint"],large=p["joint"]&(g>.01))
            for kind,z in vals.items():
                for subset,t in (("initial",z[:,:,:2]),("all",z)):
                    rows.append(dict(group=group,panel=panel,metric=kind,subset=subset,n=len(U),**levels(t)))
            transfer.append(dict(group=group,panel=panel,n=len(U),**select(p["joint"],g)))
        m=len(U)//2
        draws=np.concatenate([j*m+rng.integers(0,m,(4096,m))for j in range(2)],1)
        for name,ix in (("five",range(2,7)),("effect",(0,2)),("matched",(5,3))):
            for term,j in (("force",0),("slide",1),("pressure",4),("I_rms5",20),("T_peak1",34)):
                ranks.append(dict(group=group,panel=name,metric=term,n=len(U),**rank(U[...,j],ix,draws)))
    export(out/"ceiling.csv",rows);export(out/"transfer.csv",transfer);export(out/"flip.csv",ranks)
    result(dict(systems=len(y),bootstrap=4096,seed=68071,methods=list(LABELS),rows=len(rows)))
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
