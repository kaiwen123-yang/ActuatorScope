"""Actual non-inferiority checks for the synchronized arm. The primary comparison uses novel 463 only."""
from mx_vicontrol import *
from mx_viref import METHODS
from mx_vegrade import sets,interval
from scipy.stats import binomtest
from dx_contactctl import joint_contact
from mx_yadirect import bound
ALL=(*METHODS,*NAMES)
PAIRS=(("guarded","coarse"),("guarded","once"),("guarded","neutral"),("guarded","tail"),
       ("guarded","tiny"),("guarded","short"),("once","coarse"),("tail","coarse"),
       ("neutral","coarse"),("tiny","coarse"),("tiny_guard","tiny"),("tiny_guard","guarded"))
def plan():
    names=("viref","vicontrol")
    f=VI+("mx_vigrade.py","mx_viref.py","mx_vegrade.py",*(DIR/g/"summary"/"done.json"for g in names),
        *(DIR/g/tag(r,i)/"done.json"for r,i in POP for g in names))
    return {"summary":Task("mx_vigrade.py",files=f)}
def get(r,i):
    with np.load(verify(DIR/"viref"/tag(r,i))/"scores.npz")as f,np.load(verify(DIR/"vicontrol"/tag(r,i))/"controls.npz")as x:
        z=np.concatenate((f["y"],x["y"]),2)
        assert np.array_equal(x["u"][:,:,:,:30],np.broadcast_to(f["wire"][:,:,None,:30],x["u"][:,:,:,:30].shape))
        hold=f["wire"][:,:,None,25:];u=x["u"][:,:,:,25:]
        delta=u-hold
        r0=np.max(abs(delta),axis=(-1,-2))
        return dict(y=z,meta=x["stats"],wire=r0,adjusted=(abs(u[:,:,0,38-25:]-u[:,:,1,38-25:]).max((-1,-2))>1.e-10))
def report(out):
    v=packseq([get(r,i)for r,i in POP]);y=v["y"];p=joint_contact(y,y[...,:1,:]);gain=y[...,:1,1]-y[...,1]
    assert y.shape==(144,3,4,len(ALL),40)and np.isfinite(y).all()
    values={f:p[f].all((1,2))for f in ("force","task","joint")}
    values.update(large=(p["joint"]&(gain>.01)).all((1,2)),high=p["over5"].any((1,2)))
    rows=[];cases=[];tests=[];effects=[]
    for j,k in enumerate(ALL):
        for h,(r,i)in enumerate(POP):
            cases.append(dict(root=r,parent=i,method=k,**{name:int(a[h,j])for name,a in values.items()},
                    cells=int(p["joint"][h,:,:,j].sum()),slide_mN=gain[h,:,:,j].mean()*1.e3,
                    min_mN=gain[h,:,:,j].min()*1.e3,
                    worst_pct=100.*((y[h,:,:,j,16:]-y[h,:,:,0,16:])/np.maximum(y[h,:,:,0,16:],1.e-12)).max()))
    for group,I in bound(sets,POP=POP)().items():
        for j,k in enumerate(ALL):
            rows.append(dict(group=group,method=k,n=len(I),**{name:int(a[I,j].sum())for name,a in values.items()},
             cells=int(p["joint"][I,:,:,j].sum()),slide_mN=gain[I,:,:,j].mean()*1000.,
             full_mN=(y[I,:,:,0,0]-y[I,:,:,j,0]).mean()*1000.))
        for j,k in enumerate(NAMES):
            b=v["meta"][I,:,:,j]
            effects.append(dict(group=group,method=k,n=len(I),history_count=len(I)*12,
              first=int((b[...,0,6]>1.e-10).sum()),second=int((b[...,1,6]>1.e-10).sum()),
              first_umrad=1.e6*b[...,0,6].mean(),second_umrad=1.e6*b[...,1,6].mean(),
              peak_actual_mrad=1000.*v["wire"][I,:,:,j].max()))
        for left,right in PAIRS:
            j,k=map(ALL.index,(left,right))
            for f,x in (("joint",values["joint"]),("task",values["task"]),("large",values["large"]),("high",values["high"]),("slide_mN",gain.mean((1,2))*1.e3)):
                d=x[:,j].astype(float)-x[:,k]
                u=int((d[I]>0).sum());b=int((d[I]<0).sum())
                lower,upper=bound(interval,POP=POP)(d,I)if group in ("all","novel")and f in ("joint","slide_mN")else ("","")
                tests.append(dict(group=group,left=left,right=right,metric=f,n=len(I),delta=d[I].mean(),better=u,worse=b,
                  p=(binomtest(u,u+b).pvalue if u+b else 1.)if f!="slide_mN"else "",low=lower,high=upper))
    for k,t in (("scores",rows),("paired",tests),("parents",cases),("updates",effects)):export(out/(k+".csv"),t)
    result(dict(roots=ROOTS,n=len(POP),methods=len(ALL),calls=int(np.prod(y.shape[:-1])),changed=int(v["adjusted"].sum())))
if __name__=="__main__":report(Path(os.environ["MX_OUT"]))
