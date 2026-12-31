"""Extract exactly the (4 packets, unit noise) delayed policies from their immutable decisions.
The historical companion file for OBS[1] remains a record of the 3-packet schedules only."""
from mx_wcsum import GRAPHS,ROOTS,N,STEP,tag,OBS,MODES,REPS,SOURCES
from wc_locked import integrate,PRE
from wb_value import evaluate,permitted
from wc_stream import simulate,TESTS,table
from mx_flow import DIR,verify
import numpy as np,torch
PANEL=OBS.index((4,1));ARM=MODES.index("delayed")
assert OBS[PANEL]==(4,1)and OBS[1]==(3,1)and PANEL!=1
F=SOURCES+("mx_wcsum.py","wc_stream.py","mx_wcstream.py","wc_replay.py",DIR/"wcsum/summary/done.json",DIR/"wcstream/summary/done.json")
def noise(r,j):
    return np.random.default_rng([r,j,62807]).normal(size=(STEP,2,REPS,4,2))
def select(r,start):
    path=verify(DIR/GRAPHS[ROOTS.index(r)]/tag(start))
    book=dict(np.load(path/"estimates.npz"))
    source=dict(np.load(path/"policies.npz"))
    data=source["setting"];ref=source["incumbent"]
    for i,k in enumerate(("direct","selected")):
        np.testing.assert_array_equal(book[k][:,ARM,1],source["choice"][:,i])
    take=np.stack([book[k][:,ARM,PANEL]for k in ("direct","selected")],1).astype(int)
    # Only the old preparations needed for the original rate bound and the already chosen plans are evaluated.
    uniq,back=np.unique(np.r_[np.arange(28),take.ravel(),ref[:,0]],return_inverse=True)
    assert np.array_equal(uniq[:28],np.arange(28))
    idx=back[28:28+2*STEP].reshape(STEP,2);inc=back[-STEP:]
    assert np.array_equal(uniq[idx],take)and not np.any(take[:,0]!=source["choice"][:,0])
    pre=PRE[uniq];I=torch.arange(STEP,device="cuda")
    j,h=[torch.as_tensor(a.copy(),device="cuda")for a in (inc,ref[:,1])]
    y,x=integrate(data,40,pre);f,t=integrate(data,80,pre)
    cap=y[:,0,torch.arange(28,device="cuda"),torch.arange(28,device="cuda")%7,3].amax(1)
    legal=permitted(y,f,"both",(I,j,h),cap)
    assert legal[I,j,h].all()
    lookup=torch.as_tensor(idx,device="cuda")
    gather=lambda v:torch.stack([v[I,:,lookup[:,a]]for a in (0,1)],2)
    allow=torch.stack([legal[I,lookup[:,a]]for a in (0,1)],1)
    # Replaying the two frozen preparations must exactly recover the selected optimum's value.
    # Both are present. No unselected alternative or evaluation outcome can replace them.
    y2,x2,f2,t2=map(gather,(y,x,f,t))
    old=torch.stack([y[I,:,j,h],f[I,:,j,h]],1).cpu().numpy()
    np.testing.assert_allclose(old,source["old"],atol=1.e-11,rtol=0.)
    d=dict(setting=data,incumbent=ref,choice=take,mean=x2.transpose(1,2).cpu().numpy(),
           forecast=y2.transpose(1,2).cpu().numpy(),valid=allow.cpu().numpy(),old=old)
    np.testing.assert_allclose(d["forecast"][:,0],source["forecast"][:,0],atol=1.e-11,rtol=0.)
    np.testing.assert_array_equal(d["valid"][:,0],source["valid"][:,0])
    # Local indices of these two candidates are 0 and 1. Their decision losses are compared
    # with the full-search receipts in the original column identified by meaning.
    from wb_value import outcome
    X=noise(r,start);pair=[]
    for v in (0,1):
        pair.append(outcome(y2,x2,f2,t2,allow,torch.full_like(I,v),4,1,X,True))
    D,A=pair
    checks=dict(direct_read=D["R"],active_read=A["R"],blind_A=A["B"],blind_D=D["B"],
                delta=D["R"]-A["R"],delta_fine=D["Rfine"]-A["Rfine"],first=D["first"]-A["first"],
                draw32=D["observed"]-A["observed"],RMS=old[:,1,:,1].mean(1)-A["RMS"],
                peak=old[:,1,:,2].mean(1)-A["peak"])
    gap=max(float(abs(arr-book[k][:,ARM,PANEL]).max())for k,arr in checks.items())
    assert gap<1.e-9,gap
    d.update(matched=checks["first"],value=checks["delta_fine"])
    return d,dict(n=STEP,root=r,first=start,packets=4,noise=1,mismatch=int((take[:,1]!=source["choice"][:,1]).sum()),
                  gap=gap,tests=len(checks)*STEP,branches=len(uniq)*STEP*49*4)
def score(d,r,start):
    e=noise(r,start)[:,:,0]
    extra=np.random.default_rng([r,start,62833]).normal(size=(STEP,3,4,2))
    eta=np.concatenate([np.tile(e,(1,5,1,1)),extra],1)
    y,choice,_=simulate(d,e,80,TESTS[:2])
    avg=(y[:,1,:,0]-y[:,2,:,0]).mean(1)
    gap=float(max(abs(y[:,0]-d["old"][:,1,:,:3]).max(),abs(avg-d["matched"]).max()))
    assert gap<1.e-8,gap
    v,q,t=simulate(d,eta,160,TESTS,True)
    changed=d["choice"][:,0]!=d["choice"][:,1]
    assert np.array_equal(v[~changed,1],v[~changed,2])
    return dict(y=v,which=q,time_ms=t),gap
