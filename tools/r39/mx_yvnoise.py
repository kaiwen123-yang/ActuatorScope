"""Separate sensor-induced common cost fluctuations, response noise, and reversals.
This is conditional on the fixed plant and candidate set, not a forecaster error decomposition.
"""
from mx_yvexec import POP,DIR,tag,LABELS,Task,np,verify,export,result,Path,os
from dx_contactctl import DRY,joint_contact
from itertools import combinations
UNITS=("N","N","mm","mm","N","N")+("A",)*6+("Nm",)*6+("A",)*6+("Nm",)*6
TERMS=("force","slide","plane","sliding_xy","pressure","release")+tuple(k+str(i)for k in ("I_rms","T_rms","I_peak","T_peak")for i in range(1,7))
def plan():
    files=tuple(DIR/"yvexec"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_yvnoise.py",files=("mx_yvexec.py","mx_yvplan.py","dx_contactctl.py","qx_stats.py",
        DIR/"yvgrade/summary/done.json",*files))}
def compare(x):
    # Final dimensions are suffix, candidate, metric. Population energies use equal weights.
    s=x.shape[1];m=x.shape[2]
    R=x-x.mean(1,keepdims=True)
    common=R.mean(2,keepdims=True)
    E=lambda a:(a*a).mean((0,1,2))
    ref=E(R);base=E(common);d=E(R-common)
    assert np.allclose(base+d,ref,rtol=1.e-9,atol=1.e-25)
    i,j=np.array(list(combinations(range(m),2))).T
    g=x[:,:,i]-x[:,:,j];avg=g.mean(1,keepdims=True)
    p=(g>DRY).sum(1);n=(g< -DRY).sum(1)
    noise=E(g-avg)*s/(s-1)
    signal=E(avg)-noise/s
    pairs=s*(s-1)//2
    # Mean over all distinct ordered draws. An individual unbiased component may be negative.
    cross=((g.sum(1)**2-(g*g).sum(1))/(s*(s-1))).mean((0,1))
    assert np.allclose(signal,cross,rtol=1.e-9,atol=1.e-24)
    assert np.allclose(signal+noise,E(g),rtol=1.e-9,atol=1.e-24)
    assert np.allclose(d*(2.*m/(m-1))*s/(s-1),noise,rtol=1.e-9,atol=1.e-24)
    return dict(energy=ref,shared=base,residual=d,total_diff=E(g),persistent=signal,random=noise,
           changed=(p*n).sum((0,1)),decisive=(((p+n)*(p+n-1))//2).sum((0,1)),
           any_change=((p*n)>0).sum((0,1))),len(x)*len(i)*pairs
def audit():
    # All samples have the same ranking despite common fluctuations.
    y=np.arange(10.)[None,:,None,None]+np.array([0.,1.,2.])[None,None,:,None]
    a,n=compare(y);assert n==135 and a["residual"][0]==a["changed"][0]==0. and a["persistent"][0]>0
    z=np.tile(np.array([-1.,1.]),5)[None,:,None,None]*np.array([-1.,1.])[None,None,:,None]
    a,n=compare(z);assert a["shared"][0]==0. and a["changed"][0]==25 and a["decisive"][0]==n==45
    t,n=compare(np.zeros_like(z));assert t["decisive"][0]==0.
def run(out):
    audit();allx=[]
    for r,i in POP:
        with np.load(verify(DIR/"yvexec"/tag(r,i))/"repeated.npz")as z:allx.append(z["y"])
    y=np.stack(allx);assert y.shape==(144,3,10,2,7,40)and np.isfinite(y).all()
    rows=[];failure=[];rescue=[]
    for group,h in (("all",np.ones(144,bool)),("known",np.arange(144)%4<2),("novel",np.arange(144)%4>=2)):
        u=y[h];x=u.transpose(0,1,3,2,4,5).reshape(-1,10,7,40)[...,np.r_[:6,16:40]]
        for panel,names in (("five",LABELS[2:]),("fixed_amp_rule",LABELS[2:6]),("effect",("hold","coarse")),
                            ("matched",("shifted","expanded")),("scale",("shifted","small"))):
            ix=[LABELS.index(k)for k in names]
            a,n=compare(x[:,:,ix,:])
            for j,k in enumerate(TERMS):
                rows.append(dict(group=group,panel=panel,metric=k,unit=UNITS[j],systems=int(h.sum()),streams=len(x),actions=len(ix),
                          trials=n,**{f:v[j]for f,v in a.items()}))
        q=joint_contact(u,u[...,:1,:])
        f=q["joint"].all((1,2,3))
        for j,k in enumerate(LABELS[1:],1):
            z=u[...,j,16:]-u[...,0,16:]
            task=q["task"][...,j].all((1,2,3))
            risk=(z>DRY).any((1,2,3))
            assert np.array_equal(f[:,j],task&~risk.any(1))
            for i,term in enumerate(TERMS[6:]):
                failure.append(dict(group=group,method=k,metric=term,n=len(task),task=int(task.sum()),full=int(f[:,j].sum()),
                     failed=int((task&risk[:,i]).sum()),only=int((task&risk[:,i]&(risk.sum(1)==1)).sum())))
            for l,b in enumerate(LABELS[1:],1):
                rescue.append(dict(group=group,method=k,other=b,n=len(task),both=int((f[:,j]&f[:,l]).sum()),
                              left=int((f[:,j]&~f[:,l]).sum()),right=int((~f[:,j]&f[:,l]).sum()),neither=int((~f[:,j]&~f[:,l]).sum())))
    export(out/"variance.csv",rows);export(out/"failure.csv",failure);export(out/"paired.csv",rescue)
    result(dict(systems=len(y),draws=10,conditions=60,methods=list(LABELS),checks=3,rows=len(rows)))
if __name__=="__main__":run(Path(os.environ["MX_OUT"]))
