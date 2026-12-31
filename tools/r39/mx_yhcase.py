"""Enumerate every relative motor violation under the original 5% rule, including very small denominators."""
from mx_yhgrade import *
from mx_yhseries import predictions
from mx_yhscene import history
from mx_yhplan import asset
from mx_yhexec import commands
from zs_read import PEAK
def gap(v,J,past,d):
    x=np.maximum(v.max(0),past)
    return np.maximum((v+J@d).max(0),past)-x
def describe(r,i):
    p=verify(DIR/"yhexec"/tag(r,i))
    with np.load(p/"closed.npz")as f:d=f["y"]
    b,_=original(r,i);y=np.concatenate((b,d),2)[...,16:]
    base=y[:,:,:1]
    high=y>1.05*base+1.e-7
    rows=[];failures=[]
    for j,k in enumerate(LABELS):
        if not high[:,:,j].any():continue
        a=base[:,:,0];v=y[:,:,j]
        f=high[:,:,j];t=(v-a)/np.maximum(1.e-12,a)
        for h,l,c in np.argwhere(f):
            failures.append(dict(root=r,i=i,method=k,history=h,repeat=l//2,density=(2,4)[l%2],unit="A"if c//6 in (0,2)else"Nm",
              axis=c%6+1,metric=("I","T","Ipeak","Tpeak")[c//6],old=a[h,l,c],new=v[h,l,c],
              delta=v[h,l,c]-a[h,l,c],percent=t[h,l,c]*100.))
    if not high[:,:,LABELS.index("robust")].any():return rows,failures
    x=history(r,i);e=predictions(r,i)
    q=np.load(verify(DIR/"yhplan"/tag(r,i))/"plan.npz")["alpha"]
    for k in ("physics","joint","robust","coarse","smaller","conservative","no_feedback","physical_packet","ideal_hold"):
        j=LABELS.index(k);slot=MODES.index(k)if k in MODES else MODES.index("robust")
        for h in range(3):
            a=q[h,slot];p=x["past"][h]
            D=np.vstack((x["DG"][h],e["D"][h]))[:,24]@a
            post=gap(x["X"][h,:,30:43],x["K"][h,:,30:43],p,a)[7]
            changed=gap(e["joint_z"][h,:,30:43],e["joint_J"][h],p,a)[7]
            for t in range(4):
                old=base[h,t,0,18];val=y[h,t,j,18]
                rows.append(dict(root=r,i=i,history=h,repeat=t//2,density=(2,4)[t%2],method=k,
                      max_mrad=float(abs(T@a).max()*1000.),old_mNm=1000.*old,new_mNm=1000.*val,
                      difference_mNm=1000.*(val-old),percent=100.*(val-old)/max(old,1.e-12),
                      high=int(high[h,t,j,18]),base_guess_mNm=D[0]*1000.,worst_guess_mNm=D.max()*1000.,
                      agreeing=int((D<=1.e-7).sum()),scenarios=len(D),finite_prior_mNm=post*1000.,finite_learned_mNm=changed*1000.))
    return rows,failures
def plan():
    f=F+("mx_yhcase.py","mx_yhgrade.py","mx_yhseries.py","mx_yhscene.py",DIR/"yhgrade/summary/done.json")
    f+=tuple(DIR/g/tag(r,i)/"done.json"for g in ("yhexec","yhbench","yhplan")for r,i in POP)
    return {"summary":Task("mx_yhcase.py",files=f)}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);a=[];b=[]
    for r,i in POP:
        v,u=describe(r,i);a.extend(v);b.extend(u)
    export(out/"case.csv",a);export(out/"severe.csv",b)
    result(dict(cases=len(a),severe=len(b),parents=len(set((x["root"],x["i"])for x in b)),
       selected=len(set((x["root"],x["i"])for x in a))))
