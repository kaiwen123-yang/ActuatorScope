"""New transmission-only roots: count true reuse, conditional risk, paired C outcomes and refusals."""
from mx_vncontrol import *
from mx_vnref import METHODS
from mx_vegrade import interval
ALL=(*METHODS,*VM)
TESTS=(("tail","coarse"),("strict","coarse"),("guarded","coarse"),("tiny","coarse"),("coarse","wa"),("tail","guarded"),("tail","tiny"))
def plan():
    f=VF+("mx_vnref.py","mx_vngrade.py","mx_vegrade.py",*(DIR/k/"summary"/"done.json"for k in ("vnref","vncontrol")),
       *(DIR/k/tag(r,i)/"done.json"for k in ("vnref","vncontrol") for r,i in POP))
    return {"summary":Task("mx_vngrade.py",files=f)}
def case(r,i):
    with np.load(verify(DIR/"vnref"/tag(r,i))/"scores.npz")as a,np.load(verify(DIR/"vncontrol"/tag(r,i))/"trial.npz")as b:
        y=np.concatenate((a["y"],b["y"]),axis=2);flag=b["active"]
        assert np.isfinite(y).all()and y.shape==(3,4,len(ALL),40)
        # If a tail adjustment was rejected, reproduce the baseline on the same suffix.
        for j in (0,1):
            idle=flag[:,:,j]==0
            if idle.any():assert abs((b["y"][:,:,j]-a["y"][:,:,5])[idle]).max()<1.e-8
        return dict(y=y,flag=flag)
def grade(out):
    x=packseq([case(r,i)for r,i in POP]);y=x["y"];z=joint_contact(y,y[...,:1,:]);g=(y[...,:1,1]-y[...,1])*1000.
    act=np.zeros_like(g,dtype=int);act[...,len(METHODS):]=x["flag"]
    values={k:z[k].all((1,2))for k in ("force","task","joint")}
    values.update(large=(z["joint"]&(g>10.)).all((1,2)),high=z["over5"].any((1,2)))
    t=g.mean((1,2));v=y[...,16:];base=v[...,:1,:]
    ratio=(v-base)/np.maximum(base,1.e-12)
    roots,parents=np.array(POP).T;assert set(parents%4)=={2,3}and len(set(POP))==144
    rows=[];pairs=[];proof=[];related=[]
    for h,(r,i)in enumerate(POP):
        for j,k in enumerate(ALL):
            proof.append(dict(root=r,parent=i,method=k,**{f:int(a[h,j])for f,a in values.items()},cells=int(z["joint"][h,:,:,j].sum()),
               tail=int(act[h,:,:,j].sum()),slide_mN=t[h,j],min_mN=g[h,:,:,j].min(),worst_pct=100.*ratio[h,:,:,j].max()))
    for label,mask in (("all",parents>=0),("play",parents%4==2),("reversal",parents%4==3),*((str(k),roots==k)for k in ROOTS)):
        I=np.flatnonzero(mask)
        for j,k in enumerate(ALL):
            rows.append(dict(group=label,method=k,n=len(I),**{f:int(a[I,j].sum())for f,a in values.items()},cells=int(z["joint"][I,:,:,j].sum()),
                tail=int(act[I,:,:,j].sum()),activated=int(act[I,:,:,j].any((1,2)).sum()),
                slide_mN=t[I,j].mean(),maximum_pct=100.*ratio[I,:,:,j].max()))
        for left,right in TESTS:
            j,k=map(ALL.index,(left,right))
            for f,a in (("task",values["task"]),("joint",values["joint"]),("high",values["high"]),("slide_mN",t)):
                d=a[:,j].astype(float)-a[:,k];u=int((d[I]>0).sum());v=int((d[I]<0).sum())
                p=(binomtest(u,u+v).pvalue if u+v else 1.)if f!="slide_mN"else ""
                lo,hi=bound(interval,POP=POP)(d,I)if f in ("joint","slide_mN")else ("","")
                row=dict(group=label,left=left,right=right,metric=f,n=len(I),delta=d[I].mean(),higher=u,lower=v,p=p,holm="",low=lo,high=hi)
                if label=="all"and f=="joint"and right=="coarse"and left in ("tail","strict"):related.append(row)
                pairs.append(row)
    assert len(related)==2
    u,v=sorted(related,key=lambda q:q["p"]);u["holm"]=min(1.,2*u["p"]);v["holm"]=max(u["holm"],v["p"])
    for f,a in (("scores",rows),("tests",pairs),("parents",proof)):export(out/(f+".csv"),a)
    result(dict(n=len(y),roots=ROOTS,methods=len(ALL),logical=int(np.prod(y.shape[:-1]))))
if __name__=="__main__":grade(Path(os.environ["MX_OUT"]))
