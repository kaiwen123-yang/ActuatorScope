"""System-paired panel, no re-selection. Each system has twelve execution cells."""
from vd_run import *
from mx_vcref import METHODS
from dx_contactctl import joint_contact
from scipy.stats import binomtest
from math import comb
NAMES=(*METHODS,*PRE,*EXTRA)
PRIMARY=("coarse","physical","one","no_pose")
PAIRS=tuple(("combined",k)for k in (*PRIMARY,"wa","wide","short","rolling","early","late","fixed","gru","single","tangent"))+(
    ("rolling","late"),("early","late"),("pulse","combined"),("late","coarse"),("coarse","wa"),("coarse","no_model"))
BASE=("vcref","vdmain","vdextra")
def refs(r,i):
    return tuple(DIR/g/tag(r,i)/"done.json"for g in BASE)
def case(r,i):
    a=[]
    for k,f in zip(BASE,refs(r,i)):
        with np.load(verify(f.parent)/("scores.npz"if k=="vcref"else"live.npz"))as d:a.append(dict(d))
    orig=a[0];live={k:np.concatenate([x[k]for x in a[1:]],2)for k in a[1]}
    y=np.concatenate((orig["y"],live["y"]),2)
    assert y.shape==(3,4,len(NAMES),40)and np.isfinite(y).all()
    gap=float(abs(live["wire"][...,:6,:]-orig["wire"][:,:,None,:6,:]).max())
    assert gap==0. and abs(live["z"]).max()<=CAP+1.e-9
    return y,orig,live
def sets():
    i=np.arange(len(POP));r=np.array(POP)[:,0]
    return {"all":i,"novel":i[i%4>=2],"known":i[i%4<2],**{str(k):i[r==k]for k in np.unique(r)},
          **{s:i[i%4==k]for k,s in enumerate(("memory","rate","play","reversal"))}}
def interval(d,index,seed=70525):
    rng=np.random.default_rng(seed)
    roots=np.array(POP)[:,0];a=np.zeros(8192)
    for g in np.unique(roots):
        q=index[roots[index]==g];a+=d[q][rng.integers(0,len(q),(len(a),len(q)))].sum(1)
    return np.quantile(a/len(index),[.025,.975])
def grade(y,out):
    full=[];pairs=[];parents=[];haz=[];hrows=[];axes=[];b=y[...,:1,:];diff=y-b
    z=joint_contact(y,b);ok=z["joint"];g=-diff[...,1]*1.e3;allof=lambda x:x.all((1,2))
    task=allof(z["task"]);end=allof(ok);big=allof(ok&(g>10.))
    burden=diff[...,16:];rel=burden/np.maximum(b[...,16:],1.e-12)
    high=z["over5"].any((1,2))
    event=burden>1.e-7
    values=dict(force=allof(z["force"]),xy=allof(z["kinematic"]),task=task,
      rms=task&~event[...,:12].any((1,2,4)),peaks=task&~event[...,12:].any((1,2,4)),joint=end,large=big,over5=high)
    assert np.array_equal(end,values["rms"]&values["peaks"])
    cont=dict(slide_mN=g.mean((1,2)),force_mN=-diff[...,0].mean((1,2))*1000.,slide_min=g.min((1,2)),
        planar_um=-1000.*diff[...,3].mean((1,2)),worst_pct=100*rel.max((1,2,4)))
    cols=[k+str(i)for k in ("I_rms","T_rms","I_peak","T_peak")for i in range(1,7)]
    for j,k in enumerate(NAMES):
        for h,(r,i) in enumerate(POP):
            parents.append(dict(root=r,parent=i,method=k,**{f:int(a[h,j])for f,a in values.items()},
                   cells=int(ok[h,:,:,j].sum()),**{f:a[h,j]for f,a in cont.items()}))
            if high[h,j]:
                p=rel[h,:,:,j];a,c,u=np.unravel_index(p.argmax(),p.shape)
                haz.append(dict(root=r,parent=i,method=k,history=a,repeat=c//2,density=2+2*(c%2),channel=cols[u],
                    old_milli=b[h,a,c,0,u+16]*1000,new_milli=y[h,a,c,j,u+16]*1000,pct=100*p[a,c,u]))
    for label,idx in sets().items():
        for j,k in enumerate(NAMES):
            full.append(dict(group=label,method=k,n=len(idx),**{f:int(a[idx,j].sum())for f,a in values.items()},
                    cells=int(ok[idx,:,:,j].sum()),**{f:a[idx,j].mean()for f,a in cont.items()},
                    maximum_pct=cont["worst_pct"][idx,j].max()))
            if label in ("all","novel","known")and k in ("coarse","combined","late","rolling","early","physical","pulse","one"):
                q=event[idx,:,:,j].any((1,2));good=task[idx,j]
                for c,name in enumerate(cols):
                    x=good&q[:,c]
                    axes.append(dict(group=label,method=k,channel=name,n=len(idx),task=int(good.sum()),
                          fail=int(x.sum()),only=int((x&(q.sum(1)==1)).sum()),over5=int((rel[idx,:,:,j,c]>.05).any((1,2)).sum())))
        for left,right in PAIRS:
            j,k=map(NAMES.index,(left,right))
            for f,a in (("joint",end),("task",task),("large",big),("over5",high),("slide_mN",cont["slide_mN"])):
                d=a[:,j].astype(float)-a[:,k];q=d[idx]
                up=int((q>0).sum());dn=int((q<0).sum())
                lo,hi=("","")if label not in ("novel","all","known")or f not in ("joint","slide_mN")else interval(d,idx)
                p=(binomtest(up,up+dn).pvalue if up+dn else 1.)if f!="slide_mN"else ""
                v=dict(group=label,left=left,right=right,metric=f,n=len(idx),delta=q.mean(),higher=up,lower=dn,p=p,holm="",lo=lo,hi=hi)
                pairs.append(v)
                if label=="novel"and left=="combined"and right in PRIMARY and f=="joint":hrows.append(v)
    assert len(hrows)==4
    a=0.
    for i,q in enumerate(sorted(hrows,key=lambda x:x["p"])):
        a=max(a,min(1.,(4-i)*q["p"]));q["holm"]=a
    for k,rows in (("scores",full),("pairs",pairs),("parents",parents),("high",haz),("axes",axes)):
        if rows:export(out/(k+".csv"),rows)
    return len(parents),len(haz)
def plan():
    f=FILES+("mx_vegrade.py","mx_vcref.py","dx_contactctl.py","mx_vdmain.py","mx_vdextra.py",
        *(DIR/k/"summary"/"done.json"for k in BASE),*(q for r,i in POP for q in refs(r,i)))
    return {"summary":Task("mx_vegrade.py",files=f)}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    a=np.stack([case(r,i)[0]for r,i in POP])
    m,h=grade(a,out)
    result(dict(roots=sorted(set(r for r,i in POP)),n=len(POP),cells=int(np.prod(a.shape[:-1])),
        methods=len(NAMES),parents=m,high=h))
