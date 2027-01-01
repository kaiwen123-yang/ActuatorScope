"""Matched comparisons with and without early scaling and an explicit natural budget."""
from mx_ujrun import *
from mx_ujref import METHODS
from dx_contactctl import joint_contact
from scipy.stats import binomtest
from mx_yadirect import bound
from mx_vegrade import interval
ALL=(*METHODS,*U)
TEST=(("double","coarse"),("small_double","tiny"),("double","single"),("single","coarse"),("small_double","coarse"),
      ("tiny","coarse"),("coarse","no_model"),("coarse","wa"))
def get(r,i):
    with np.load(verify(DIR/"ujref"/tag(r,i))/"scores.npz")as f,np.load(verify(DIR/"ujrun"/tag(r,i))/"actual.npz")as a:
        y=f["y"].reshape(12,len(METHODS),40)
        cmd=a["commands"]
        # The archived Y baseline stores wire differences as float32.
        coarse=f["wire"].reshape(12,64,6).copy()
        coarse[:,25:]+=f["changed"].reshape(12,2,39,6)[:,0]
        t=abs(cmd[:,:2,:38]-coarse[:,None,:38]).max()
        q=abs(cmd[:,2,:38]-cmd[:,3,:38]).max()
        assert t<1.e-8 and q<1.e-9
        z=np.concatenate((y,a["scores"]),1);codes=a["stats"]
        for k,v in (("single","coarse"),("double","coarse"),("small_double","tiny")):
            inactive=codes[:,U.index(k),6]<=1.e-12
            if inactive.any():
                diff=z[inactive,ALL.index(k)]-z[inactive,ALL.index(v)]
                assert abs(diff).max()<1.e-6,abs(diff).max()
        return dict(y=z,stats=codes,prefix=max(t,q))
def plan():
    f=J+("mx_ujref.py","mx_ujgrade.py","mx_vegrade.py","mx_yadirect.py",*(DIR/g/"summary"/"done.json"for g in ("ujref","ujrun")),
        *(DIR/g/tag(r,i)/"done.json"for r,i in POP for g in ("ujref","ujrun")))
    return {"summary":Task("mx_ujgrade.py",files=f)}
def report(a,out):
    y=a["y"];s=joint_contact(y,y[:,:,:1]);g=(y[:,:,:1,1]-y[...,1])*1000.
    assert y.shape==(144,12,11,40)
    P=a["stats"];v=y[...,16:];b=v[:,:,:1]
    pct=(v-b)/np.maximum(1.e-12,b)
    z={f:s[f].all(1)for f in ("force","task","joint")}
    z.update(large=(s["joint"]&(g>10.)).all(1),high=s["over5"].any(1))
    rows=[];pairs=[];subjects=[];checks=[];update=[]
    for j,k in enumerate(ALL):
        for h,(r,i)in enumerate(POP):
            subjects.append(dict(root=r,parent=i,method=k,**{name:int(x[h,j])for name,x in z.items()},
                            cells=int(s["joint"][h,:,j].sum()),slide_mN=g[h,:,j].mean(),worst_pct=100*pct[h,:,j].max()))
    r,i=np.array(POP).T
    for group,mask in (("all",i>=0),("play",i%4==2),("reversal",i%4==3),*((str(t),r==t)for t in ROOTS)):
        I=np.flatnonzero(mask)
        for j,k in enumerate(ALL):
            rows.append(dict(group=group,method=k,n=len(I),**{f:int(x[I,j].sum())for f,x in z.items()},
                cells=int(s["joint"][I,:,j].sum()),slide_mN=g[I,:,j].mean(),worst_pct=100*pct[I,:,j].max()))
        for j,k in enumerate(U):
            if k=="tiny":continue
            v=P[I,:,j];act=v[...,6]>1.e-10
            update.append(dict(group=group,method=k,n=len(I),conditions=v[...,0].size,solved=int(v[...,0].sum()),
                 changed=int(act.sum()),active=int(act.any(1).sum()),amplitude_urad=1.e6*v[...,6].mean(),
                 frozen=int(v[...,7].sum()),conflict=int(v[...,8].sum())))
        for left,right in TEST:
            l,h=ALL.index(left),ALL.index(right)
            for field,m in (("joint",z["joint"]),("task",z["task"]),("high",z["high"]),("slide_mN",g.mean(1))):
                d=m[:,l].astype(float)-m[:,h];up=int((d[I]>0).sum());down=int((d[I]<0).sum())
                p=(binomtest(up,up+down).pvalue if up+down else 1.)if field!="slide_mN"else""
                lo,hi=bound(interval,POP=POP)(d,I)if field in ("joint","slide_mN")else ("","")
                q=dict(group=group,left=left,right=right,metric=field,n=len(I),delta=d[I].mean(),higher=up,lower=down,p=p,holm="",low=lo,high=hi)
                if (left,right)in TEST[:2]and group=="all"and field=="joint":checks.append(q)
                pairs.append(q)
    assert len(checks)==2
    x,y=sorted(checks,key=lambda a:a["p"]);x["holm"]=min(1.,x["p"]*2);y["holm"]=max(y["p"],x["holm"])
    for file,data in (("scores",rows),("tests",pairs),("parents",subjects),("updates",update)):export(out/(file+".csv"),data)
    result(dict(n=len(r),methods=len(ALL),logical=len(r)*12*len(ALL),gap=float(max(a["prefix"]))))
if __name__=="__main__":
    x=[get(r,i) for r,i in POP]
    report({k:np.stack([a[k]for a in x])for k in x[0]},Path(os.environ["MX_OUT"]))
