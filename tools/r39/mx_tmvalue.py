"""Exact discrete information-tree calculation for the two-stage 486 development controller."""
from mx_tmfit import (KIND,BASE,role,paths,models,load,prefix,papers,tensors,seed,torch,np,
                     GROUPS,DIR,TOP,TASKS,verify,dep,result,export,Task,Path,os,sys,json)
from tm_program import ACT,PREP
from mx_flow import digest
CUT=np.array([.2,.4,.6,.8])
# A=0 common expected channel, A=1 own channel. B=0 direct observation model, B=1 structured.
# C=0 same mean response in each mechanism, C=1 responds to interaction.
FACT=tuple("s"+str(a)+str(b)+str(c)for a in (0,1)for b in (0,1)for c in (0,1))
EXTRA=("natural","direct_price","no_read","common_mask","strict","undirected","uncross","plain_cost")
POL=(*FACT,*EXTRA)
SOURCE=BASE+("mx_tmfit.py","mx_tmvalue.py","mx_tmobs.py","mx_tlfit.py","tl_observer.py",
             DIR/"tmfit/summary/done.json",*papers("cal"),*papers("dev"),*(p/"done.json"for k in KIND for p in paths(k)))
def channel(scores):
    # [parents,task,gain,pulse], add half-count to every observation bin.
    bins=np.searchsorted(CUT,scores)
    y=np.eye(5)[bins].sum(0).transpose(0,2,1,3)
    return (y+.5)/(y.sum(-1,keepdims=True)+2.5)
def value(data,k):
    x=prefix(data,k);models0=models(k)
    n,t,c=x.shape;q=[];est=[]
    for m,s in models0:
        z=torch.as_tensor(((x-s["center"])/s["spread"]).clip(-9.,9.).reshape(-1,c),dtype=torch.float32)
        labels=torch.arange(t).repeat(n)
        with torch.no_grad():
            a,b,_=m(z,labels)
        q.append(b.numpy().reshape(n,t,2,3,9))
        est.append(np.sinh(a.numpy().reshape(n,t,2,3,9,30).clip(-12.,12.))*s["scale"][None,:,None,None,None])
    return np.stack(q).mean(0).astype(float),np.stack(est).mean(0)
def table(q,T,rule="active",interact=True,delta=None):
    assert q.shape[-3:]==(2,3,9)and T.shape==(4,3,2,5)
    assert abs(q[...,0,0]).max()<1.e-7
    if not interact:
        effect=q-q[...,:1]
        q=q[...,:1]+effect.mean(2,keepdims=True)
    if delta is not None:
        good=(delta[...,:2]<-1.e-7).all(-1)&(delta[...,2:]<=1.e-7).all(-1)
        good=good.all(2);good[...,0,0]=True
        q=np.where(good[:,:,None],q,1.e5)
    expected=.5*np.einsum("jpmo,njmpa->njpoa",T,q)
    natural=.5*np.einsum("jmo,njmpa->njpoa",T[:,0],q)
    decision=expected.argmin(-1)
    fixed=q.mean(2).argmin(-1)
    A=expected.min(-1).sum(-1);N=natural.min(-1).sum(-1)
    D=q.mean(2).min(-1)
    assert (A<=D+1.e-6).all()and (N<=D+1.e-6).all()
    if not interact:
        assert np.max(abs(A-N))<1.e-8
        # With identical effects all posterior actions must have the same ordering.
        decision=np.broadcast_to(fixed[...,None],decision.shape)
        A=N=D
    score=dict(active=A,neutral=N,direct=D,natural=A)[rule]
    mode=score.argmin(-1)if rule!="natural"else np.zeros(score.shape[:2],int)
    take=lambda z:z[np.arange(len(z))[:,None],np.arange(4)[None],mode]
    return dict(first=mode,policy=take(decision),blind=take(fixed),info=D-A,current=take(A),
         choice=take(D),cost=take(score),active=A,neutral=N)
def build(first,cal):
    q={};effects={};T={}
    for k in KIND:
        q[k],effects[k]=value(first,k)
        T[k]=channel(cal[role(k)+"_belief"])
    def new(key="coupled",rule="active",cross=True,strict=False):
        return table(q[key],T[key],rule,cross,effects[key]if strict else None)
    decision={}
    for name in FACT:
        a,b,c=map(int,name[1:])
        decision[name]=new("coupled"if b else "direct","active"if a else "neutral",bool(c))
    decision["natural"]=new(rule="natural");decision["direct_price"]=new(rule="direct")
    for k,base in (("no_read","s111"),("common_mask","s011")):
        v=decision[base];decision[k]=dict(v,policy=np.broadcast_to(v["blind"][...,None],v["policy"].shape))
    decision["strict"]=new(strict=True)
    decision["undirected"]=new("undirected")
    decision["uncross"]=new("uncross")
    decision["plain_cost"]=table(.5*effects["coupled"][...,0]+.5*effects["coupled"][...,1],T["coupled"])
    assert tuple(decision)==POL
    b={k:np.stack([v[k]for v in decision.values()],2)for k in ("first","policy","blind","current","choice","cost")}
    b["sources"]=np.array([int(name in ("s000","s001","s100","s101"))+2*int(name=="undirected") for name in POL])
    b["gain"]=decision["s011"]["current"]-decision["s111"]["current"]
    assert b["gain"].min()>-1.e-7
    b["channel"]=np.stack([T[k]for k in KIND])
    b["estimate"]=np.stack([q[k]for k in KIND])
    b["predicted"]=np.stack([effects[k]for k in KIND])
    return b
def decide_step(table,j,parent,pread):
    # Each observation category is obtained solely from the elected preparation.
    acts=[];paths=[]
    for col,k in enumerate(POL):
        name=("coupled","direct","undirected")[table["sources"][col]]
        b=table["first"][parent,j,col]
        obs=pread(name,int(b))
        ix=np.searchsorted(CUT,obs)
        u=table["policy"][parent,j,col,ix]
        acts.append(9*b+u);paths.append(ix)
    return np.stack(acts,-1),np.stack(paths,-1)
def lock(out):
    raw=load("dev")
    # Remove every feedback number observed after time 2 from the first-stage interface.
    first={k:v for k,v in raw.items()if k=="pre"or k.endswith("_first")}
    a=build(first,load("cal"))
    counts=[]
    for j,k in enumerate(TASKS):
        for col,p in enumerate(POL):
            v=a["first"][:,j,col]
            c=np.bincount(v,minlength=3)
            counts.append(dict(task=k,method=p,hold=c[0],positive=c[1],negative=c[2],
               value=a["current"][:,j,col].mean(),blind=a["choice"][:,j,col].mean()))
    export(out/"preparations.csv",counts)
    np.savez(out/"policy.npz",**a)
    result(dict(n=len(raw["pre"]),tasks=TASKS,methods=POL,min=float(a["gain"].min())))
def choose(out):
    path=dep("early")/"policy.npz"
    with np.load(path)as f:t={k:f[k] for k in ("policy","first","sources")}
    data=load("dev");res=[];audit=[]
    for i in range(len(data["pre"])):
        tasks=[];acts=[]
        for j in range(4):
            def reader(k,b):return data[k+"_belief"][i,j,:,b]
            q,h=decide_step(t,j,i,reader)
            assert (q//9==t["first"][i,j]).all()
            assert np.all(q[:,POL.index("s111")]//9==q[:,POL.index("no_read")]//9)
            assert np.all(q[:,POL.index("s011")]//9==q[:,POL.index("common_mask")]//9)
            tasks.append(q);acts.append(h)
        res.append(tasks);audit.append(acts)
    v=np.asarray(res);assert v.shape==(384,4,2,len(POL))
    np.savez(out/"picked.npz",decision=v.astype("i2"),observation=np.asarray(audit).astype("i2"))
    result(dict(n=len(v),choices=v.size,first=digest(path)))
def plan():
    return {"early":Task("mx_tmvalue.py",("early",),files=SOURCE),
            "summary":Task("mx_tmvalue.py",("summary",),("early",),files=SOURCE)}
if __name__=="__main__":
    seed(88788);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="early":lock(out)
    else:choose(out)
