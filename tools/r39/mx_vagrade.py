"""Rebuild all trajectories independently of the locked decision stage."""
from mx_vaissue import *
from ye_price import future
from scipy.stats import binomtest
TYPES=("static",*LABELS)
GROUPS=("primary","extra","interior","endpoints","shift")
PAIRS=(("A7","N7"),("agree","N7"),("N7","D7"),("A5","N5"),("N5","D5"),("A128","N128"),
       ("N7","N5"),("A7","D_fixed"),("A7_fixed","N7_fixed"))
GF=AF+("mx_vagrade.py",DIR/"vaissue/summary/done.json")
def check(d,mask,r,h,ids,proof):
    n=len(mask);w,e=noise(r,h,n)
    H,C=grid(d,w,DENSE)
    bits=(H[:,:,0,0,None,:8]+e[...,:8]).flatten(1,2)
    assert proof[:2]==[checksum(bits[:,:,:6]),checksum(bits)]
    for t,cols,k in [(5,[1,2,3],2),(7,[4,5,6],3),(7,[4,7,8],4)]:
        u=torch.as_tensor(ids[:,:,cols]//49,device=H.device)
        got=torch.stack([future(H,e,j,t)for j in u.unbind(-1)],2)
        assert proof[k]==checksum(got)
    assert mask.reshape(n,-1)[np.arange(n)[:,None,None],ids].all()
    z=C.flatten(2,4).cpu().numpy()[np.arange(n)[:,None,None],np.repeat(np.arange(32),8)[None,:,None],ids,:3]
    v=z.transpose(0,2,1,3).reshape(n,len(LABELS),32,8,3)
    a=bank(d["params"],PRE[d["old"]][:,None],w,DENSE)[2].cpu().numpy()
    b=a[np.arange(n)[:,None],0,np.arange(32)[None],(d["old"]%7)[:,None],:3]
    return np.concatenate((np.broadcast_to(b[:,None,:,None],(n,1,32,8,3)),v),1)
def piece(r,j,out):
    setup(70353)
    p=verify(DIR/"vaissue"/which(r,j));meta=json.loads((p/"result.json").read_text())
    rows=[]
    for l,h in enumerate(range(j,j+4*STEP,STEP)):
        a=dict(np.load(p/(which(r,h)+".npz")));ids=a["ids"].astype(int)
        value=check(*material(r,j,h),r,h,ids,meta["proof"][l]["checks"])
        data={}
        for g in GROUPS:
            ix=GROUP[g];m=parent_metrics(value,ix);pre=(ids//49).reshape(len(ids),32,8,-1)[:,ix]
            for f in ("joint","within","over5","burden","loss_mrad","gain_mrad","min_mrad"):data[g+f]=m[f]
            for u,v in PAIRS:
                data[g+u+v]=(pre[...,LABELS.index(u)]!=pre[...,LABELS.index(v)]).sum((1,2))
            data[g+"forecast"]=a["expected"].reshape(len(ids),32,8,3,3)[:,ix].mean((1,2))
        rows.append(data)
    np.savez(out/"values.npz",**{k:np.concatenate([x[k]for x in rows])for k in rows[0]})
    result(dict(r=r,j=j,n=4*STEP,logic=4*STEP*256*len(TYPES)))
def grade(out):
    allx=[dict(np.load(dep(which(r,j))/"values.npz"))for r,j in pieces()]
    X={k:np.concatenate([p[k]for p in allx])for k in allx[0]};assert X["primaryjoint"].shape==(2048,len(TYPES))
    scores=[];tests=[];rng=np.random.default_rng(70355)
    for g in GROUPS:
        for tag,s in (("all",slice(None)),(str(ROOTS[0]),slice(0,COUNT)),(str(ROOTS[1]),slice(COUNT,None))):
            col=lambda k:X[g+k][s];n=len(col("joint"))
            for j,k in enumerate(TYPES):
                z={f:int(col(f)[:,j].sum())for f in ("joint","within","burden","over5")}
                scores.append(dict(group=g,panel=tag,method=k,n=n,**z,loss_mrad=col("loss_mrad")[:,j].mean(),
                     gain_mrad=col("gain_mrad")[:,j].mean(),worst_mrad=col("min_mrad")[:,j].min()))
            for a,b in PAIRS:
                j=TYPES.index(a);k=TYPES.index(b)
                v=col("loss_mrad")[:,k]-col("loss_mrad")[:,j]
                m=col(a+b);interval=["",""]
                if g=="primary"and tag=="all":
                    q=np.zeros(12000)
                    for t in range(2):
                        w=v[t*COUNT:(t+1)*COUNT]
                        for h in range(0,len(q),300):q[h:h+300]+=.5*w[rng.integers(0,COUNT,(300,COUNT))].mean(1)
                    interval=np.quantile(q,[.0125,.9875])
                gain=(v>1.e-10).sum();harm=(v< -1.e-10).sum()
                pred={"A7":1,"A5":0,"A128":2}.get(a)
                expected=col("forecast")[:,pred,1].mean()if pred is not None and b in ("N7","N5","N128")else ""
                tests.append(dict(group=g,panel=tag,method=a,reference=b,n=n,changes=int(m.sum()),parents=int((m>0).sum()),
                  assumed_mrad=expected,net_mrad=float(v.mean()),low=interval[0],high=interval[1],best=v.max(),worst=v.min(),better=gain,worse=harm,
                  p_sign=binomtest(int(gain),int(gain+harm)).pvalue if gain+harm else 1.))
    export(out/"effects.csv",tests);export(out/"scores.csv",scores)
    result(dict(n=len(ROOTS)*COUNT,logical=COUNT*len(ROOTS)*256*len(TYPES),methods=len(TYPES),roots=ROOTS))
def plan():
    q={which(r,j):Task("mx_vagrade.py",(r,j),files=GF+refs(r,j)+(DIR/"vaissue"/which(r,j)/"done.json",),gpu=11000)for r,j in pieces()}
    q["summary"]=Task("mx_vagrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:piece(*map(int,sys.argv[1:]),out)
