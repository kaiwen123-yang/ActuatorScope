"""Independent dense evaluation of all committed plans. Recover the streams and scores."""
from mx_uaprice import *
from scipy.stats import binomtest
ALL=("static",*LABELS)
PAIRS=(("A5","N5"),("A7","N7"),("N5","D5"),("N7","D7"),("N7","N5"),("N5","N5_fixed"),("A5","A5_fixed"),("A7","A7_fixed"))
TEST=("primary","interior","endpoints","shift","extra")
def evaluate(d,m,r,h,a,checks):
    n=len(m);w,e=noise(r,h,n)
    H,V=grid(d,w,DENSE)
    z=bank(d["params"],PRE[d["old"]][:,None],w,DENSE)[2].cpu().numpy()
    b=z[np.arange(n)[:,None],0,np.arange(32)[None],(d["old"]%7)[:,None],:3]
    cost=V.flatten(2,4).cpu().numpy();rows={}
    for num,s in enumerate(SCALES):
        L=H/s;cmd=a["cmd"][num].astype(int)
        assert m.reshape(n,-1)[np.arange(n)[:,None,None],cmd].all()
        prefix=(L[:,:,0,0,None,:8]+e[...,:8]).flatten(1,2)
        assert checksum(prefix)==checks[num][0]
        for j,t in enumerate((5,7)):
            q=torch.as_tensor(cmd[:,:,3*j:3*j+3]//49,device=H.device)
            obs=torch.stack([future(L,e,v,t)for v in q.unbind(-1)],2)
            assert checksum(obs)==checks[num][j+1]
        raw=cost[np.arange(n)[:,None,None],np.repeat(np.arange(32),8)[None,:,None],cmd,:3]
        y=raw.transpose(0,2,1,3).reshape(n,len(LABELS),32,8,3)
        Y=np.concatenate((np.broadcast_to(b[:,None,:,None],(n,1,32,8,3)),y),1)
        for g in TEST:
            I=GROUP[g];p=parent_metrics(Y,I);tag=str(num)+g
            for f in ("joint","loss_mrad","burden","over5","min_mrad"):rows[tag+f]=p[f]
            head=cmd.reshape(n,32,8,-1)[:,I]//49
            rows[tag+"forecast"]=a["value"][num].reshape(n,32,8,2,3)[:,I].mean((1,2))
            for left,right in PAIRS:
                rows[tag+left+right]=(head[...,LABELS.index(left)]!=head[...,LABELS.index(right)]).sum((1,2))
    return rows
def run(r,j,out):
    setup(72852);p=verify(DIR/"uaprice"/which(r,j));checks=json.loads((p/"result.json").read_text())["checks"]
    v=[]
    for t,h in enumerate(range(j,j+4*STEP,STEP)):
        with np.load(p/(which(r,h)+".npz"))as a:v.append(evaluate(*material(r,j,h),r,h,a,checks[t]))
    np.savez(out/"score.npz",**{k:np.concatenate([x[k]for x in v])for k in v[0]})
    result(dict(r=r,j=j,parents=4*STEP))
def report(out):
    rows=[];pairs=[];rng=np.random.default_rng(72853)
    a=[dict(np.load(dep(which(r,j))/"score.npz"))for r,j in pieces()]
    d={k:np.concatenate([x[k]for x in a])for k in a[0]}
    for num,s in enumerate(SCALES):
        for g in TEST:
            for panel,S in (("all",slice(None)),(str(ROOTS[0]),slice(0,COUNT)),(str(ROOTS[1]),slice(COUNT,None))):
                v=lambda k:d[str(num)+g+k][S]
                for j,k in enumerate(ALL):
                    rows.append(dict(noise=s,group=g,panel=panel,method=k,n=len(v("joint")),loss_mrad=v("loss_mrad")[:,j].mean(),
                       minimum_mrad=v("min_mrad")[:,j].min(),**{f:int(v(f)[:,j].sum())for f in ("joint","burden","over5")}))
                for left,right in PAIRS:
                    i,j=map(ALL.index,(left,right))
                    y=v("loss_mrad")[:,j]-v("loss_mrad")[:,i];t=v(left+right)
                    lo,hi="",""
                    if g=="primary"and panel=="all":
                        q=np.zeros(8000)
                        for l in (0,1):
                            z=y[l*COUNT:(l+1)*COUNT]
                            for p in range(0,len(q),250):q[p:p+250]+=.5*z[rng.integers(0,COUNT,(250,COUNT))].mean(1)
                        lo,hi=np.quantile(q,[.0125,.9875])
                    u=int((y>1.e-10).sum());a1=int((y< -1.e-10).sum())
                    pred=v("forecast")[:,int(left=="A7"),1].mean()if (left,right)in PAIRS[:2]else ""
                    pairs.append(dict(noise=s,group=g,panel=panel,left=left,right=right,n=len(y),changes=t.sum(),affected=int((t>0).sum()),
                       estimate=pred,net_mrad=y.mean(),low=lo,high=hi,better=u,worse=a1,
                       sign_p=binomtest(u,u+a1).pvalue if u+a1 else 1.))
    export(out/"scores.csv",rows);export(out/"effects.csv",pairs)
    result(dict(n=COUNT*len(ROOTS),methods=len(ALL),logical=COUNT*len(ROOTS)*len(ALL)*2*256))
def plan():
    q={which(r,j):Task("mx_uaval.py",(r,j),files=AF+assets(r,j)+("mx_uaval.py",DIR/"uaprice/summary/done.json",
       DIR/"uaprice"/which(r,j)/"done.json"),gpu=12000)for r,j in pieces()}
    q["summary"]=Task("mx_uaval.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:run(*map(int,sys.argv[1:]),out)
