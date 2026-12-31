"""Check which modeled improvements survive actual perturbations that were not used in learning."""
from mx_wjlock import S,KINDS,SPLITS,name,N,GROUP,DIR,verify,Task,result,dep,Path,os,sys,np,json,export
from mx_wygrade import measure,evaluate,token
from wa_metrics import splits,comparison
from zs_basis import matrix
from wa_fields import unit,length
F=S+("mx_wjmeasure.py","mx_wygrade.py","mx_wjlock.py",DIR/"wjlock/summary/done.json",
    *tuple(DIR/"wjlock"/name(k,z)/"done.json"for k in KINDS for z in SPLITS))
def metrics(g,x):
    n=len(g)
    assert x.shape==(n*2,60)
    s=x.reshape(n,2,60)
    radius=abs(s@matrix().T).max(-1)
    v=s*.00003/np.maximum(radius[...,None],1.e-12)
    a=(g@v[:,:,None,:,None])[...,0]
    nonzero=radius>1.e-10
    ok=(a[...,:2].max(-1)<-1.e-7)&(a[...,2:].max(-1)<=1.e-7)&nonzero[:,:,None]
    violations=(a[...,6:]>1.e-7).sum(-1)
    scale=(unit(g[...,12:])@unit(v[...,12:])[:,:,None,:,None])[...,0]
    av=lambda z:z.reshape(n,-1).mean(1)
    return dict(linear_rate=av(ok),linear_robust=ok.all((1,2)).astype(float),effort_issues=av(violations),
        worst_direction=av(scale[...,6:].max(-1)),full_mN=-av(a[...,0])*1000.,slide_mN=-av(a[...,1])*1000.,
        pressure=(a[...,:2].max((1,2,3))<-1.e-7).astype(float),inactive=1.-av(nonzero))
def block(k,j,out):
    obs=measure(k,j);results={};errors=[]
    for m in KINDS:
        with np.load(verify(DIR/"wjlock"/name(m,k))/("v"+str(j)+".npz"))as f:
            q,e=evaluate(f["z"],f["W"],f["G"],obs);errors.append(e)
            v=metrics(obs[0],f["joint"])
            for u in ("base_force","base_current","base_shaft","base_command","action_force","action_current",
                 "action_shaft","action_command","force_direction","motor_direction","joint_sign","projection"):
                v[u]=q[u]
            v.update({"average_"+t:h for t,h in metrics(obs[0],f["mean"]).items()})
            for u,t in v.items():results[m+"."+u]=t
        assert all(np.isfinite(x).all()for x in results.values())
    np.savez(out/"measured.npz",**results)
    result(dict(split=k,start=j,n=N,error=max(errors)))
def close(out):
    a=[];b=[];err=[]
    for t in SPLITS:
        v=[]
        for j in range(0,GROUP[t][1],N):
            d=dep(t+str(j))
            v.append(dict(np.load(d/"measured.npz")));err.append(json.loads((d/"result.json").read_text())["error"])
        data={k:{}for k in KINDS}
        for q in v[0]:
            m,h=q.split(".",1);data[m][h]=np.concatenate([x[q]for x in v])
        rows,pairs=comparison(data,splits(t,GROUP[t][1]),"joint",64984)
        a.extend(dict(split=t,**q)for q in rows)
        b.extend(dict(split=t,**q)for q in pairs)
    export(out/"outcomes.csv",a);export(out/"contrast.csv",b)
    result(dict(n=168,methods=len(KINDS),labels=168*12,error=max(err)))
def plan():
    q={}
    for t in SPLITS:
        for j in range(0,GROUP[t][1],N):
            c=t+str(j)
            pins=tuple(DIR/"wameasure"/token(t,i,u)/"done.json"for i in range(j,j+N)for u in range(3))
            q[c]=Task("mx_wjmeasure.py",(t,j),files=F+pins+(DIR/"wykernel"/c/"done.json",DIR/"wabase"/t/"done.json"))
    q["summary"]=Task("mx_wjmeasure.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:block(sys.argv[1],int(sys.argv[2]),out)
