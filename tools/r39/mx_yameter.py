"""Sign a control-side local model. No terminal response or hidden parameters are read in this graph."""
from mx_yaports import F,GROUP,person,keys,sw_sample,plant,source,DIR,Task,verify,dep,result,export,np,os,json,sys,Path
from mx_wtbasis import SOURCES
from zs_basis import collect,record,load_control,weigh,ensemble,models,prep_code,packseq,matrix
from zv_fast import compute,packet
from ya_kin import info,meter_check,sensing
N=12
FILES=tuple(dict.fromkeys(F+SOURCES+("ya_kin.py","mx_yameter.py","mx_wtroutes.py","mx_wykernel.py",
    "wt_limit.py","mx_wtbasis.py","dx_horizon.py","dx_surrogate.py","zk_forecast.py")))
def blocks():return [(k,j)for k,(_,n)in GROUP.items()for j in range(0,n,N)]
def key(k,j):return k+str(j)
def panel(k,j,m,w,n,reader,validate):
    r=GROUP[k][0];i=person(k,j);s=sw_sample(r,i)
    p=verify(DIR/"zsdata"/("p"+source(k,j)))
    with np.load(p/"legal.npz")as f:
        reference=f["cmd"][j%2];history=f["h"][j%2]
    records=[];tests=[];miss=0
    for h,u in enumerate(keys(i)):
        a,d=collect(s,m,w,r,u,prep_code(k,j))
        np.testing.assert_array_equal(reference[h],d["cmd"])
        ctx=compute(packet(a,d,n),reader)
        x=ctx[-1];W=ctx[0][0]
        np.testing.assert_array_equal(x["h"],history[h])
        X,K,G,Y=info(W,x)
        assert abs(X[:,:49]-x["integrated"]).max()<1.e-8
        assert abs(Y-x["base"][0]).max()<1.e-8
        alt=[info(b["v"],x,False)for b in ctx[1][1:]]
        derivative=sensing(W)
        assert abs(derivative@matrix()[:,12:]-K[:,49:]).max()<1.e-7
        if validate:
            err,t=meter_check(W,K[:,49:]);miss+=t;tests.extend(err)
        records.append(dict(X=X,K=K,derivative=derivative,gradients=np.stack((G,*alt)),rms=Y))
    plant.robot.cache_clear()
    return packseq(records),tests,miss
def work(k,j,out):
    m=load_control(["fuse"]);w=weigh()[0][0];n=ensemble("joint");read=models("tangent")
    vals=[];checks=[];invalid=0;direct=[]
    for i in range(j,j+N):
        d,c,v=panel(k,i,m,w,n,read,i==j)
        vals.append(d);checks.extend(c);invalid+=v
        t=i//4*4
        with np.load(verify(DIR/"wtbasis"/key(k,t))/"anchors.npz")as f:
            direct.append(f["D"][i%4,:,0]@matrix()[:,12:])
    z=packseq(vals)
    truth=np.stack(direct)
    g=float((abs(z["gradients"][:,:,0]-truth)/(1.+abs(truth))).max())
    p=verify(DIR/"wykernel"/key(k,j))
    with np.load(p/"transport.npz")as f:T=f["K"]@matrix()[:,12:]
    err=float((abs(T-z["K"][:,:,:,:43])/(1.+abs(T))).max())
    assert g<1.e-7 and err<1.e-4,(g,err)
    assert all(np.isfinite(v).all()for v in z.values())and len(checks)+invalid==12
    np.savez(out/"observed.npz",X=z["X"],meter=z["derivative"].astype("f"),K=z["K"].astype("f"),gradients=z["gradients"],rms=z["rms"])
    l=np.asarray(checks).reshape(-1,3)
    result(dict(split=k,start=j,n=N,grad=g,kernel=err,fd=len(l),saturated=invalid,
        median=float(l[:,0].max(initial=0.)),q95=float(l[:,1].max(initial=0.)),worst=float(l[:,2].max(initial=0.))))
def plan():
    q={}
    for k,j in blocks():
        src=tuple(DIR/"zsdata"/("p"+source(k,i))/"done.json"for i in range(j,j+N,2))
        prev=tuple(DIR/"wtbasis"/key(k,i)/"done.json"for i in range(j,j+N,4))
        q[key(k,j)]=Task("mx_yameter.py",(k,j),files=FILES+src+prev+(DIR/"wykernel"/key(k,j)/"done.json",))
    q["summary"]=Task("mx_yameter.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(key(k,j))/"result.json").read_text())for k,j in blocks()]
        export(out/"checks.csv",rows)
        result(dict(n=sum(z["n"]for z in rows),checks=sum(z["fd"]for z in rows),
           clipped=sum(z["saturated"]for z in rows),**{f:max(z[f]for z in rows)for f in ("grad","kernel","q95","worst")}))
    else:work(sys.argv[1],int(sys.argv[2]),out)
