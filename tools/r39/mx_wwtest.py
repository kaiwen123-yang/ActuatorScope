"""Paired all-condition test of value of the anticipated readout on independent apparatuses."""
from mx_wwlook import (F,LABELS,METHODS,TEST,PRE,ROOTS,COUNT,STEP,which,pieces,DIR,verify,result,dep,Task,export,os,
  sys,np,torch,setup,json,bank,checksum,K,continuation,REPEAT,Path)
from mx_wlgrade import generated,parent_metrics,GROUP,DENSE
S=F+("mx_wwlook.py","mx_wwtest.py","mx_wfgrade.py","mx_wlgrade.py",DIR/"wwlook/summary/done.json")
def evaluate(r,h,d,m,meta):
    z=m["selected"].astype(int);n=len(z)
    assert z.shape==(n,len(LABELS),32,REPEAT)
    assert np.array_equal(z[:,0,0,0],d["old"]%7)
    assert np.all(z[:,0]==z[:,0,:1,:1])
    assert d["valid"][np.arange(n)[:,None,None,None],z[:,1:]].all()
    np.testing.assert_array_equal(K[z[:,1::2],0],K[z[:,2::2],0])
    x=d["params"];pre=PRE[np.stack([d["old"],d["pre"]],1)]
    signals=continuation(x,np.repeat(pre[:,1:2],10,1),K[z[:,1::2],0],r,h)
    assert checksum(signals)==meta["read11"]
    world,e=generated(r,h,n)
    obs,_,cost=bank(x,pre,world,DENSE)
    a=obs[:,1,:,None]+torch.as_tensor(e,device="cuda")
    assert checksum(a)==meta["read4"]
    np.testing.assert_array_equal(signals[...,:8].cpu().numpy(),np.broadcast_to(a[:,None].cpu().numpy(),signals[...,:8].shape))
    b=np.r_[0,np.ones(len(LABELS)-1,int)]
    y=cost.cpu().numpy()[np.arange(n)[:,None,None,None],b[None,:,None,None],np.arange(32)[None,None,:,None],z,:3]
    assert y.shape==(n,len(LABELS),32,8,3)and np.isfinite(y).all()
    return y
def work(r,j,out):
    setup(64794);v=which(r,j)
    p=verify(DIR/"wwlook"/v);base=verify(DIR/"wwbase"/v)
    rows=[];changed=[];vals=[]
    for rec in json.loads((p/"result.json").read_text())["items"]:
        h=rec["start"];src=which(r,h)+".npz"
        a=dict(np.load(base/src));m=dict(np.load(p/src));q=evaluate(r,h,a,m,rec)
        z=m["selected"]
        rows.append(q);changed.append(K[z,0]);vals.append(m["checks"])
    y=np.concatenate(rows);decisions=np.concatenate(changed)
    np.savez(out/"cost.npz",score=y,brake=decisions.astype("f"),summaries=np.concatenate(vals))
    result(dict(root=r,first=j,n=len(y),checks=8,actions=int(np.prod(y.shape[:-1])),branches=len(y)*32*2*49))
def statistics(y,d,q):
    I=LABELS.index;n=len(y)
    assert y.shape==(n,21,32,8,3)and n==2*COUNT
    q=q.reshape(n,2,32,8,9)
    assert np.isfinite(q).all()and np.isfinite(y).all()
    moments=[];effects=[];pairs=[];controls=[];gap=0.
    for group,ix in GROUP.items():
        s=parent_metrics(y,ix)
        for scope,subset in (("all",slice(None)),("r31",slice(0,COUNT)),("r32",slice(COUNT,None))):
            for m,k in enumerate(LABELS):
                x={a:v[subset,m]for a,v in s.items()}
                controls.append(dict(group=group,root=scope,method=k,n=len(x["joint"]),settings=len(ix),repeats=8,
                    **{a:int(v.sum())if v.dtype==bool else float(v.mean())for a,v in x.items()}))
        for h,k in enumerate(METHODS):
            origin=I(k+"_direct")
            values=q[:,h][:,ix]
            nominal=values[...,4]>0
            lower=values[...,0]>1.e-6
            strict=(values[...,1:4]>1.e-6).all(-1)
            for z in TEST[1:]:
                b=I(k+"_"+z)
                changed=d[:,origin][:,ix]!=d[:,b][:,ix]
                if z!="bound":
                    assert np.array_equal(changed,dict(look=nominal,pooled=lower,strict=strict)[z])
                gain=lambda c:np.take(y[:,c,:,:,0],ix,axis=1)
                cost=gain(b-1)-gain(origin-1)
                assert cost.shape==(n,len(ix),8)
                net=gain(origin)-gain(b)
                read=gain(b-1)-gain(b)-gain(origin-1)+gain(origin)
                assert abs(net[~changed]).max()<1.e-10 and abs(cost[~changed]).max()<1.e-10
                gap=max(gap,float(abs(net+cost-read).max()))
                effects.append(dict(group=group,model=k,method=z,n=n,conditions=changed.size,
                       changed=changed.sum(),parents=changed.any((1,2)).sum(),positive=(net>1.e-7).sum(),negative=(net< -1.e-7).sum(),
                       by32=(values[...,8]>.5).sum(),price_mrad=cost.mean(),information_mrad=read.mean(),net_mrad=net.mean(),
                       conditional_mrad=net.sum()/max(changed.sum(),1)))
                for a,measure in (("price_mrad",cost),("information_mrad",read),("net_mrad",net),
                    ("joint",s["joint"][:,b].astype(float)-s["joint"][:,origin]),
                    ("burden",s["burden"][:,b].astype(float)-s["burden"][:,origin]),
                    ("overlook",gain(I(k+"_look"))-gain(b))):
                    v=measure.reshape(n,-1).mean(-1)
                    moments.append(v)
                    pairs.append(dict(group=group,model=k,method=z,metric=a,n=n,delta=v.mean(),
                        positive=(v>1.e-7).sum(),negative=(v< -1.e-7).sum()))
    rng=np.random.default_rng(64795);A=np.stack(moments,1)/n
    ys=[]
    for _ in range(32):
        W=np.hstack([rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=500)for r in ROOTS])
        ys.append(W@A)
    for z,(a,b)in zip(pairs,np.quantile(np.vstack(ys),[.025,.975],axis=0).T):z.update(low=a,high=b)
    assert gap<1.e-8
    return controls,effects,pairs,gap
def close(out):
    data=[];logs=[]
    for r,j in pieces():
        p=dep(which(r,j));data.append(dict(np.load(p/"cost.npz")));logs.append(json.loads((p/"result.json").read_text()))
    v,w,u,e=statistics(*(np.concatenate([a[k]for a in data])for k in ("score","brake","summaries")))
    for name,rows in (("control",v),("effects",w),("contrast",u)):export(out/(name+".csv"),rows)
    result(dict(n=sum(z["n"]for z in logs),methods=len(LABELS),actions=sum(z["actions"]for z in logs),
                branches=sum(z["branches"]for z in logs),checks=sum(z["checks"]for z in logs),closure=e,roots=ROOTS))
def plan():
    q={which(r,j):Task("mx_wwtest.py",(r,j),files=S+tuple(DIR/g/which(r,j)/"done.json"for g in ("wwlook","wwbase")),gpu=3500)
          for r,j in pieces()}
    q["summary"]=Task("mx_wwtest.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
