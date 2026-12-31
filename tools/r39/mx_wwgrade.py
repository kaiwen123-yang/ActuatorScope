"""Held outcomes for the delayed information experiment. Read all decisions from signed receipts."""
from mx_wwissue import (ROOTS,STEP,COUNT,which,chunks,GRID,METHODS,POLICIES,SLOT,LABELS,SRC,PRE,K,
   DIR,verify,dep,os,sys,np,torch,setup,Task,Path,export,json,result,continuation,bank,REPEAT,checksum)
from mx_wlgrade import generated,parent_metrics,GROUP,KEYS,DENSE
S=SRC+("mx_wwgrade.py","mx_wfgrade.py","mx_wlgrade.py",DIR/"wwissue/summary/done.json")
def compare(r,j,h,p,record):
    v=which(r,h)
    d=dict(np.load(verify(DIR/"wlprice"/v)/"plans.npz"))
    a=dict(np.load(p/(v+".npz")))
    z=a["choices"].astype(int);N=len(z)
    assert N==STEP and z.shape==(N,len(LABELS),32,REPEAT)
    assert np.array_equal(K[z[:,1::2],0],K[z[:,2::2],0])
    x=d["params"];pre=PRE[d["plans"][:,[0,SLOT]]]
    late=continuation(x,np.repeat(pre[:,1:2],8,1),K[z[:,1::2],0],r,h)
    assert checksum(late)==record["read11"]
    world,e=generated(r,h,N);obs,_,cost=bank(x,pre,world,DENSE)
    signal=obs[:,1,:,None]+torch.as_tensor(e,device="cuda")
    assert checksum(signal)==record["read4"]
    assert torch.equal(late[...,:8],signal[:,None].expand_as(late[...,:8]))
    q=np.r_[0,np.ones(len(LABELS)-1,dtype=int)]
    shift=np.arange(N)[:,None,None,None];slot=q[None,:,None,None]
    assert d["valid"][shift,slot*SLOT,z].all()
    vals=cost.cpu().numpy()[shift,slot,np.arange(32)[None,None,:,None],z,:3]
    truth=np.load(verify(DIR/"wlgrade"/v)/"value.npz")["y"]
    old=np.load(verify(DIR/"wlissue"/v)/"issued.npz")["answer"]
    errors=[]
    for i,k in ((0,"old"),(1,"replan_D"),(2,"update_D"),(9,"replan_Dphys"),(10,"update_Dphys")):
        np.testing.assert_array_equal(z[:,i],old[:,KEYS.index(k)])
        errors.append(float(abs(vals[:,i]-truth[:,KEYS.index(k)]).max()))
    assert max(errors)<1.e-9
    return dict(y=vals,error=np.array([max(errors)]),**a)
def score(r,j,out):
    setup(64785)
    p=verify(DIR/"wwissue"/which(r,j))
    z=json.loads((p/"result.json").read_text())
    items=[compare(r,j,v["first"],p,v)for v in z["items"]]
    data={k:np.concatenate([v[k]for v in items])for k in items[0]}
    np.savez(out/"scored.npz",**data)
    result(dict(root=r,j=j,n=len(data["y"]),gap=data["error"].max(),verified=5*len(data["y"])*32*REPEAT))
def close(out):
    data=[];records=[]
    for r,j in chunks():
        path=dep(which(r,j));data.append(dict(np.load(path/"scored.npz")))
        records.append(json.loads((path/"result.json").read_text()))
    y,z,v,u,x=[np.concatenate([q[k]for q in data])for k in ("y","choices","estimate","possible","disagreement")]
    assert y.shape==(2048,17,32,8,3)and v.shape==(2048,2,256,4,4)
    n=len(y);v=v.reshape(n,2,32,8,4,4);u=u.reshape(n,2,32,8);x=x.reshape(n,2,32,8)
    rows=[];status=[];comps=[];moments=[];closure=0.
    for group,sel in GROUP.items():
        m=parent_metrics(y,sel)
        for label,section in (("all",slice(None)),("r31",slice(0,COUNT)),("r32",slice(COUNT,None))):
            for idx,name in enumerate(LABELS):
                a={k:h[section,idx]for k,h in m.items()}
                status.append(dict(group=group,root=label,method=name,n=len(a["joint"]),settings=len(sel),repeats=REPEAT,
                        **{k:int(h.sum())if h.dtype==bool else float(h.mean())for k,h in a.items()}))
        for h,key in enumerate(METHODS):
            direct=LABELS.index(key+"_direct")
            for t,kind in enumerate(POLICIES[1:],1):
                active=LABELS.index(key+"_"+kind)
                q=v[:,h][:,sel,: ,t];flag=q[...,0]>0.
                assert np.array_equal(flag,K[z[:,direct][:,sel],0]!=K[z[:,active][:,sel],0])
                frozen=(y[:,active-1][:,sel]-y[:,direct-1][:,sel])[...,0]
                benefit=(y[:,direct][:,sel]-y[:,active][:,sel])[...,0]
                read=(y[:,active-1][:,sel]-y[:,active][:,sel]-y[:,direct-1][:,sel]+y[:,direct][:,sel])[...,0]
                e=float(abs(benefit+frozen-read).max());closure=max(closure,e)
                assert abs(benefit[~flag]).max()<1.e-9 and e<1.e-9
                rows.append(dict(group=group,model=key,method=kind,n=n,conditions=flag.size,
                    possible=int(u[:,h][:,sel].sum()),changed=int(flag.sum()),parents=flag.any((1,2)).sum(),
                    agree_error=int(x[:,h][:,sel].sum()),predicted=q[...,1].mean(),predicted_price=q[...,2].mean(),
                    price_mrad=frozen.mean(),information_mrad=read.mean(),net_mrad=benefit.mean(),
                    positive=int((benefit>1.e-7).sum()),negative=int((benefit< -1.e-7).sum()),
                    target_changed_mrad=benefit.sum()/max(1,flag.sum())))
                get=lambda a:a.mean((1,2))
                for k,diff in (("net_mrad",get(benefit)),("price_mrad",get(frozen)),("information_mrad",get(read)),
                     ("joint",m["joint"][:,active].astype(float)-m["joint"][:,direct]),
                     ("burden",m["burden"][:,active].astype(float)-m["burden"][:,direct])):
                    moments.append(diff)
                    comps.append(dict(group=group,model=key,method=kind,metric=k,n=n,delta=diff.mean(),
                        higher=int((diff>1.e-7).sum()),lower=int((diff< -1.e-7).sum())))
    rng=np.random.default_rng(64786);A=np.stack(moments,1)/n
    ys=[]
    for _ in range(32):
        W=np.hstack([rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=500)for r in ROOTS])
        ys.append(W@A)
    for q,(lo,hi)in zip(comps,np.quantile(np.vstack(ys),[.025,.975],axis=0).T):
        q.update(low=lo,high=hi)
    for name,bank0 in (("control",status),("effects",rows),("contrast",comps)):export(out/(name+".csv"),bank0)
    result(dict(n=n,roots=ROOTS,methods=len(LABELS),actions=int(np.prod(y.shape[:-1])),basechecks=sum(v["verified"]for v in records),
          closure=closure,gap=max(v["gap"]for v in records),signals=n*32*8*8))
def plan():
    a={}
    for r,j in chunks():
        f=tuple(DIR/g/which(r,b)/"done.json"for b in range(j,j+4*STEP,STEP)for g in ("wlprice","wlissue","wlgrade"))
        a[which(r,j)]=Task("mx_wwgrade.py",(r,j),files=S+f+(DIR/"wwissue"/which(r,j)/"done.json",),gpu=4000)
    a["summary"]=Task("mx_wwgrade.py",("summary",),tuple(a))
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:score(int(sys.argv[1]),int(sys.argv[2]),out)
