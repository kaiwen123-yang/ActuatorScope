"""Use explicit selection along the apparatus axis; a simultaneous advanced index moves it to the front.
The eight signed scoring nodes are independent of the failed summary. Do not rewrite them."""
from mx_wwgrade import (ROOTS,STEP,COUNT,which,chunks,GRID,METHODS,POLICIES,SLOT,LABELS,PRE,K,
   DIR,verify,dep,os,sys,np,torch,Task,Path,export,json,result,REPEAT,GROUP,parent_metrics)
def signed(n):return verify(DIR/"wwgrade"/n)
def close(out):
    data=[];records=[]
    for r,j in chunks():
        path=signed(which(r,j));data.append(dict(np.load(path/"scored.npz")))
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
                q=np.take(v[:,h,:,:,t],sel,axis=1)
                assert q.shape==(n,len(sel),8,4)
                flag=q[...,0]>0.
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
    pins=tuple(DIR/"wwgrade"/which(r,j)/"done.json"for r,j in chunks())
    return {"summary":Task("mx_wwfinal.py",files=("mx_wwgrade.py","mx_wwissue.py","mx_wfgrade.py","mx_wlgrade.py")+pins)}
if __name__=="__main__":close(Path(os.environ["MX_OUT"]))
