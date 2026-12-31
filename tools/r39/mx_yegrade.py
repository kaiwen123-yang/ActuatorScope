"""Rebuild all sensor tapes and score the actual reversal and later choices without re-optimizing."""
from ye_price import *
from mx_wlgrade import GROUP,parent_metrics
from mx_yemask import F
from math import sqrt
GF=PF+("mx_yeact.py","mx_yegrade.py","mx_wfgrade.py","mx_wlgrade.py",DIR/"yeact/summary/done.json")
def sequence(t):
    return [f"t{t}_fixed_{u}"for u in CONTROL]+[f"t{t}_{backend}_{name}"for backend in BACKENDS for name in NAMES]
NAMES_ALL=["static",*BMARK,*sum([sequence(t)for t in AT],[])]
def verify_one(d,m,x,r,h,stamps):
    n=len(m);w,e=noise(r,h,n)
    H,V=grid(d,w,DENSE)
    obs=(H[:,:,0,0,None,:8]+e[...,:8]).flatten(1,2)
    assert checksum(obs[...,:6])==stamps["h3"]and checksum(obs)==stamps["h4"]
    q=x["issued"].astype(int);blind=x["committed"].astype(int);z=x["locked"].astype(int)
    assert q.shape==(n,256,len(AT),2,5)and blind.shape==(n,256,len(AT),3)
    items=[z]
    for j,t in enumerate(AT):
        first=blind[:,:,j]//49
        live=torch.as_tensor(first,device="cuda")
        s=torch.stack([future(H,e,b,t)for b in live.unbind(-1)],2)
        assert checksum(s)==stamps["suffix"][j]
        np.testing.assert_array_equal(q[:,:,j]//49,np.broadcast_to(first[:,:,None,[0,1,2,1,2]],q[:,:,j].shape))
        items.extend([blind[:,:,j],q[:,:,j].reshape(n,256,10)])
    entire=np.concatenate(items,2)
    assert entire.shape==(n,256,len(NAMES_ALL)-1)
    idx=np.arange(n)[:,None,None]
    assert m.reshape(n,2401)[idx,entire].all()
    O=bank(d["params"],PRE[d["old"]][:,None],w,DENSE)[2]
    base=O.cpu().numpy()[np.arange(n)[:,None],0,np.arange(32)[None],(d["old"]%7)[:,None],:3]
    V=V.flatten(2,4).cpu().numpy()
    y=V[idx,np.repeat(np.arange(32),8)[None,:,None],entire,:3]
    y=y.transpose(0,2,1,3).reshape(n,-1,32,8,3)
    full=np.concatenate((np.broadcast_to(base[:,None,:,None],(n,1,32,8,3)),y),1)
    assert np.isfinite(full).all()
    for b in BACKENDS:
        for pair in (("AA","NN"),("NA","NN"),("AN","AA")):
            a,c=[NAMES_ALL.index("t4_"+b+"_"+x)for x in pair]
            assert np.array_equal(full[:,a],full[:,c])
    return full
def test(r,j,out):
    setup(66123);now=time.perf_counter();p=verify(DIR/"yeact"/which(r,j))
    notes=json.loads((p/"result.json").read_text());values=[];commands=[];belief=[];choices=[]
    for l,h in enumerate(range(j,j+4*STEP,STEP)):
        x=dict(np.load(p/(which(r,h)+".npz")))
        y=verify_one(source(r,j,h),mask(r,j,h),x,r,h,notes["stamps"][l])
        values.append(y);commands.append(x["committed"]);belief.append(x["gain"]);choices.append(x["issued"])
    y=np.concatenate(values)
    np.savez(out/"costs.npz",y=y,first=np.concatenate(commands),gain=np.concatenate(belief),final=np.concatenate(choices))
    result(dict(root=r,j=j,n=len(y),measured=int(np.prod(y.shape[:-1])),checks=len(values)*(2+len(AT)),
        peak_mb=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-now))
def contrast(y,first,gain,final,ids):
    n=len(first);t=first.reshape(n,32,8,4,3)[:,ids]//49
    score=gain.reshape(n,32,8,4,3)[:,ids]
    end=final.reshape(n,32,8,4,2,5)[:,ids]
    out=[]
    for j,u in enumerate(AT):
        for k,b in enumerate(BACKENDS):
            d=t[:,:,:,j,0];r=t[:,:,:,j,1];a=t[:,:,:,j,2]
            z=end[:,:,:,j,k];different=a!=r
            out.append(dict(packet=u,model=b,total=int(r.size),moved=int(different.sum()),
                reversal=int((a//7!=r//7).sum()),brake=int((a%7!=r%7).sum()),
                timing=int((r!=d).sum()),both=int((a!=d).sum()),
                changed_by_info_N=int((z[...,3]!=z[...,1]).sum()),changed_by_info_A=int((z[...,4]!=z[...,2]).sum()),
                different_parent=int(different.any((1,2)).sum()),expected=float(score[...,j,1].mean()),
                cost=float(score[...,j,2].mean())))
    return out
def contrast_names():
    rows=[]
    for j,t in enumerate(AT):
        for b in BACKENDS:
            stem=f"t{t}_{b}_"
            for label,a,c in (("total","AA","DD"),("timing","NN","DD"),("channel","AA","NN"),
                       ("read_A","AA","AN"),("read_N","NA","NN"),("change_first","AN","NN")):
                rows.append((t,b,label,stem+a,stem+c))
            rows.extend([(t,b,"read",stem+"AA",f"t{t}_fixed_A"),(t,b,"prior",stem+"AA",b+"_look_seven")])
    return rows
def boot(y):
    P=y.shape[0];assert P==2048
    lo=[];hi=[]
    rng=np.random.default_rng(66148)
    for j in range(16):
        a=np.zeros((1000,y.shape[1]))
        for block in (y[:1024],y[1024:]):a+=rng.multinomial(1024,np.full(1024,1./1024),size=1000)@block
        lo.append(a/P)
    return np.quantile(np.concatenate(lo),[.025,.975],0)
def collect(out):
    rows=[];choices=[];pairs=[];items=[];checks=[];scores=[]
    parts=[]
    for r,j in pieces():
        p=dep(which(r,j));checks.append(json.loads((p/"result.json").read_text()))
        parts.append(dict(np.load(p/"costs.npz")))
    y,a,g,z=[np.concatenate([p[q]for p in parts])for q in ("y","first","gain","final")]
    assert len(y)==2048
    for label,I in GROUP.items():
        s=parent_metrics(y,I);n=len(y)
        for j,k in enumerate(NAMES_ALL):
            rows.append(dict(group=label,method=k,n=n,**{x:float(v[:,j].mean())if v.dtype!=bool else int(v[:,j].sum())for x,v in s.items()}))
        for v in contrast(y,a,g,z,I):choices.append(dict(group=label,**v))
        metrics=("gain_mrad","min_mrad")
        keys=contrast_names()
        V=np.stack([s[f][:,NAMES_ALL.index(x)]-s[f][:,NAMES_ALL.index(y)]for _,_,_,x,y in keys for f in metrics],1)
        ci=boot(V)
        for j,(t,b,l,left,right)in enumerate(keys):
            for h,name in enumerate(metrics):
                k=j*2+h;v=V[:,k]
                pairs.append(dict(group=label,packet=t,model=b,term=l,metric=name,method=left,reference=right,
                      n=n,mean=v.mean(),low=ci[0,k],high=ci[1,k],r1=v[:1024].mean(),r2=v[1024:].mean(),
                      better=int((v>1.e-10).sum()),worse=int((v< -1.e-10).sum())))
    for a,x in (("control",rows),("decisions",choices),("effects",pairs)):export(out/(a+".csv"),x)
    result(dict(n=len(y),methods=len(NAMES_ALL),groups=ROOTS,measurements=sum(x["measured"]for x in checks),
              stamps=sum(x["checks"]for x in checks),labels=NAMES_ALL))
def plan():
    q={which(r,j):Task("mx_yegrade.py",(r,j),files=GF+signature(r,j)+(DIR/"yeact"/which(r,j)/"done.json",),gpu=6500)
        for r,j in pieces()}
    q["summary"]=Task("mx_yegrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":collect(out)
    else:test(int(sys.argv[1]),int(sys.argv[2]),out)
