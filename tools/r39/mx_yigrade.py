"""Resolve control choices in a separate dense simulation and recover the former panel bit for bit."""
from yi_decide import *
from ws7_grid import bank
from mx_wlgrade import parent_metrics,GROUP
from mx_yegrade import boot,NAMES_ALL
GF=EF+("mx_yiact.py","mx_yigrade.py","mx_wlgrade.py","mx_wfgrade.py",DIR/"yiact/summary/done.json")
RUNS=("n16","n64","late")
FIT=["fixed_"+k for k in ("D","N","A")]
OPTIONS=["static",*BMARK]+[r+"_"+k for r in RUNS for k in FIT+[b+"_"+q for b in BACKENDS for q in NAMES]]
OPTIONS.extend(b+"_"+f for b in BACKENDS for f in ROUTES)
def evaluate(d,v,x,r,h,proof):
    n=len(v);w,e=noise(r,h,n)
    H,W=grid(d,w,DENSE)
    f=(H[:,:,0,0,None,:8]+e[...,:8]).flatten(1,2)
    assert checksum(f[...,:6])==proof["h3"]and checksum(f)==proof["h4"]
    ids=[x["initial"]];q=x["issued"].astype(int)
    for j,t in enumerate((5,5,7)):
        o=x["first"][:,:,j].astype(int);s=o//49;items=torch.as_tensor(s,device=H.device)
        got=torch.stack([future(H,e,j0,t)for j0 in items.unbind(-1)],2)
        assert checksum(got)==proof["future"][j]
        np.testing.assert_array_equal(q[:,:,j]//49,np.broadcast_to(s[:,:,None,[0,1,2,1,2]],q[:,:,j].shape))
        ids.extend([o,q[:,:,j].reshape(n,256,10)])
    for i,b in enumerate(BACKENDS):
        k=q[:,:,1,i]
        ids.append(np.where(x["gate"],k[:,:,2,None],k[:,:,1,None]))
    u=np.concatenate(ids,2)
    assert u.shape==(n,256,len(OPTIONS)-1)
    assert v.reshape(n,-1)[np.arange(n)[:,None,None],u].all()
    old=bank(d["params"],PRE[d["old"]][:,None],w,DENSE)[2].cpu().numpy()
    base=old[np.arange(n)[:,None],0,np.arange(32)[None],(d["old"]%7)[:,None],:3]
    z=W.flatten(2,4).cpu().numpy()[np.arange(n)[:,None,None],np.repeat(np.arange(32),8)[None,:,None],u,:3]
    a=z.transpose(0,2,1,3).reshape(n,-1,32,8,3)
    scores=np.concatenate((np.broadcast_to(base[:,None,:,None],(n,1,32,8,3)),a),1)
    assert np.isfinite(scores).all()
    return scores
def work(r,j,out):
    setup(66512);start=time.perf_counter();a=verify(DIR/"yiact"/which(r,j))
    logs=json.loads((a/"result.json").read_text())["stamps"]
    rows=[];results=[];matched=0
    for num,h in enumerate(range(j,j+4*STEP,STEP)):
        z=dict(np.load(a/(which(r,h)+".npz")));d,m=inputs(r,j,h)
        y=evaluate(d,m,z,r,h,logs[num]);results.append(y)
        rows.append({k:z[k]for k in ("first","gate","repeat_gate","risk","gain","check")})
    full=np.concatenate(results);vals={k:np.concatenate([v[k]for v in rows])for k in rows[0]}
    if r in FIRST:
        b=np.load(verify(DIR/"yegrade"/which(r,j))/"costs.npz")["y"]
        idx=[i for i,q in enumerate(OPTIONS)if i<1+len(BMARK)or q.startswith(("n16_","late_"))]
        old=[NAMES_ALL.index(OPTIONS[i].replace("n16_","t5_").replace("late_","t7_"))for i in idx]
        np.testing.assert_array_equal(full[:,idx],b[:,old]);matched=int(np.prod(b[:,old].shape[:-1]))
    np.savez(out/"values.npz",y=full,**vals)
    result(dict(n=len(full),root=r,j=j,stamps=len(rows)*5,matched=matched,
           logical=int(np.prod(full.shape[:-1])),seconds=time.perf_counter()-start))
def present(d,ix):
    return d.reshape(len(d),32,8,*d.shape[2:])[:,ix]
def analyze(dataset,groups,tables):
    k,v=dataset;y=v["y"]
    for g in groups:
        ix=GROUP[g];scores=parent_metrics(y,ix)
        for j,label in enumerate(OPTIONS):
            tables["control"].append(dict(panel=k,group=g,method=label,n=len(y),
               **{a:int(u[:,j].sum())if u.dtype==bool else float(u[:,j].mean())for a,u in scores.items()}))
        q=present(v["first"],ix)//49;gate=present(v["gate"],ix);g2=present(v["repeat_gate"],ix)
        changed=q[...,1,1]!=q[...,1,2];old=q[...,0,1]!=q[...,0,2]
        charge=present(v["gain"],ix)[...,1,1]
        expect=present(v["risk"],ix);test=present(v["check"],ix)
        for j,label in enumerate(ROUTES):
            use=gate[...,j]
            tables["gates"].append(dict(panel=k,group=g,method=label,total=use.size,old=int(old.sum()),moved=int(changed.sum()),
                same_pair=int((changed&(q[...,1,1]==q[...,0,1])&(q[...,1,2]==q[...,0,2])).sum()),
                changed_N=int((q[...,1,1]!=q[...,0,1]).sum()),changed_A=int((q[...,1,2]!=q[...,0,2]).sum()),
                enabled=int(use.sum()),parents=int(use.any((1,2)).sum()),different_integral=int((use!=g2[...,j]).sum()),
                price_mrad=float((charge*use).mean()),estimated_mrad=float((expect[...,0]*use).mean()),
                repeat_mrad=float((test[...,0]*use).mean()),sd_mrad=float((expect[...,1]*use).mean())))
        pairs=[]
        for b in BACKENDS:
            s="n64_"+b+"_"
            pairs.extend([(b+"_"+l,s+"NN")for l in ROUTES])
            pairs.extend([(s+"AA",s+"NN"),(s+"AA",s+"AN"),(s+"NA",s+"NN"),(s+"NN",s+"DD"),
                    (s+"AA",s+"DD"),(s+"AA","n16_"+b+"_AA"),(s+"NN","n16_"+b+"_NN"),
                    ("late_"+b+"_AA",b+"_look_seven"),("late_"+b+"_NN",s+"NN"),(s+"AA","n64_fixed_A")])
        pos=lambda s:OPTIONS.index(s)
        gains=np.stack([scores["gain_mrad"][:,pos(a)]-scores["gain_mrad"][:,pos(b)]for a,b in pairs],1)
        ci=boot(gains)
        for h,(a,b)in enumerate(pairs):
            m=gains[:,h]
            tables["pairs"].append(dict(panel=k,group=g,method=a,reference=b,n=len(y),gain_mrad=m.mean(),low=ci[0,h],
                   high=ci[1,h],first=m[:1024].mean(),second=m[1024:].mean(),improved=int((m>1.e-10).sum()),
                   worsened=int((m< -1.e-10).sum()),minimum_delta=(scores["min_mrad"][:,pos(a)]-scores["min_mrad"][:,pos(b)]).mean()))
def summary(out):
    tables={k:[]for k in ("gates","control","pairs")};receipts=[]
    for panel,roots in (("new",ROOTS),("earlier",FIRST)):
        vals=[]
        for r,j in blocks():
            if r not in roots:continue
            d=dep(which(r,j));receipts.append(json.loads((d/"result.json").read_text()));vals.append(dict(np.load(d/"values.npz")))
        info={k:np.concatenate([v[k]for v in vals])for k in vals[0]}
        analyze((panel,info),("primary","extra","endpoints","interior","shift"),tables)
    for k,v in tables.items():export(out/(k+".csv"),v)
    result(dict(roots=ROOTS,methods=len(OPTIONS),**{k:sum(v[k]for v in receipts)for k in ("n","logical","matched","stamps")}))
def plan():
    q={}
    for r,j in blocks():
        k=which(r,j)
        f=GF+assets(r,j)+(DIR/"yiact"/k/"done.json",)
        if r in FIRST:f+=(DIR/"yegrade"/k/"done.json",)
        q[k]=Task("mx_yigrade.py",(r,j),files=f,gpu=6400)
    q["summary"]=Task("mx_yigrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":summary(out)
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
