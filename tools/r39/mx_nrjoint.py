"""Frozen policy labelling. Predictions are hashed in separate tasks before scores are opened."""
from nr_select import *
from jx_episode import latent
PANEL=("lh","direct","parts","cause")
COMPARE=("old","old_more","physical","direct","parts","confident","fixed_joint","blind","stay")
def batch(root,j,mask):
    buf=[]
    for i in range(N):
        with np.load(verify(DIR/"nrtrial"/job(root,i,"d"),False)/"legal.npz")as f:
            buf.append({k:f[k][j,mask]for k in f.files if k not in ("cmd","early_a","early_h")})
    return pack(buf)
def choose(root,out):
    setup(45100);selected=[]
    for j in range(3):
        w=weights(j);d=batch(root,j,0)
        x=route(d,w);y=route(batch(root,j,1),w,True)
        x["blind"]=y;idx=np.stack([x[k]for k in POLICIES],1)
        assert np.array_equal(x["primary"],route(d,w,True))
        ok=d["gain"]>0.
        old=risk(signals(d),*load_rise("aware",44101+j))[0][...,2]
        inp=inputs(d,"parts")
        p=np.stack((old,infer(d,*w["direct"],inp)["prob"][...,2],infer(d,*w["parts"],inp)["prob"][...,2],
                     causal_infer(d,*w["cause"],inp)["rise"]))
        selected.append(dict(ids=idx,table=p,valid=ok,hyp=d["hyp"],risk=x["prob"],score=x["score"]))
    sel={k:np.stack([a[k]for a in selected],1)for k in selected[0]}
    save(out/"choices.npz",**sel);result(dict(ids=POLICIES,root=root,methods=PANEL))
def labels(root):
    rows=[]
    for i in range(N):
        with np.load(verify(DIR/"nrtrial"/job(root,i,"t"),False)/"truth.npz")as d:
            rows.append(dict(y=d["y"],edit=d["edit"]))
    return pack(rows)
def scores(out):
    rules=json.loads((verify(DIR/"nrgrade/calibrate")/"result.json").read_text())["cuts"]
    cuts=[.32,rules["direct_ratio"],rules["parts_ratio"],json.loads((verify(DIR/"nrcause/cut")/"result.json").read_text())["cause"]]
    rows=[];seeds=[];upper=[];counts=[];riskpairs=[];decisions0=[];tests=[];pairs=[];contrib=[];witness=[]
    for root in TEST:
        v=labels(root);y=v["y"];a=v["edit"]
        d=dict(np.load(dep("s"+str(root))/"choices.npz"))
        assert y.shape==(N,3,2,2,2,K_DEPLOY,41)
        # Legal vs masked branches share the complete no-edit reference.
        np.testing.assert_array_equal(y[:,:,:,:,0,0],y[:,:,:,:,1,0])
        base=y[:,:,:,:,0,0,:40]
        ids=d["ids"];h=d["hyp"]
        def key(k):return POLICIES.index(k)
        group=[];used=[]
        for j,k in enumerate(POLICIES):
            b=int(k=="blind")
            ind=ids[:,:,j,None,None,None]
            group.append(np.take_along_axis(y[:,:,:,:,b],ind[...,None],axis=4).squeeze(4))
            used.append(np.take_along_axis(a[:,:,:,:,b],ind,axis=4)[...,0]>1.e-10)
        controlled=np.stack(group,4);moved=np.stack(used,4)
        diff=controlled[...,:40]-base[...,None,:]
        flags=joint_contact(controlled[...,:40],base[...,None,:])
        tags={k:q.all(3)for k,q in flags.items()if k in ("force","task","joint")}
        tags["large"]=tags["joint"]&(diff[...,1]<-.01).all(3)
        for j,k in enumerate(POLICIES):
            data=controlled[...,j,:];f=tags["joint"][...,j].all((1,2))
            rows.append(dict(root=root,method=k,n=N,issued=int(moved[...,j].all((1,2,3)).sum()),
                   **{name:int(w[...,j].all((1,2)).sum())for name,w in tags.items()},
                   ever=int(tags["joint"][...,j].any((1,2)).sum()),
                   over5=int(flags["over5"][...,j].any((1,2,3)).sum()),full_N=data[...,0].mean(),
                   slide_N=data[...,1].mean(),xy_mm=data[...,3].mean(),peak_N=data[...,4].mean(),estimate_N=data[...,40].mean()))
            for s in range(3):
                seeds.append(dict(root=root,method=k,seed=SEEDS[s],n=N,futures=N*2,
                   **{name:int(w[:,s,:,j].sum())for name,w in tags.items()},twice=int(tags["joint"][:,s,:,j].all(1).sum()),
                   burden=int(flags["burden"][:,s,:,:,j].any(2).sum())))
            for i in np.flatnonzero(f):
                witness.append(dict(root=root,parent=i,method=k,indices=" ".join(str(t)for t in ids[i,:,j]),
                     smallest_full_N=-diff[i,...,j,0].max(),smallest_slide_N=-diff[i,...,j,1].max(),
                     mean_slide_N=-diff[i,...,j,1].mean(),worst_A=diff[i,...,j,np.r_[16:22,28:34]].max(),
                     worst_Nm=diff[i,...,j,np.r_[22:28,34:40]].max()))
        for b,label in enumerate(("read","blind")):
            mark=joint_contact(y[:,:,:,:,b,:,:40],base[...,None,:])
            for k in ("force","task","joint"):
                for end,menu in ((5,"original"),(K_DEPLOY,"expanded")):
                    w=mark[k].all(3)[...,1:end]
                    u=w.all(2).any(-1).all(1)
                    upper.append(dict(root=root,route=label,menu=menu,metric=k,n=N,
                           per_future=int(w.any(-1).sum()),robust=int(u.sum()),same_slot=int(w.all((1,2)).any(-1).sum())))
                    if end==K_DEPLOY:
                        for who in (("blind",)if b else ("primary","old","old_more","physical","parts","direct","fixed_joint")):
                            hit=tags[k][...,key(who)].all((1,2));assert not np.any(hit&~u)
                            succ=tags[k][...,key(who)]
                            decisions0.append(dict(root=root,route=label,method=who,metric=k,feasible=int(u.sum()),
                               selected=int(hit.sum()),missed=int((u&~hit).sum()),single=int(succ.sum()),conditions=N*6))
        for k in COMPARE:
            lhs=key("primary");rhs=key(k)
            for z in ("task","joint","large"):
                q=tags[z].all((1,2)).astype(float)
                tests.append((dict(root=root,reference=k,metric=z),q[:,lhs]-q[:,rhs]))
            for col,t in ((0,"full_N"),(1,"slide_N"),(4,"peak_N")):
                tests.append((dict(root=root,reference=k,metric=t),
                       (controlled[...,lhs,col]-controlled[...,rhs,col]).mean((1,2,3))))
        truth=y[:,:,:,:,0,:,16:40]-base[...,None,16:40]
        positive=truth>DRY;valid=d["valid"][:,:,None,None,:,None]
        up=positive&valid;neg=(~positive)&valid
        measures={}
        for j,k in enumerate(PANEL):
            p=d["table"][:,:,j,None,None,:,:]>cuts[j]
            sm=lambda a:a.reshape(N,-1).sum(1)
            numerator=sm(up&~p);den=sm(up);false=sm(neg&p);others=sm(neg)
            ok=(den>0)&(others>0)
            rates=np.stack([numerator/den.clip(1),false/others.clip(1)],-1)
            measures[k]=rates[ok]
            miss,alarm=rates[ok].mean(0)
            counts.append(dict(root=root,method=k,cut=cuts[j],n=N,eligible=int(ok.sum()),miss=miss,alarm=alarm,
                positive=int(den.sum()),missed=int(numerator.sum()),negative=int(others.sum()),false_count=int(false.sum())))
        for ref in ("lh","direct"):
            for j,z in enumerate(("miss","alarm")):
                tests.append((dict(root=root,reference=ref,metric="parts_"+z),(measures["parts"]-measures[ref])[:,j]))
        correct=(np.arange(N)//12%3)[:,None]==h
        a1=key("primary");a0=key("blind")
        for z in ("task","joint"):
            mark=tags[z].all(2)
            contrib.append(dict(root=root,criterion=z,n=N,correct_all=int(correct.all(1).sum()),all_change=int(
             (abs(controlled[...,a1,:6]-controlled[...,a0,:6]).max((2,3,4))>DRY).all(1).sum()),
             improved=int((mark[...,a1]&~mark[...,a0]).sum()),lost=int((~mark[...,a1]&mark[...,a0]).sum())))
    for r,v in tests:
        rad=student.ppf(1.-.025/len(tests),len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
        pairs.append(dict(**r,n=len(v),delta=v.mean(),lo=v.mean()-rad,hi=v.mean()+rad,lower=int((v<0.).sum())))
    for name,v in (("strict",rows),("seeds",seeds),("ceiling",upper),("choices",decisions0),("cases",witness),
             ("risk",counts),("pairs",pairs),("information",contrib)):
        if v:export(out/(name+".csv"),v)
    result(dict(n=N,roots=TEST,tests=len(tests),policies=POLICIES,primary=PRIMARY,witness_rows=len(witness)))
def plan():
    verify_graph("nrtrial",True);verify_graph("nrcause",True)
    files=SELECT_FILES+(DIR/"nrtrial/summary/done.json",)
    tasks={f"s{root}":Task("mx_nrjoint.py",(root,),files=files)for root in TEST}
    tasks["summary"]=Task("mx_nrjoint.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":scores(out)
    else:choose(int(sys.argv[1]),out)
