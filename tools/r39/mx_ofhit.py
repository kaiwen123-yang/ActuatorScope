"""Recover selected slots, check the first strict large hit, score later suffixes without reselection."""
from mx_ofswap import *
from mx_ofwitness import ACTOR,mix
HIT_SIG=SWAP_SIG+("mx_ofswap.py","mx_ofwitness.py",DIR/"ofswap/summary/done.json",DIR/"ofwitness/summary/done.json")
FOLLOW=("drive","masked","explicit","sequence","quarter")
def trace_hit(rep,out):
    r,i=ACTOR;s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh()
    v=dict(np.load(verify(DIR/"ofmenu"/cid(r,i))/"legal.npz"))
    p=dict(np.load(verify(DIR/"ofswap"/str(r))/"swap.npz"))
    ys=[];calls=0;gap=[]
    for j in range(3):
        row=[]
        actions=[(np.zeros((44,6)),np.zeros(2))]
        for k in FOLLOW[:-1]:
            slot=p["pick_"+k][i*3+j]
            assert slot in DEPLOY
            actions.append((v["moves"][j,slot],v["feedback"][j,slot]))
        actions.append(mix(v,j)[10])
        for sub in (2,4):
            cache={};a=[]
            for h,(mv,fb)in enumerate(actions):
                token=(mv.tobytes(),fb.tobytes())
                if token not in cache:
                    z=execute(s,m,w[j][0],r,i,mv,fb,rep,sub)
                    if not h:base=z
                    _,e=paired(base,z);gap.append(e);calls+=1;cache[token]=z["scores"]
                a.append(cache[token])
            row.append(a)
        ys.append(row)
    save(out/"scores.npz",y=np.array(ys));result(dict(rep=rep,calls=calls,gap=np.max(gap,0).tolist()))
def finish_hit(out):
    paths=[dep(f"r{r}")for r in range(66,98)]
    scores=np.stack([np.load(p/"scores.npz")["y"]for p in paths])
    r,i=ACTOR;rows=[];found=[];calls=0
    for p in paths:calls+=json.loads((p/"result.json").read_text())["calls"]
    for k,name in enumerate(FOLLOW,1):
        a=scores[...,k,:40];b=scores[...,0,:40]
        f=joint_contact(a,b);ok=f["joint"].all((1,2));gain=(b-a)[...,1]
        rows.append(dict(root=r,parent=i,method=name,draws=len(a),conditions=6,task=int(f["task"].all((1,2)).sum()),
                     joint=int(ok.sum()),large=int((ok&(gain>.01).all((1,2))).sum()),
                     min_gain=gain.min(),mean_gain=gain.mean(),j1=int(((a-b)[...,28]>DRY).any((1,2)).sum()),
                     j4=int(((a-b)[...,25]>DRY).any((1,2)).sum()),
                     over5=int(f["over5"].any((1,2)).sum())))
    for root in CPARENTS:
        p=dict(np.load(verify(DIR/"ofswap"/str(root))/"swap.npz"))
        _,y=get_truth(root,range(72))
        for key in FOLLOW[:-1]:
            slots=p["pick_"+key]
            a=y[np.arange(len(y)),:,slots,:40];b=y[:,:,0,:40]
            flag=joint_contact(a,b)["joint"].reshape(72,12).all(1)
            gain=(b-a)[...,1].reshape(72,12).min(1)
            for j in np.flatnonzero(flag):
                picks=slots.reshape(72,3)[j]
                found.append(dict(root=root,parent=int(j),method=key,slots=" ".join(OPTIONS[u]for u in picks),
                           n=12,worst=gain[j],large=int(gain[j]>.01)))
    export(out/"futures.csv",rows);export(out/"selected.csv",found)
    result(dict(root=r,parent=i,first=66,last=97,draws=32,calls=calls,complete=len(found)))
def plan():
    verify_graph("ofswap",True)
    jobs={f"r{k}":Task("mx_ofhit.py",(k,),files=HIT_SIG)for k in range(66,98)}
    jobs["summary"]=Task("mx_ofhit.py",("summary",),tuple(jobs),files=HIT_SIG)
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":finish_hit(out)
    else:trace_hit(int(sys.argv[1]),out)
