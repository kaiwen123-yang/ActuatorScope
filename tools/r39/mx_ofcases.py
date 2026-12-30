"""Predeclared case revisits. Frozen active policies and unseen suffix noise."""
from nr_actions import *
from mx_flow import verify
HIST=((4050041,44),*CASES)
TRACK=(7,2,21)
FOCUS=(3,2,1)
REPEATS=range(50,66)
SIGCASE=FILES+("mx_nrunseen.py",DIR/"nrunseen/p4050041_42/done.json",
               *(source(*a)/"done.json"for a in CASES))
def prep(c,out):
    root,i=HIST[c];m=load_control(["fuse"]);s=sw_sample(root,i);w=weigh()
    if c==0:
        with np.load(verify(DIR/"nrunseen/p4050041_42")/"legal.npz")as f:
            a={k:f[k][2:3,:10]if k in ("features","values","gain","trace","moves")else f[k][2:3]for k in f}
        b=design(s,m,bundles(),root,i,False);a["cmd"]=b.pop("cmd")[None]
        for k in b:np.testing.assert_allclose(a[k][0],b[k],rtol=0.,atol=1.e-8)
        names=NAMES[:10]
    else:
        names,mv,cmd,_=case_menu(root,i)
        data=[]
        for j in range(3):
            pkt,_,h,late,t=origin(s,m,w[j][0],root,i);np.testing.assert_array_equal(t,cmd[j])
            info=derivatives(worlds(pkt,m))
            q=synthesize(pkt,info,h,late,mv[j],np.zeros(len(names)))
            q.update(cmd=t);data.append(q)
        a=pack(data)
    save(out/"legal.npz",**a);result(dict(c=c,names=names,root=root,i=i))
def test(c,r,out):
    root,i=HIST[c];s=sw_sample(root,i);m=load_control(["fuse"]);w=weigh()
    d=dict(np.load(dep(f"m{c}")/"legal.npz"));blocks=[];err=[]
    for j,moves in enumerate(d["moves"]):
        branch=[];b=bundles()if not c else w[j][0]
        for sub in (2,4):
            scores=[];terms=[]
            for k,a in enumerate(moves):
                z=capture(s,m,b,root,i,a,r,sub)
                if k==0:
                    base=z
                    if sub==2:np.testing.assert_array_equal(z["cmd"][:25],d["cmd"][j])
                t,e=paired(base,z);err.append(e);scores.append(z["scores"]);terms.append(t)
            branch.append(dict(y=np.stack(scores),terms=np.stack(terms)))
        blocks.append(pack(branch))
    save(out/"case.npz",**pack(blocks))
    result(dict(c=c,r=r,calls=len(err),gap=np.max(err,0).tolist()))
def collect(out):
    rows=[];total=0;gaps=[]
    for c,(root,i)in enumerate(HIST):
        names=json.loads((dep(f"m{c}")/"result.json").read_text())["names"]
        labels=[]
        for r in REPEATS:
            p=dep(f"c{c}r{r}");q=json.loads((p/"result.json").read_text());total+=q["calls"];gaps.append(q["gap"])
            labels.append(dict(np.load(p/"case.npz")))
        t=pack(labels);save(out/f"c{c}.npz",**t)
        y=t["y"];b=y[...,0,:]
        for k,name in enumerate(names):
            a=y[...,k,:];d=t["terms"][...,k,:,:];flag=diagnostic(d,b,a)
            r=joint_contact(a[...,:40],b[...,:40])["joint"].all((1,2))
            for v in (TRACK[c]%12,TRACK[c]%12+12):
                j=v%12;delta=(a-b)[...,16+v]
                key="miss_energy"if v<12 else"switch_miss"
                rows.append(dict(root=root,parent=i,action=name,channel=v,focus=int(k==FOCUS[c]and v==TRACK[c]),
                    n=delta.size,n_up=int((delta>DRY).sum()),flipped=int(flag[key][...,j].sum()),
                    min_delta=delta.min(),max_delta=delta.max(),mean=delta.mean(),trials=len(r),joint=int(r.sum()),
                    large=int((r&((b-a)[...,1]>.01).all((1,2))).sum())))
    export(out/"report.csv",rows)
    result(dict(cases=HIST,calls=total,gap=np.max(gaps,0).tolist(),start=50,end=65))
def plan():
    jobs={f"m{c}":Task("mx_ofcases.py",("make",c),files=SIGCASE)for c in range(3)}
    for r in REPEATS:
        for c in range(3):jobs[f"c{c}r{r}"]=Task("mx_ofcases.py",("test",c,r),(f"m{c}",))
    jobs["summary"]=Task("mx_ofcases.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);op=sys.argv[1]
    if op=="make":prep(int(sys.argv[2]),out)
    elif op=="summary":collect(out)
    else:test(int(sys.argv[2]),int(sys.argv[3]),out)
