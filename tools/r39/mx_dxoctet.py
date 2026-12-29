"""Full factorial drive / moving contact / commanded perturbation development generation."""
from dx_octet import *

def part(split,first,out):
    seed,n,b=OCT_SPLITS[split]
    X=[];Y=[];meta=[];errs=[];actual=[]
    for i in range(first,first+b):
        x,y,t,u,gaps=oct_parent(seed,i,split,i<8)
        X.append(x);Y.append(y);meta.append(t);errs.extend(gaps)
        change=np.max(abs(u[1::2]-u[::2]),axis=(1,2))
        assert np.isfinite(change).all()and change.min()>0.
        actual.extend(change)
        print(i,flush=True)
    a=pack(X);v=pack(Y);t=np.stack(meta)
    assert tuple(a)==X_D and tuple(v)==Y_D
    assert all(np.isfinite(z).all()for z in (*v.values(),*a.values()))
    save(out/"x.npz",**{k:z.astype("f")for k,z in a.items()})
    save(out/"labels.npz",**{k:z.astype("f")for k,z in v.items()},meta=t)
    result(dict(first=first,n=b,tracks=b*8,rows=int(v["clip"].size),clips=int(v["clip"].sum()),
           peak=float(v["response"][...,2].max()),min_act_rad=float(min(actual)),check=errs))

def gather():
    folds={}
    for name,(seed,n,block)in OCT_SPLITS.items():
        rows=[json.loads((dep(k)/"result.json").read_text())for k in oct_jobs(name)]
        z=[x for r in rows for x in r["check"]]
        assert len(z)==16
        a={k:sum(r[k]for r in rows)for k in ("n","tracks","rows","clips")}
        assert a["n"]==n and a["tracks"]==8*n and a["rows"]==LEN_D*n*8
        folds[name]=dict(**a,seed=seed,min_max_act_rad=min(r["min_act_rad"]for r in rows),
              max_peak_N=max(r["peak"]for r in rows),integrator_pairs=len(z),max_density_rms_N=max(z))
    result(dict(folds=folds,cells=OCT_CELLS,train_driver="smooth",test_driver=[
         change_law(0,i,"test")for i in range(0,16,4)],locked_prefixes=True))

def plan():
    verify_graph("dxwaves",True)
    jobs={}
    for split in OCT_SPLITS:
        for k in oct_jobs(split):jobs[k]=Task("mx_dxoctet.py",(split,int(k[len(split):])),files=OCT_FILES)
    jobs["summary"]=Task("mx_dxoctet.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":gather()
    else:part(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
