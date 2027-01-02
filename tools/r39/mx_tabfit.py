from mx_taa import FILES,GROUP,SPLIT,chunks,job,read,DIR,TOP,Task,verify,dep,result,Path,np,json,sys,os,export
from tab_value import VARIANTS,FOLDS,SEEDS,STEPS,train,torch,restore,evaluate,labels,value,folds
H=tuple(range(-1,FOLDS))
F=FILES+("tab_value.py","mx_tabfit.py",DIR/"taa/summary/done.json",TOP/"experiments/r39/tab_design.md")
def key(k,h,s):return k+("all"if h<0 else str(h))+"_"+str(s)
def inputs(split):return tuple(DIR/"taa"/job(split,i)/"done.json"for i in chunks(split))
def plan():
    files=F+inputs("fit")
    q={key(k,h,s):Task("mx_tabfit.py",(k,h,s),files=files,gpu=5300)for h in H for s in SEEDS for k in VARIANTS}
    q["summary"]=Task("mx_tabfit.py",("summary",),tuple(q));return q
def net(k):
    return [restore(k,torch.load(verify(DIR/"tabfit"/key(k,-1,s))/"value.pt",map_location="cpu",weights_only=True))for s in SEEDS]
def records(k,get=dep):
    n=SPLIT["fit"][1]
    a=np.full((n,2,3,2,5),np.nan)
    for h in range(FOLDS):
        z=[]
        for s in SEEDS:
            path=get(key(k,h,s))
            with np.load(path/"choice.npz")as f:
                z.append(f["score"]);I=f["index"]
                assert np.array_equal(I,np.flatnonzero(folds(n)==h))
        a[I]=np.mean(z,0)
    assert np.isfinite(a).all()
    return a
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":
        fits=[];oof={}
        for k in VARIANTS:
            for h in H:
                for s in SEEDS:fits.append(json.loads((dep(key(k,h,s))/"result.json").read_text()))
            oof[k]=records(k)
        export(out/"training.csv",fits)
        np.savez(out/"crossfit.npz",**oof)
        result(dict(n=len(fits),steps=sum(v["steps"]for v in fits),folds=FOLDS))
    else:result(train(read("fit"),k,int(sys.argv[3]),int(sys.argv[2]),out))
