"""Paired replacement of one quarter of the training interventions; held temporal and state-dependent laws."""
from dx_temporal import *

def wave_parts(k):
    step=W_BLOCK if k=="train"else 8
    stop=len(pick_ids())if k=="train"else W_TOTAL
    return [k+str(i)for i in range(0,stop,step)]

def run_wave(k,first,out):
    ids=pick_ids()[first:first+W_BLOCK]if k=="train"else np.arange(first,first+8)
    x=[];v=[];tags=[]
    for i in ids:
        a,b,m=wave_parent(int(i),k)
        x.append(a);v.append(b);tags.append(m)
        print(int(i),flush=True)
    data=pack(x);labels=pack(v);meta=np.stack(tags)
    assert np.array_equal(meta[:,0,0],ids)
    assert all(np.isfinite(v).all()for v in (*data.values(),*labels.values()))
    save(out/"input.npz",**{n:u.astype("f")for n,u in data.items()})
    save(out/"truth.npz",**{n:u.astype("f")for n,u in labels.items()},meta=meta)
    result(dict(split=k,n=len(ids),sessions=int(np.prod(meta.shape[:2])),ticks=int(labels["clip"].size),
         start=first,clipped=int(labels["clip"].sum()),range=float(abs(labels["theta"]).max())))

def plan():
    verify_graph("dxduet",True)
    jobs={}
    for k in ("train","test"):
        for name in wave_parts(k):
            jobs[name]=Task("mx_dxwaves.py",(k,int(name[len(k):])),files=WAVEFILES)
    jobs["summary"]=Task("mx_dxwaves.py",("summary",),tuple(jobs))
    return jobs
def finish_waves():
    folds={}
    for k in ("train","test"):
        tab=[json.loads((dep(t)/"result.json").read_text())for t in wave_parts(k)]
        folds[k]=dict(root=DATA_D["train"][0]if k=="train"else W_CHECK,cases=W_TRAIN if k=="train"else W_TEST,
              **{f:sum(q[f]for q in tab)for f in ("n","sessions","ticks","clipped")},peak_coord=max(q["range"]for q in tab))
    idx=pick_ids()
    assert len(set(idx))==len(idx)==1024 and len(idx[idx%2==0])==512
    result(dict(folds=folds,selection=W_IDX,rows_identical_up_to_onset=len(idx),dynamic_restore_checks=16))
if __name__=="__main__":
    k=sys.argv[1]
    if k=="summary":finish_waves()
    else:run_wave(k,int(sys.argv[2]),Path(os.environ["MX_OUT"]))
