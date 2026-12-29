"""Build causal numeric histories without loading hidden-state labels for inference."""
from dx_separate import *

def run_bs(part,first,out):
    setup(41700)
    models=reader_bs()
    linear=dict(np.load(verify(DIR/"dxoctfit"/OCT_LIN)/"packet.npz"))
    inputs=[];maxprefix=0.;raw=0
    for i,k in enumerate(fa_parts(part)[first:first+4]):
        d=branches_b(k)
        v=frozen_features(d,models,linear)
        if i==0:
            # Arbitrarily alter the not-yet-executed candidate data. No change to the calibrator inputs.
            q={k:t[:2].copy()for k,t in d.items()}
            y=frozen_features(q,models,linear)
            for n in (8,25,46):
                view={key:z[:,:,:n]for key,z in q.items()}
                view["act"]=-view["act"]
                view["forecast"]=view["forecast"][:,:,:,::-1].copy()
                got=frozen_features(view,models,linear)
                for key in y:maxprefix=max(maxprefix,float(abs(y[key][:,:,:n]-got[key]).max()))
            raw+=2*8*3
        inputs.append(v)
    assert maxprefix<1.e-4,maxprefix
    records={k:np.concatenate([x[k]for x in inputs])for k in inputs[0]}
    assert all(np.isfinite(v).all()for v in records.values())
    save(out/"features.npz",**records)
    result(dict(first=first,parents=len(records["X"]),gap=maxprefix,prefix=raw))

def finish():
    g={}
    for part,(_,n,_)in FA_GRIDS.items():
        a=[json.loads((dep(name)/"result.json").read_text())for name in windows_bs(part)]
        assert sum(r["parents"]for r in a)==n
        g[part]=dict(n=n,gap=max(r["gap"]for r in a),checks=sum(r["prefix"]for r in a))
    result(dict(width=BS_INPUT,branches=BS_TEACH,model_seed=OCT_SEEDS[0],audit=g))

def plan():
    verify_graph("dxfactordata",True);verify_graph("dxoctfit",True)
    jobs={k:Task("mx_dxseparate.py",(s,int(k[len(s):])),files=SPLIT_B_FILES)for s in FA_GRIDS for k in windows_bs(s)}
    jobs["summary"]=Task("mx_dxseparate.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":finish()
    else:run_bs(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
