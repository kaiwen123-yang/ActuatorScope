"""Fresh calibration histories and independently balanced development checks."""
from dx_factordata import *
from collections import Counter

def execute(part,first,out):
    seed,n,width=FA_GRIDS[part]
    frames=[];targets=[];meta=[];checked=0
    for i in range(first,first+width):
        x,t,g,k=fa_parent(seed,i,part)
        frames.append(x);targets.append(t);meta.append(g);checked+=k
        print(i,flush=True)
    a=pack(frames);v=np.stack(targets);q=np.stack(meta)
    assert all(np.isfinite(b).all()for b in (*a.values(),v))
    save(out/"obs.npz",**{k:b.astype("f")for k,b in a.items()})
    save(out/"truth.npz",state=v.astype("f"),meta=q)
    result(dict(n=len(frames),same_onset=int((q[:,0,4]==q[:,0,5]).sum()),matches=checked,peak_N=float(v[...,0].max())))

def complete():
    out={}
    for part,(seed,n,width)in FA_GRIDS.items():
        blocks=[json.loads((dep(k)/"result.json").read_text())for k in fa_parts(part)]
        assert sum(r["n"]for r in blocks)==n
        out[part]=dict(seed=seed,n=n,rows=n*8*LEN_D,tracks=n*8,identical_onset=sum(r["same_onset"]for r in blocks),
                  checked=sum(r["matches"]for r in blocks),peak_N=max(r["peak_N"]for r in blocks))
    factors=Counter(fa_setting(seed,i,"check")for i in range(FA_GRIDS["check"][1]))
    assert len(factors)==4*3*2*4 and set(factors.values())=={4}
    result(dict(parts=out,cells=len(factors),per_cell=4,driver=C_DRIVER,materials=C_MATERIALS,laws=FA_DRIVE,
       policies=POLICY_TEST,observations_only=True))

def plan():
    verify_graph("dxoctet",True)
    q={k:Task("mx_dxfactordata.py",(part,int(k[len(part):])),files=FA_FILES)for part in FA_GRIDS for k in fa_parts(part)}
    q["summary"]=Task("mx_dxfactordata.py",("summary",),tuple(q))
    return q

if __name__=="__main__":
    if sys.argv[1]=="summary":complete()
    else:execute(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
