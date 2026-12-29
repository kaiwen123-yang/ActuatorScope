"""Paired training-draw substitutions for coverage vs time variation. Test schedules excluded."""
from mx_dxwaves import *
from dx_altfit import *
from mx_dxlongridge import choose_channels,block_lag
W_FIT=WAVEFILES+AFILES+("mx_dxwaves.py","dx_wavefit.py","mx_dxlongridge.py",DIR/"dxwaves/summary/done.json")
MEMORIES=("plain","filter","gate_features","gate_pair","gate_linked","gate_free")
REGIMES=("previous",*W_TRAIN)
W_MODELS=(*MEMORIES,"ridge_split")

def combine_wave(split,mode="both",limit=None):
    assert mode in ("features","labels","both")
    u=[];v=[];tags=[]
    for key in wave_parts(split)[:limit]:
        p=verify(DIR/"dxwaves"/key,False)
        if mode!="labels":
            with np.load(p/"input.npz")as a:u.append(dict(a))
        if mode!="features":
            with np.load(p/"truth.npz")as t:
                v.append({k:t[k]for k in ("state","theta","response")})
                tags.append(t["meta"])
    def combined(d):
        return {k:np.concatenate([a[k]for a in d])for k in d[0]}if d else None
    return combined(u),combined(v),np.concatenate(tags)if tags else None

def replace_train(variant,short=False):
    assert variant in W_TRAIN
    n=1 if short else None
    rows,labs,tags=load_duet("train",batch_count=4 if short else None)
    data,y,ids=combine_wave("train",limit=n)
    where=ids[:,0,0];k=W_TRAIN.index(variant)
    np.testing.assert_array_equal(where,pick_ids()[:len(where)])
    for key in rows:rows[key][where,1]=data[key][:,k]
    for key in labs:labs[key][where,1]=y[key][:,k]
    return rows,labs

def input_loader(variant):
    def read(split,short):
        if split=="train":
            x,y=replace_train(variant,short)
            return tens(x),tens(y)
        assert split=="tune"
        return compute_sets(split,False)
    return read

def train_linear(variant,out):
    # Reproduce the registered three-tap 1e-6 comparator. Same training and substitution budget.
    setup(41380)
    d,t=replace_train(variant)
    f,b=choose_channels(d,"split_lag")
    A=0.;Z=0.;n=0
    for j in range(0,len(f),32):
        x=torch.as_tensor(f[j:j+32],device="cuda",dtype=torch.float64).flatten(0,1)
        s=block_lag(x,3).flatten(0,1)
        target=t["state"][j:j+32]-b[j:j+32]
        c=torch.as_tensor(target,device="cuda",dtype=torch.float64).reshape(-1,14)
        A=A+s.T@s;Z=Z+s.T@c;n+=len(s)
    w=torch.linalg.solve(A+(n*1.e-6)*torch.eye(len(A),device="cuda",dtype=torch.float64),Z).cpu().numpy()
    assert np.isfinite(w).all()and n==4096*2*LEN_D
    save(out/"coefs.npz",state=w)
    result(dict(variant=variant,taps=3,samples=n,weight=1.e-6))

def job_wave(variant,k,s):
    return variant+"_"+k+"_"+str(s)

def wave_model(variant,k,s):
    if variant=="previous":return get_duo(k,s)
    return model_at(k,verify(DIR/f"dxwavefit/{job_wave(variant,k,s)}"))

def wave_linear(variant):
    if variant=="previous":p=verify(DIR/"dxduoscore/fit_ridge_split")/"linear.npz"
    else:p=verify(DIR/f"dxwavefit/lin_{variant}")/"coefs.npz"
    return np.load(p)["state"]
