"""E20A. Estimate parameters and signed load from the accessible prefix. Calibrate radii on a separate split."""
from common import *
import uncertain_data as ud, retest, coupled as c, fresh, reliability, latemove as fb, duration as previous
import torch as t
import sys

ROOT=ud.ROOT/"fit"
ROOT.mkdir(exist_ok=True)
KEYS=("p","hist","base","J","clean","plan","feed")
def signature():
    return np.array([sha(Path(__file__)),*ud.generation_sig(),*retest.digest()])

def estimate(batch,nets):
    d=retest.infer_all(batch,"clean",nets)["release3"]
    p,h=batch["p"],batch["hist"]
    z,base,step=fb.paths(p,d,h,batch["plan"])
    starts,_,penalty=fb.hypotheses(4,False,p.device)
    times=t.arange(1,5,device=p.device)*4
    idx=(times-4*starts[:,None]).clamp_min(0)
    X=step[:,idx,:2].clone()
    X[:,0]=0
    scale=p.new_tensor([.001,.025])
    x=(X/scale).flatten(2)
    e=((batch["feed"]-base[:,:4])/scale).flatten(1)
    numer=(x*e[:,None]).sum(2);den=(x*x).sum(2)+1.e-9
    a=(numer/den).clamp(-.35,.35)
    score=2*numer*a-den*a.square()
    # Retain a continuous estimate even if the E19 test would withhold a change.
    ix=t.arange(len(p),device=p.device);k=score[:,1:].argmax(1)+1
    amp=a[ix,k]
    snr=score[ix,k].clamp_min(0).sqrt()
    std=den[ix,k].rsqrt()
    # Local parameter information at the release3 solution. Scale calibration absorbs mismatch.
    _,J=fresh.systems(p,h,d)
    A=J.flatten(1,2)
    G=A.transpose(1,2)@A+4*t.eye(2,device=p.device)
    stdp=t.linalg.inv(G).diagonal(dim1=1,dim2=2).sqrt()
    old=(numer/den).clamp(-.25,.25)
    old_idx=(2*numer*old-den*old.square()-penalty).argmax(1)
    return dict(center=t.cat([amp[:,None],d],1),unit=t.cat([std[:,None],stdp],1),
                start=starts[k],snr=snr,legacy=old[ix,old_idx],legacy_start=starts[old_idx])

def bands(center,unit,truth):
    # One-sided finite sample correction on the score |error|. Three marginal radii at 1-.10/3.
    n=len(center);k=int(np.ceil((n+1)*(1-.10/3)))-1
    return np.partition(abs(center-truth)/unit,k,axis=0)[k]

def metrics(est,truth):
    delta=abs(est["center"]-truth)
    inside=delta<=est["radius"]
    return dict(n=len(truth),mae=delta.mean(0).tolist(),radii=np.percentile(est["radius"],[50,95],axis=0).tolist(),
        coverage=inside.mean(0).tolist(),joint=float(inside.all(1).mean()),
        start_correct=int(((est["start"]==3)&(truth[:,0]!=0)).sum()),nonzero=int((truth[:,0]!=0).sum()),
        old_mae=float(abs(est["legacy"]-truth[:,0]).mean()),old_nonzero=int(np.count_nonzero(est["legacy"])))

def legacy_point():
    j,i=divmod(6518,128)
    with np.load(previous.ROOT/f"{j:03d}.npz") as a:
        check(np.array_equal(a["sig"],previous.sig()),"6518")
        plan=ud.setup(a["plan"][i:i+1,0:1].copy())
        # E18 has nominal in slot zero. Only nominal, not the held action, may enter the input.
        b={k:a[k][i:i+1] for k in ("p","hist","base","J","clean")}
        b.update(plan=plan,feed=a["obs_expected"][i:i+1,0])
        return b

@t.inference_mode()
def run(s):
    verify();c.setup(s)
    sig=signature()
    nets={k:fresh.load_net(k,s,reliability.signature()) for k in ("ordinary","weighted","weighted_random")}
    scale=None
    for tag in (*ud.GROUPS,"case"):
        path=ROOT/f"{tag}_{s}.npz"
        if path.exists():
            with np.load(path) as a:
                check(np.array_equal(a["sig"],sig),"stale fit")
                if tag=="error":scale=a["calibration"]
                else:np.testing.assert_array_equal(scale,a["calibration"])
            continue
        a=legacy_point() if tag=="case" else ud.load(tag)
        rows={}
        for i in range(0,len(a["p"]),1024):
            b={k:t.as_tensor(a[k][i:i+1024],device="cuda",dtype=t.float64) for k in KEYS}
            for k,v in estimate(b,nets).items():rows.setdefault(k,[]).append(v.cpu().numpy())
        values={k:np.concatenate(v) for k,v in rows.items()}
        if tag=="error":
            scale=bands(values["center"],values["unit"],np.column_stack([a["force"],a["latent"]]))
        check(scale is not None and np.all(scale>0),"calibration absent")
        values["radius"]=scale*values["unit"]
        check(all(np.isfinite(v).all() for v in values.values()),"finite")
        save(path,**values,sig=sig,calibration=scale)
        print(tag,s,len(a["p"]),scale,flush=True)

def score():
    sig=signature()
    groups={}
    for tag in ud.GROUPS:
        a=ud.load(tag)
        target=np.column_stack([a["force"],a["latent"]])
        results=[]
        for s in SEEDS:
            with np.load(ROOT/f"{tag}_{s}.npz") as z:
                check(np.array_equal(z["sig"],sig),"fit")
                results.append(metrics(z,target))
        groups[tag]=results
    report("e20a",seeds=SEEDS,groups=groups,columns=["amplitude_Nm","relative_Kp","relative_c"])
if __name__=="__main__":
    if sys.argv[1]=="score":score()
    else:run(int(sys.argv[1]))
