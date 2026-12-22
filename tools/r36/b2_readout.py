"""Replay a paired decoder with no training labels. Initial read cannot access the updated evidence."""
from common import *
import b2_read as net,b2_plant as b,b2_data as data
import torch as t
from torch.nn import functional as F
import sys
DIR=b.HOME/"readout_eval"
DIR.mkdir(exist_ok=True)
def path(tag,mode,seed):return DIR/f"{tag}_{seed}_{mode}.npz"
def source():return [*net.source(),sha(Path(__file__))]
def inputs(tag,device):
    # Keep a separated data view for the scoring program.
    values=net.load(tag,device=device)
    values[-1].fill_(float("nan"))
    return values[:-1]
def prefix(net0,args):
    tk,mt,lc,goal,early,slope=args[:6]
    ctx,summary=net0.encode(tk,mt,lc)
    out,h=net0.forecast(ctx,summary,goal,early,slope)
    pred=args[7]+3*(out[:,:,:9].tanh()-out[:,:1,:9].tanh())
    return pred,h,.01+F.softplus(out[:,:,9:])
def second(model,h,late,phys):
    # Independent suffix map. Actual control can call on just the five continuation entries.
    out=model.after(t.cat([h,late],-1))
    return phys+3*out[:,:,:9].tanh(),.01+F.softplus(out[:,:,9:])
def inputsig(tag,mode,seed):
    return np.array([*source(),sha(net.path(mode,seed)),str(seed),mode,tag])
@t.inference_mode()
def member(xs,tag,mode,seed):
    f=path(tag,mode,seed);stamp=inputsig(tag,mode,seed)
    if f.exists():
        with np.load(f) as d:np.testing.assert_array_equal(stamp,d["sig"])
        return
    model=net.frozen(mode,seed)
    vals=[]
    for j in range(0,len(xs[0]),512):
        args=[v[j:j+512] for v in xs]
        first,h,s=prefix(model,args)
        post,a=second(model,h,args[6],args[8])
        if j==0:
            net.check_causal(model,[v[:64]for v in args]+[None])
            for k in range(0,25,5):
                sl=slice(k,k+5)
                piece,_=second(model,h[:,sl],args[6][:,sl],args[8][:,sl])
                t.testing.assert_close(piece,post[:,sl],atol=2e-5,rtol=1e-4)
        vals.append([u.cpu().numpy() for u in (first-args[7],post-args[8],s,a)])
    pack={k:np.concatenate(v) for k,v in zip(("pre","post","pre_sd","post_sd"),zip(*vals))}
    check(all(np.isfinite(y).all()for y in pack.values()),"finite")
    save(f,sig=stamp,**pack)
    print("evaluated",tag,mode,seed,flush=True)
def main(tag,modes):
    verify();net.orig.setup(4101,.18)
    xs=inputs(tag,"cuda")
    for m in modes:
        for s in data.SEEDS:member(xs,tag,m,s)
if __name__=="__main__":main(sys.argv[1],sys.argv[2:] or net.MODES)
