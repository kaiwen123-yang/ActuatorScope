"""Frozen logits for finite single-axis worlds. Forecast stage never reads future response arrays."""
from common import *
import abc_plant as p,abc_net as net,abc_probe as pr,abc_info as info
import torch as t
import sys
DIR=p.BASE/"pred"
DIR.mkdir(exist_ok=True)
def inputs(tag):
    x=p.load(tag,["command","lowh"])
    v=[];obs={k:[] for k in info.CHANNELS}
    for j,f in enumerate(p.blocks(tag)):
        with np.load(pr.path(f)) as a:
            check(np.array_equal(a["sig"],pr.sig(f)),"queries")
            v.append(a["probe"])
        # Only simulated observations, not future trajectories. Preserve identical noise streams.
        with np.load(f) as a:
            z=dict(task=a["task"],refh=a["refh"].astype(float),refpost=np.zeros((p.BS,32,3,4,2)))
            for ch in obs:obs[ch].append(info.observe(z,p.ROOTS[tag][0],j,ch)[1])
    make=lambda a:t.as_tensor(a,device='cuda',dtype=t.float32)
    static=[make(y) for y in (x['command'][:,:24],x['lowh'],np.concatenate(v))]
    return {ch:(*static,make(np.concatenate(y)),make(np.tile(info.CHANNELS[ch],(len(x['command']),1)))) for ch,y in obs.items()}
def sig(tag,seed):
    return np.array([sha(Path(__file__)),*net.sources(),*[sha(net.modelpath(seed,m)) for m in net.MODES],
                     *[sha(path) for path in p.blocks(tag)]])
def path(tag,s):return DIR/f"{tag}_{s}.npz"
@t.inference_mode()
def predict(tag,seed):
    ver=sig(tag,seed)
    out=path(tag,seed)
    if out.exists():
        with np.load(out) as a:check(np.array_equal(a["sig"],ver),"predictions")
        return
    inp=inputs(tag);scores={}
    for m in net.MODES:
        model=net.freeze(seed,m)
        for ch,items in inp.items():
            h=t.cat([model(*v) for v in zip(*(x.split(512) for x in items))])
            scores[m+"_"+ch]=(h-h.amax(1,keepdim=True)).cpu().numpy()
        print(tag,seed,m,flush=True)
    check(all(np.isfinite(v).all() for v in scores.values()),"finite")
    check(np.array_equal(ver,sig(tag,seed)),"drift")
    save(out,sig=ver,**scores)
if __name__=="__main__":
    verify();s=int(sys.argv[1]);net.init('cuda',s)
    for tag in sys.argv[2:]:predict(tag,s)
