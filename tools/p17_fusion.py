"""Use frozen CNN command-delay predictions in a causal grid controller."""
import argparse
import ctypes as ct
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import p17_drive as sim
from p17_readout import DIR, features, net, SEEDS, check, freeze
from p17_drive import OUT, WORK, hash_file, sample

HERE = Path(__file__).resolve()
CPP = HERE.parent/"deploy/p17_fusion.cpp"
CASES = ("validation","nominal","both")
RULES = ["diff","rotated","plain"]
CACHE = WORK/"fusion"


def config():
    return dict(controller=sim.config(),src=hash_file(HERE),cpp=hash_file(CPP),
                lock=hash_file(DIR/"lock.json"),rules=RULES,panels=list(CASES))


def predict():
    import torch
    torch.set_num_threads(1)
    freeze()
    CACHE.mkdir(exist_ok=True,parents=True)
    engine = sim.build()
    for panel in CASES:
        scores = []
        batches = [sample(panel,i) for i in range(0,256,8)]
        rx = np.concatenate([d[0]["rx"] for d in batches]).astype(np.float32)
        for kind in ("cnn_diff","cnn"):
            preds = []
            x = features(rx,kind=="cnn_diff")
            for seed in SEEDS:
                file = DIR/f"{kind}_{seed}.npz"
                info = check(file)
                assert (info["seed"],info["kind"])==(seed,kind)
                with np.load(file,allow_pickle=False) as f:
                    model = net(kind,x.shape[-1])
                    model.load_state_dict({k:torch.tensor(f[k]) for k in model.state_dict()})
                    model.eval()
                    with torch.inference_mode():
                        u = torch.from_numpy((x-f["mu"])/f["sd"])
                        logits = torch.cat([model(v) for v in u.split(128)])[:,:4]
                        preds.append(torch.softmax(logits,1).numpy())
            scores.append(np.mean(preds,axis=0,dtype=np.float64))
        file = CACHE/(panel+".npz")
        np.savez(file,prob=np.stack([scores[0],np.roll(scores[0],1,axis=1),scores[1]],1),
                 inputs=np.array([v[-1] for v in batches]))
        file.with_suffix(".json").write_text(json.dumps(dict(cfg=config(),sha=hash_file(file))))
        print(panel,flush=True)


def engine():
    with patch.object(sim,"SOURCE",CPP):
        e=sim.build()
    e.lib.lag_choice.argtypes=[ct.c_void_p,ct.c_void_p]
    e.lib.lag_choice.restype=ct.c_int
    return e


def choose(e,rx,plan,gain,ref,pre,prob,step):
    from p16_shadow import rt
    packet=rt.packets(rx[200:],40)
    flat=np.full(4,.25)
    p=np.ascontiguousarray(prob,dtype=np.float64)
    assert p.shape==(4,) and p.min()>=0 and np.isclose(p.sum(),1)
    action,track,last=[],[],0
    a,b,c=np.empty((49,200)),np.empty((4,16)),np.empty(4)
    with rt.Observer(e,rx[:200],plan,gain,ref,pre,cut=200,signed=False,events=False) as m:
        assert e.lib.drive17_init(m.ptr,packet.ctypes.data,4)==240
        for t in range(0,200,17):
            j=e.lib.drive17_next(m.ptr,t,last,packet.ctypes.data,4,a.ctypes.data,b.ctypes.data,c.ctypes.data)
            assert 0<=j<49 and j==e.lib.lag_choice(m.ptr,flat.ctypes.data)
            pair=e.lib.lag_choice(m.ptr,p.ctypes.data)
            assert 0<=pair<49
            last=pair//7
            action.append(last)
            raw,y=step(last)
            track.append(y)
            packet=rt.packets(raw,len(raw))
    return action,np.concatenate(track)


def run(e,panel,i):
    from p16_shadow import SelectedPlant, replay
    start=monotonic()
    src=CACHE/(panel+".npz")
    assert json.loads(src.with_suffix(".json").read_text())==dict(cfg=config(),sha=hash_file(src))
    d,pre,s,z,digest=sample(panel,i)
    with np.load(src,allow_pickle=False) as f:
        assert digest==f["inputs"][i//8]
        prob=f["prob"][i*8:i*8+64]
    action=np.empty((64,3,12),np.uint8)
    y=np.empty((64,3,200))
    for k in range(64):
        for j in range(3):
            obj=SelectedPlant(d,k)
            obj.source,obj.noise=s[k],z[k]
            obj.stale=np.diff(s[k],prepend=-1)==0
            obj.stale[:3],obj.stale[3]=True,False
            action[k,j],y[k,j]=choose(e,*(d[h][k] for h in ("rx","plan","gain","ref")),
                                       pre[k],prob[k,j],obj.step)
    np.testing.assert_array_equal(replay(d,action),y)
    cost=1000*np.sqrt(((y-d["ref"][:,None])**2).mean(-1))
    print(panel,i,"PASS",round(monotonic()-start,2),flush=True)
    return dict(cost=cost,action=action,inputs=np.array([digest]))


def part(panel,i,e=None):
    path=CACHE/f"{panel}_{i}.npz"
    meta=path.with_suffix(".json")
    cfg=dict(cfg=config(),panel=panel,offset=i,prob=hash_file(CACHE/(panel+".npz")))
    if not meta.exists() and e is not None:
        np.savez(path,**run(e,panel,i))
        meta.write_text(json.dumps(dict(cfg,sha=hash_file(path))))
    assert json.loads(meta.read_text())==dict(cfg,sha=hash_file(path))
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["predict","run","collect","pilot"])
    cli.add_argument("--worker",type=int,default=0)
    cli.add_argument("--jobs",type=int,default=1)
    a=cli.parse_args()
    if a.mode=="predict":
        predict()
    elif a.mode=="collect":
        out={}
        for p in CASES:
            parts=[part(p,i) for i in range(0,256,8)]
            for k in parts[0]:
                out[p+"_"+k]=np.concatenate([z[k] for z in parts])
        dest=OUT/"p17_fusion.npz"
        np.savez_compressed(dest,**out)
        dest.with_suffix(".json").write_text(json.dumps(dict(config(),sha=hash_file(dest)),
                                              indent=2,sort_keys=True)+"\n")
        print("PASS",len(parts)*len(CASES))
    else:
        assert 0<=a.worker<a.jobs
        e=engine()
        if a.mode=="pilot":
            part(CASES[0],0,e)
        else:
            for p,i in [(p,i) for i in range(0,256,8) for p in CASES][a.worker::a.jobs]:
                part(p,i,e)
