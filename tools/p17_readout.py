"""CPU-only mechanism decoding. Simulated truth is used for training/scoring only."""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
from p15_tables import OUT, hash_file
from p17_drive import ROOT, WORK, PANELS

DIR = WORK/"readout"
TASKS = ("ridge", "transformer", "gru", "cnn", "cnn_diff")
SEEDS = (5101,5102,5103)
LEVELS = ((1,2,3,4), (.22,.45,1.), (5.,12.,1e4), (1250.,5000.,1e8))
TEST = tuple(list(PANELS)[2:])


def labels(p):
    return np.stack([np.abs(p[:,k,None]-a).argmin(1)
                     for k,a in zip((7,10,11,12),LEVELS)],1)


def features(rx,extra):
    u,a,v,age,held,i,unit,known = rx.transpose(2,0,1)
    # Held observations provide context. Expose the explicit missingness flag.
    x = [3*u,4*a,v/12,age*250,held,i/5,unit*2000,known]
    if extra:
        x += [np.diff(u,prepend=u[:,:1],axis=1)*5,np.diff(i,prepend=i[:,:1],axis=1)/2]
    return np.stack(x,axis=-1).reshape(len(u),24,-1).astype(np.float32)


def prepare(folder):
    from p15_data import config
    manifest = config("train")
    assert manifest["root"] == 15121901 and manifest["parents"] == 1024
    samples, targets, hashes = [], [], []
    for j in range(0,1024,8):
        path = folder/f"part_{j:04d}.npz"
        receipt = json.loads(path.with_suffix(".done").read_text())
        assert receipt == dict(config=manifest,first=j,sha=hash_file(path),exit=0)
        with np.load(path, allow_pickle=False) as f:
            samples.append(f["rx"])
            targets.append(labels(f["params_y"]))
        hashes.append(receipt["sha"])
    DIR.mkdir(parents=True,exist_ok=True)
    dest = DIR/"train.npz"
    np.savez(dest,rx=np.concatenate(samples),y=np.concatenate(targets))
    dest.with_suffix(".json").write_text(json.dumps(dict(config=manifest,hashes=hashes,
                                                    code=hash_file(Path(__file__)),sha=hash_file(dest))))
    print("PASS training receipts",len(hashes))


def net(kind, channels):
    import torch
    import torch.nn as nn

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(channels,48)
            self.pos = nn.Parameter(torch.randn(1,24,48)*.02)
            if kind == "transformer":
                self.body = nn.TransformerEncoderLayer(48,4,96,dropout=0.,batch_first=True)
            elif kind == "gru":
                self.body = nn.GRU(48,48,batch_first=True)
            else:
                self.body = nn.Sequential(nn.Conv1d(48,48,3,padding=1),nn.GELU(),
                                          nn.Conv1d(48,48,3,padding=1),nn.GELU())
            self.head = nn.Sequential(nn.LayerNorm(96),nn.Linear(96,13))

        def forward(self, x):
            h = self.input(x)+self.pos
            if kind == "transformer":
                h = self.body(h)
            elif kind == "gru":
                h = self.body(h)[0]
            else:
                h = self.body(h.transpose(1,2)).transpose(1,2)
            return self.head(torch.cat([h.mean(1),h[:,-1]],1))
    return Decoder()


def fit(kind):
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(1)
    start = monotonic()
    path = DIR/"train.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["code"]==hash_file(Path(__file__)) and meta["sha"]==hash_file(path)
    with np.load(path,allow_pickle=False) as f:
        x = features(f["rx"],kind=="cnn_diff")
        y = f["y"]
    assert len(x)==len(y)==8192
    mu,sd = x.mean((0,1)),x.std((0,1)).clip(.01)
    x = (x-mu)/sd
    for seed in SEEDS[:1] if kind=="ridge" else SEEDS:
        file = DIR/f"{kind}_{seed}.npz"
        if file.with_suffix(".json").exists():
            check(file)
            continue
        if kind=="ridge":
            X = x.reshape(8192,24,10,-1).mean(2).reshape(8192,-1).astype(float)
            Y = np.concatenate([np.eye(len(q))[y[:,i]] for i,q in enumerate(LEVELS)],1)
            bias = Y.mean(0)
            coef = np.linalg.solve(X.T@X + 100*np.eye(X.shape[1]),X.T@(Y-bias))
            weights = dict(coef=coef,bias=bias)
        else:
            torch.manual_seed(seed)
            model = net(kind,x.shape[-1])
            opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
            rx, truth = torch.from_numpy(x),torch.tensor(y,dtype=torch.long)
            stream = torch.Generator().manual_seed(seed)
            for epoch in range(12):
                for idx in torch.randperm(len(y),generator=stream).split(128):
                    logits = model(rx[idx])
                    loss = sum(F.cross_entropy(logit,truth[idx,k])
                               for k,logit in enumerate(logits.split((4,3,3,3),1)))
                    assert torch.isfinite(loss)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                    opt.step()
            weights = {k:v.detach().numpy() for k,v in model.state_dict().items()}
        np.savez(file,mu=mu,sd=sd,**weights)
        info = dict(kind=kind,seed=seed,source=hash_file(path.with_suffix(".json")),
                    parameters=sum(a.size for a in weights.values()),sha=hash_file(file),
                    code=hash_file(Path(__file__)))
        file.with_suffix(".json").write_text(json.dumps(info))
        print(kind,seed,info["parameters"],round(monotonic()-start,2),flush=True)


def check(file):
    info = json.loads(file.with_suffix(".json").read_text())
    assert info["source"]==hash_file(DIR/"train.json") and info["sha"]==hash_file(file)
    assert info["code"]==hash_file(Path(__file__))
    return info


def freeze():
    files = [DIR/f"{k}_{s}.npz" for k in TASKS for s in (SEEDS[:1] if k=="ridge" else SEEDS)]
    obj = dict(training_root=15121901,parents=1024,hardware=False,weights=[check(f) for f in files],
               test={k:list(PANELS[k]) for k in TEST},epochs=12,batch=128)
    path = DIR/"lock.json"
    if path.exists():
        assert json.loads(path.read_text())==obj
    else:
        path.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
    print("frozen",hash_file(path))
    return files


def infer():
    import torch
    from p17_drive import build, sample
    torch.set_num_threads(1)
    files = freeze()
    e = build()
    result = {}
    for panel in TEST:
        parts = [sample(panel,i) for i in range(0,256,8)]
        rx = np.concatenate([v[0]["rx"] for v in parts]).astype(np.float32)
        result[panel+"_inputs"] = np.array([v[4] for v in parts])
        decisions = []
        with torch.inference_mode():
            for file in files:
                kind = check(file)["kind"]
                rx0 = features(rx,kind=="cnn_diff")
                with np.load(file,allow_pickle=False) as f:
                    x = (rx0-f["mu"])/f["sd"]
                    if kind=="ridge":
                        logits = x.reshape(len(x),24,10,-1).mean(2).reshape(len(x),-1).astype(float)@f["coef"]+f["bias"]
                    else:
                        model = net(kind,x.shape[-1])
                        model.load_state_dict({k:torch.tensor(f[k]) for k in model.state_dict()})
                        model.eval()
                        logits = torch.cat([model(z) for z in torch.from_numpy(x).split(128)]).numpy()
                assert np.isfinite(logits).all()
                decisions.append(np.stack([a.argmax(1) for a in np.split(logits,[4,7,10],axis=1)],1))
        truth = labels(np.concatenate([v[0]["params"] for v in parts]))
        result[panel+"_hit"] = np.stack(decisions,axis=1)==truth[:,None]
        print(panel,"PASS",flush=True)
    dest = OUT/"p17_readout.npz"
    np.savez_compressed(dest,**result)
    meta = json.loads((DIR/"lock.json").read_text())
    meta.update(sha=hash_file(dest),lock=hash_file(DIR/"lock.json"))
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("prepare","freeze","infer",*TASKS))
    parser.add_argument("--train",type=Path,default=ROOT/"local/p15/data/train")
    args = parser.parse_args()
    if args.mode=="prepare":
        prepare(args.train)
    elif args.mode=="freeze":
        freeze()
    elif args.mode=="infer":
        infer()
    else:
        fit(args.mode)
