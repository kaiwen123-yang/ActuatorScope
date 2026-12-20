"""Offline 10-frame causal forecasts. No CAN interface and no future recorded targets."""
import argparse
import json
from pathlib import Path
import numpy as np

from tools.bench.p24_repeats import read, save
from tools.bench.p23_signal import position

WAVES = ("chirp","multisine")
MODELS = ("hold","command","delay","fir","fir_hold","q","qv","qi","qvi","qvi_hold","nonlinear","state_add","state_interaction")
DT = .020
H = 10
L = 12
FINGERPRINT = "44eb4c6668810f22dc025b1e53f23923bc25492758afa5bc6443867658b7357f"


def features(kind, stamp, request, q, v, i):
    """request[-1] is the current target. q[-1] is the preceding observation."""
    assert kind in WAVES and len(q)==len(v)==len(i)==L and len(request)==L+1
    # Only a nominal future schedule. Do not call this function with later host times.
    nominal = [position(kind,stamp+j*DT) for j in range(1,H)]
    return np.array([*request,*nominal]), np.array([q,v,i])


def build(events, kind, repeat):
    group = [r for r in events if r["kind"]==kind and int(r["repetition"])==repeat and
             r["phase"] in ("target_request","response")]
    tx,rx = group[::2], group[1::2]
    assert len(tx)==len(rx) and all(a["phase"]=="target_request" and b["phase"]=="response"
                                    and a["index"]==b["index"] for a,b in zip(tx,rx))
    stamp = np.array([float(r["from_req_s"]) for r in tx])
    at = np.array([float(r["from_req_s"]) for r in rx])
    u = np.array([float(r["target_deg"]) for r in tx])
    y = np.array([[float(r[k]) for k in ("raw_deg","speed_erpm","iq_A")] for r in rx])
    assert np.all(at>stamp) and np.all(stamp[1:]>at[:-1])
    # Disjoint ten-response target windows. Separate history is allowed to overlap previous targets.
    slots = np.arange(100,2600 if kind=="chirp" else 1600,H)
    assert len(slots)==(250 if kind=="chirp" else 150)
    items = [features(kind,stamp[j],u[j-L:j+1],*y[j-L:j].T) for j in slots]
    label = np.stack([y[j:j+H] for j in slots])
    elapsed = 1000*(at[slots+H-1]-stamp[slots])
    assert 190 < elapsed.min() and elapsed.max()<210
    return dict(u=np.stack([a for a,b in items]), hist=np.stack([b for a,b in items]),y=label,
                elapsed=elapsed)


def subset(items):
    return {k:np.concatenate([x[k] for x in items]) for k in items[0]}


def design(view, version):
    u, hist = view["u"].copy(), view["hist"]
    assert set(view)=={"u","hist"}
    if version.endswith("_hold"):
        u[:,L+1:] = u[:,L:L+1]
    q, v, i = hist.transpose(1,0,2)
    past = [(q-u[:,:L])/.1, v/10, i/.01]
    dx = np.diff(u,axis=1)/.1
    out = []
    for j in range(H):
        # A single finite impulse response shared over all ten horizons.
        # Later nominal commands never influence an earlier forecast.
        block = dx[:,j:j+L]
        parts = [block]
        if version.startswith("state_"):
            # Shared state for all nominal candidate waveforms. Bounded recent evidence.
            state = np.column_stack([np.tanh(z[:,-3:].mean(1)/s)
                                     for z,s in zip(past,(1.,2.,10.))])
            parts.append(state)
            if version=="state_interaction":
                parts.append((state[:,:,None]*block[:,None,:]).reshape(len(u),-1))
        if version=="nonlinear":
            parts += [np.tanh(5*block), np.abs(block)]
        if version.startswith("q") or version=="nonlinear":
            use = [0]
            if "v" in version or version=="nonlinear":
                use.append(1)
            if "i" in version or version=="nonlinear":
                use.append(2)
            basis = np.column_stack([past[k] for k in use])
            h = np.eye(H)[j]
            parts.append((basis[:,:,None]*h).reshape(len(u),-1))
        out.append(np.column_stack(parts))
    return np.stack(out,axis=1),u[:,L:]


def observed(x):
    return {k:x[k] for k in ("u","hist")}


def estimate(train, query, version):
    """Train on one set of complete runs. Query has no future measurements."""
    assert set(query)=={"u","hist"}
    u = query["u"]
    y = train["y"]
    if version=="hold":
        return np.repeat(query["hist"][:,:,-1][:,None],H,axis=1),-1
    if version in ("command","delay"):
        lags = range(7) if version=="delay" else [0]
        fit = [np.mean((train["u"][:,L-j:L-j+H]-y[...,0])**2) for j in lags]
        k = int(np.argmin(fit))
        z = np.zeros((len(u),H,3))
        z[...,0] = u[:,L-k:L-k+H]
        return z,k
    x,anchor = design(observed(train),version)
    b,ref = design(query,version)
    z = y.copy()
    z[...,0] -= anchor
    x = x.reshape(-1,x.shape[-1])
    x = np.column_stack([np.ones(len(x)),x])
    penalty = np.eye(x.shape[1])*.001*len(x)
    penalty[0,0] = 0.
    beta = np.linalg.solve(x.T@x+penalty,x.T@z.reshape(-1,3))
    pred = b@beta[1:]+beta[0]
    pred[...,0] += ref
    return pred,-1


def score(train,test,transfer,kind,rep):
    q = observed(test)
    for name in MODELS:
        z,k = estimate(train,q,name)
        err = z-test["y"]
        e = np.sqrt(np.mean(err**2,axis=(0,1)))
        w = np.sqrt(np.mean(err[...,0]**2,axis=1))
        # Command-only references have no implied speed or current prediction.
        yield dict(transfer=transfer,test=kind,run=rep,model=name,n=len(z),
                   train_windows=len(train["u"]),lag_slots=k if k>=0 else "",
                   q_deg=e[0],q_mrad=np.deg2rad(e[0])*1000,last_q_deg=np.sqrt(np.mean(err[:,-1,0]**2)),
                   p95_window_deg=np.quantile(w,.95),v_erpm=e[1] if k<0 else "",
                   iq_A=e[2] if k<0 else "",min_ms=test["elapsed"].min(),max_ms=test["elapsed"].max())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    meta = json.loads((a.folder/"audit.json").read_text())
    assert meta["sha256"]["log"]==FINGERPRINT and meta["completed"]==7
    items = read(a.folder/"events.csv")
    assert len(items)==meta["matched"]==27610
    data = {(kind,j):build(items,kind,j) for kind in WAVES for j in (1,2,3)}
    rows = []
    for k,kind in enumerate(WAVES):
        other = WAVES[1-k]
        for mode in ("same","cross","both"):
            waves = {"same":[kind], "cross":[other], "both":list(WAVES)}[mode]
            train = subset([data[g,j] for g in waves for j in (1,2)])
            # Use test run three only. Both families of the first two runs happened earlier.
            test = data[kind,3]
            rows.extend(score(train,test,mode,kind,3))
        # Exploratory paired leave-run-out checks, including later training data when noted.
        for j in (1,2,3):
            train = subset([data[other,i] for i in (1,2,3) if i!=j])
            rows.extend(score(train,data[kind,j],"cross_loro",kind,j))
    assert len(rows)==12*len(MODELS)
    if a.out.exists():
        raise FileExistsError(a.out)
    save(a.out,rows)
    print("PASS six wave records, 1200 non-overlapping ten-frame targets,", len(rows),"scores")


if __name__=="__main__":
    main()
