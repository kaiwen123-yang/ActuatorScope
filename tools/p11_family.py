"""P11D development-only synthetic servo families. 1 ms clock. No hardware API."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "local/p11/family"
SRC = Path(__file__).with_name("p11_step.cpp")
P0 = np.array([28., .65, 85., 2.835, .006, 210., .0006, 1., 1., 0., 1.,
               1e4, 1e8, 0., 0., 1.])
NAMES = ("train", "validation", "calibration")
BOUNDS = (0, 512, 640, 768)
H = 240
_LIB = None


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def library():
    global _LIB
    if _LIB is None:
        WORK.mkdir(parents=True, exist_ok=True)
        name = WORK / ("servo_" + digest(SRC)[:16] + ".so")
        if not name.exists():
            tmp = name.with_suffix(f".{os.getpid()}.so")
            subprocess.run(["g++", "-std=c++17", "-fopenmp", "-O3", "-fPIC", "-shared",
                            "-ffp-contract=off", str(SRC), "-o", str(tmp)], check=True)
            tmp.replace(name)
        _LIB = ct.CDLL(str(name)).rollout
        _LIB.argtypes = [ct.c_int]*4 + [ct.c_void_p]*7
        _LIB.restype = None
    return _LIB


def simulate(init, params, plan, gains=None, trace=False):
    n, b, ticks = plan.shape
    if gains is None:
        gains = np.zeros((n, b))
    assert init.shape == (n, 19) and params.shape == (n, 16) and gains.shape == (n, b)
    assert ((params[:, 7] >= 1) & (params[:, 7] <= 4)).all()
    assert not ((params[:, 8] == 2) & (params[:, 9] == 1)).any(), "reserved firmware"
    x = [np.ascontiguousarray(v, np.float64) for v in (init, params, plan, gains)]
    assert all(np.isfinite(v).all() for v in x)
    y = np.empty(plan.shape)
    end = np.empty((n, b, 19))
    r = np.empty((*plan.shape, 9)) if trace else None
    jobs = min(7, max(1, int(os.environ.get("AS_THREADS", 3))))
    library()(n, ticks, b, jobs, *(a.ctypes.data for a in x),
              None if r is None else r.ctypes.data, end.ctypes.data, y.ctypes.data)
    if not np.isfinite(end).all() or not np.isfinite(y).all():
        raise FloatingPointError("divergent branch")
    return y, end, r


def start(u):
    s = np.zeros((len(u), 19))
    s[:, [0, 2, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18]] = u[:, :1]
    return s


def design(pid):
    if not 0 <= pid < 768:
        raise ValueError("development only")
    g = np.random.default_rng([111216, pid])
    task = 1 + pid % 4
    test = pid >= 512
    q0 = g.uniform(-.025, .025)
    sign = g.choice([-1, 1])
    depth = g.uniform(.04, .29)
    turn = int(g.integers(68, 108) if not test else g.integers(110, 149))
    amp = sign*g.uniform(.035, .115)
    t = np.arange(201)
    ref = q0+amp*np.sin(np.pi*t/200) if task == 4 else (
        q0+amp*np.sin(.5*np.pi*np.minimum(t/turn, 1+(t-turn).clip(0)/(200-turn)))**2)
    if task == 1:
        ref = q0+amp*(1-np.cos(np.pi*np.minimum(t/turn, 1)))/2
    hist = np.full((2, H), q0)
    if test:
        hist += g.uniform(-.06,.06)*np.sin(np.arange(H)*2*np.pi/167)*np.clip((H-np.arange(H))/90,0,1)
    # Different early timing at identical peak and energy. Shared recent tail.
    length = int(g.integers(23, 52))
    gap = int(g.choice([12, 24, 54, 85]))
    start_k = H-length-gap
    v = np.arange(1, length+1)/(length+1)
    pulse = np.minimum(v/.27, (1-v)/.73)
    pulse = pulse**2*(3-2*pulse)
    hist[:, start_k:H-gap] -= sign*depth*np.stack([pulse, pulse[::-1]])
    if task == 3:
        span = int(g.choice([0, 13, 29, 51]))
        if span:
            end = H-int(g.choice([0, 3, 12]))
            hist[:, end-span:end] -= sign*depth
    if task == 4:
        hist[:, -200:] += ref[:-1]-q0
    params = np.broadcast_to(P0, (4, 16)).copy()
    params[:, :4] *= g.uniform(.6, 1.4, (4, 4))
    params[:, 4] *= g.uniform(.55, 1.45)
    params[:, 5] = g.uniform(110, 320, 4)
    params[:, 6] *= g.uniform(0, 3, 4)
    params[:, 7] = g.permutation([1, 2, 3, 4])
    params[:, 8] = [0, 1, 2, 1]
    params[:, 9] = [0, g.choice([0, 1]), g.choice([0, 2, 3]), g.choice([2, 3])]
    params[:, 10] = g.choice([1., .45, .22], 4)
    params[:, 11] = g.choice([5., 12., 1e4], 4)
    params[:, 12] = g.choice([1250., 5000., 1e8], 4)
    params[:, 13] = g.uniform(-.3, .3, 4)
    params[:, 14] = g.uniform(0., .06, 4)
    params[:, 15] = g.uniform(.6, 1.4, 4)
    quant = np.repeat(g.choice([.0001, .0005], 4), 2)
    known = np.repeat(g.integers(2, size=4), 2)
    return (np.tile(hist, (4, 1)), np.repeat(params, 2, 0), ref, quant, known,
            g.uniform(.022, .065), g.integers(3))


def receive(tr, u, quant, known, rng):
    # Common packet and noise streams inside each paired contrast.
    n, h = u.shape
    age = np.repeat(rng.integers(1, 4, size=(n//2, h)), 2, 0)
    arrival = np.arange(h) - age
    source = np.maximum.accumulate(arrival, axis=1)
    source = np.maximum(source, 0)
    repeat = np.diff(source, axis=1, prepend=-1) == 0
    raw = tr[:, :, :2]
    scale = np.stack([quant, quant*100], -1)[:, None, :]
    val = np.rint(raw/scale + np.repeat(rng.normal(0,.15,(n//2,h,2)),2,0))*scale
    a, i = val[np.arange(n)[:, None], source].transpose(2,0,1)
    # First slot is unavailable. A held value is context, never fresh evidence.
    a[:, :3] = u[:, :1]
    i[:, :3] = 0
    repeat[:, :3] = True
    vel = np.diff(a, axis=-1, prepend=a[:, :1])*1000
    age = np.where(known[:, None], np.arange(h)-source, 2.)
    return np.stack([u, a, vel, .001*age, repeat, i, np.broadcast_to(quant[:,None],u.shape),
                     np.broadcast_to(known[:,None],u.shape)], axis=-1)


def menus(ref, task, rx, scale, rotation):
    # Future reference at k is available. The scored state is paired with r[k+1].
    t = np.arange(200)
    hold = t//17*17
    cmd = np.tile(ref[hold], (8, 7, 1))
    gains = np.zeros((8, 7))
    if task == 1:
        gains[:] = [0., .2, .4, .6, .85, 1.1, 1.4]
    else:
        prev = np.clip(ref[hold]-rx[:, -200:, 1][:, hold], -.09, .09)
        for j in range(3):
            ix = (j+rotation)%3
            begin = [0, 51, 102][ix]
            k = (t-begin)//17
            env = np.where((k>=0)&(k<=2), 1-.5*abs(k-1), 0)
            if task == 4:
                correction = .8*prev*env
            else:
                correction = scale*env
            cmd[:, 1+2*j] += correction
            cmd[:, 2+2*j] -= correction
    return cmd, gains


def batch(ids):
    rows = []
    for pid in ids:
        u, params, r, quant, known, scale, rotation = design(int(pid))
        rows.append((u, params, r, quant, known, scale, rotation))
    u, params, ref, quant, known, scale, rotation = map(np.stack, zip(*rows))
    n = len(ids)*8
    u, params = u.reshape(n,H), params.reshape(n,16)
    _, cut, pre = simulate(start(u), params, u[:, None], trace=True)
    pre, cut = pre[:,0], cut[:,0]
    rngs = [np.random.default_rng([111216, int(pid), 1]) for pid in ids]
    histories, plans, gain = [], [], []
    for k, pid in enumerate(ids):
        block = slice(k*8, k*8+8)
        rx = receive(pre[block],u[block],quant[k],known[k],rngs[k])
        m, f = menus(ref[k], 1+pid%4, rx, scale[k], rotation[k])
        histories.append(rx)
        plans.append(m)
        gain.append(f)
    rx, plan, gain = map(np.concatenate, (histories, plans, gain))
    assert np.array_equal(cut[:, 11:15], u[:, -4:][:, ::-1])
    y, end, _ = simulate(cut, params, plan, gain)
    # Full-history rerun is deterministic. Exact fork copies all state.
    np.testing.assert_array_equal(simulate(cut,params,plan[:,::-1],gain[:,::-1])[0][:,::-1],y)
    changed = (plan != plan[:, :1]) | (gain != gain[:, :1])[:,:,None]
    first = np.where(changed.any(-1), changed.argmax(-1), 200)
    prefix = np.arange(200) < (first+params[:,7,None])[:,:,None]
    assert np.all((y==y[:,:1]) | ~prefix)
    r = np.repeat(ref[:,1:], 8, 0)
    # Independent A/A readouts on the same physical trace, not device resets.
    aa = []
    for k, g in enumerate(rngs):
        b = slice(8*k, 8*k+8)
        xi = y[b,0]
        dt = g.uniform(-.35, .35, (2,8,1))
        noisy = xi + dt*np.gradient(xi, axis=1) + g.normal(0,.00008,(2,8,200))
        unit = quant[k][:,None]
        aa.append(np.diff(rms(np.rint(noisy/unit)*unit-r[b]),axis=0)[0])
    clip = np.abs(pre[:,:,3])>pre[:,:,4]
    assert np.isfinite(y).all() and np.abs(y).max()<2
    return dict(parent=np.repeat(ids,8), rx=rx, plan=plan, gain=gain, ref=r,
                labels=y, aa=np.concatenate(aa), params=params, cut=cut, clip=clip)


def rms(x):
    return 1000*np.sqrt(np.mean(x**2, axis=-1))


def create(small):
    WORK.mkdir(exist_ok=True, parents=True)
    for name, a, b in ([("pilot",0,32)] if small else zip(NAMES, BOUNDS, BOUNDS[1:])):
        out = WORK / (name+".npz")
        tag = out.with_suffix(".done")
        sig = [digest(Path(__file__)),digest(SRC),a,b,np.__version__]
        if tag.exists():
            m = json.loads(tag.read_text())
            if m["signature"] != sig or m["output_sha256"] != digest(out):
                raise ValueError("changed inputs or damaged cache, use a separate working copy")
            print("reused",name,m["output_sha256"])
            continue
        d = batch(np.arange(a,b))
        with out.with_suffix(".part").open("wb") as f:
            np.savez(f, **d)
        out.with_suffix(".part").replace(out)
        tag.write_text(json.dumps(dict(signature=sig, output_sha256=digest(out),
                                       parents=b-a, hardware=False)))
        print(name,b-a,"parents",len(d["labels"])*7,"targets",digest(out),flush=True)


def load(name, private=False):
    p = WORK / (name+".npz")
    tag = json.loads(p.with_suffix(".done").read_text())
    assert tag["output_sha256"] == digest(p)
    assert tag["signature"][:2] == [digest(Path(__file__)), digest(SRC)]
    with np.load(p, allow_pickle=False) as f:
        return {k:f[k] for k in f.files if private or k in ("rx","plan","gain","ref")}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pilot", action="store_true")
    create(cli.parse_args().pilot)
