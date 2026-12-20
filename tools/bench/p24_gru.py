"""Small CPU GRU and a delayed second-order position response. No hardware or network."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from scipy.linalg import expm
from scipy.special import expit

from tools.bench.p24_repeats import read,save
from tools.bench.p24_wave import build,observed,subset,FINGERPRINT,WAVES,L,H,DT

SEEDS = (5101,5102,5103)
STEPS = 256
WIDTH = 24
MODES = ("cmd","full","hold_plan")
SCALE = np.array([.1,20.,.1])


def design(query,mode):
    assert set(query)=={"hist","u"} and mode in MODES
    u = query["u"].copy()
    if mode=="hold_plan":
        u[:,L+1:] = u[:,L:L+1]
    x = np.zeros((len(u),L+H,6))
    x[:,:,0] = (u-31.5)/2.
    x[:,1:,1] = np.diff(u,axis=1)/.1
    x[:,:L,2] = 1.
    if mode!="cmd":
        x[:,:L,3:] = query["hist"].transpose(0,2,1)/SCALE
        x[:,:L,3] -= u[:,:L]/SCALE[0]
    return x,u[:,L:]


def init(seed,width=WIDTH):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(6,3*width))/np.sqrt(6+width),
            rng.normal(size=(width,3*width))/np.sqrt(width),
            np.zeros(3*width),rng.normal(size=(width,3))/np.sqrt(width),np.zeros(3)]


def forward(p,x):
    W,U,b,V,c = p
    h = np.zeros((len(x),len(U)))
    xs = x@W+b
    cache = []
    for a in xs.transpose(1,0,2):
        g = h@U
        d = len(U)
        sigmoid = expit(a[:,:2*d]+g[:,:2*d])
        r,z = sigmoid[:,:d],sigmoid[:,d:]
        v = g[:,2*d:]
        n = np.tanh(a[:,2*d:]+r*v)
        next_h = z*h+(1.-z)*n
        cache.append((h,r,z,v,n,next_h))
        h = next_h
    states = np.stack([entry[-1] for entry in cache[-H:]],axis=1)
    return states@V+c,(states,cache)


def gradient(p,x,y):
    W,U,b,V,c = p
    pred,(states,cache) = forward(p,x)
    error = pred-y
    dout = 2*error/error.size
    dV = states.reshape(-1,len(U)).T@dout.reshape(-1,3)
    dc = dout.sum((0,1))
    dh = np.zeros_like(cache[0][0])
    dU = np.zeros_like(U)
    dW = np.zeros_like(W)
    db = np.zeros_like(b)
    for j in reversed(range(L+H)):
        prev,r,z,v,n,current = cache[j]
        if j>=L:
            dh = dh+dout[:,j-L]@V.T
        da = dh*(1.-z)*(1.-n*n)
        dr = da*v*r*(1.-r)
        dz = dh*(prev-n)*z*(1.-z)
        pre = np.concatenate([dr,dz,da],axis=1)
        rec = np.concatenate([dr,dz,da*r],axis=1)
        dW += x[:,j].T@pre
        dU += prev.T@rec
        db += pre.sum(0)
        dh = dh*z+rec@U.T
    return float((error**2).mean()),[dW,dU,db,dV,dc]


def fit(train,mode,seed):
    x,ref = design(observed(train),mode)
    target = train["y"].copy()
    target[:,:,0] -= ref
    target /= SCALE
    p = init(seed)
    m,v = [[np.zeros_like(a) for a in p] for _ in range(2)]
    rng = np.random.default_rng(seed+24)
    for step in range(1,STEPS+1):
        use = rng.choice(len(x),64,replace=False)
        loss,g = gradient(p,x[use],target[use])
        assert np.isfinite(loss)
        for i,deriv in enumerate(g):
            m[i] = .9*m[i]+.1*deriv
            v[i] = .999*v[i]+.001*deriv**2
            p[i] -= .003*(m[i]/(1.-.9**step))/(np.sqrt(v[i]/(1.-.999**step))+1.e-8)
    return p


def forecast(p,query,mode):
    x,ref = design(query,mode)
    y = forward(p,x)[0]*SCALE
    y[:,:,0] += ref
    return y


def linear(u,freq,damp,delay):
    # Continuous unity-gain second order, exact zero-order hold. Warm up on the 12 past inputs.
    w = 2*np.pi*freq
    a = expm(np.array([[0.,1.],[-w*w,-2*damp*w]])*DT)
    b = np.array([1.,0.])-a[:,0]
    x = np.column_stack([u[:,0],np.zeros(len(u))])
    out = []
    for t in range(L+H):
        x = x@a.T+u[:,max(0,t-delay),None]*b
        if t>=L:
            out.append(x[:,0])
    return np.stack(out,axis=1)


def physical(train,q):
    def cost(cfg):
        return np.mean((linear(train["u"],*cfg)-train["y"][:,:,0])**2)
    cfg = min(((f,z,d) for f in (1,1.5,2,3,4,6,8,12,18) for z in (.55,.8,1.,1.4)
               for d in range(7)),key=cost)
    return cfg,linear(q["u"],*cfg)


def run(args):
    kind,split,train,test,seed = args
    out = []
    query = observed(test)
    if seed==0:
        c,pred = physical(train,query)
        err = pred-test["y"][:,:,0]
        out.append(dict(test=kind,split=split,mode="second_order",seed=seed,n=len(err),
                        q_deg=np.sqrt(np.mean(err**2)),v_erpm="",iq_A="",
                        final_q_deg=np.sqrt(np.mean(err[:,-1]**2)),freq=c[0],damping=c[1],lag=c[2]))
    else:
        for mode in MODES:
            p = fit(train,mode,seed)
            pred = forecast(p,query,mode)
            err = pred-test["y"]
            a,b,c = np.sqrt(np.mean(err**2,axis=(0,1)))
            out.append(dict(test=kind,split=split,mode=mode,seed=seed,n=len(err),
                            q_deg=a,v_erpm=b,iq_A=c,final_q_deg=np.sqrt(np.mean(err[:,-1,0]**2)),
                            freq="",damping="",lag=""))
    return out


def check():
    rng = np.random.default_rng(181)
    x,y = rng.normal(size=(4,L+H,6)),rng.normal(size=(4,H,3))
    p = init(5,4)
    _,g = gradient(p,x,y)
    for w,d in zip(p,g):
        for j in range(w.size):
            base = w.flat[j]
            w.flat[j] = base+1.e-5
            high = ((forward(p,x)[0]-y)**2).mean()
            w.flat[j] = base-1.e-5
            low = ((forward(p,x)[0]-y)**2).mean()
            w.flat[j] = base
            np.testing.assert_allclose(d.flat[j],(high-low)/2.e-5,atol=1.e-8,rtol=1.e-5)
    q = dict(hist=rng.normal(size=(3,3,L)),u=rng.normal(size=(3,L+H)))
    bad = {k:v.copy() for k,v in q.items()}
    bad["u"][:,L+5:]+=5.
    for mode in MODES:
        a,b = [forecast(p,r,mode) for r in (q,bad)]
        k = H if mode=="hold_plan" else 5
        np.testing.assert_array_equal(a[:,:k],b[:,:k])
    np.testing.assert_allclose(linear(np.ones((4,L+H)),3.,.8,2),1.)
    print("PASS all",sum(w.size for w in p),"derivatives, causal prefix and steady state",flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("band",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=4)
    args = cli.parse_args()
    check()
    assert not args.out.exists()
    meta = json.loads((args.band/"audit.json").read_text())
    assert meta["sha256"]["log"]==FINGERPRINT and meta["matched"]==27610
    events = read(args.band/"events.csv")
    runs = {(g,i):build(events,g,i) for g in WAVES for i in (1,2,3)}
    tasks = [(kind,split,subset([runs[source,j] for j in (1,2)]),runs[kind,3],seed)
             for k,kind in enumerate(WAVES) for split,source in (("same",kind),("cross",WAVES[1-k]))
             for seed in (0,*SEEDS)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = [r for batch in pool.map(run,tasks) for r in batch]
    assert len(rows)==40
    save(args.out,rows)
    print("PASS",len(rows),"scores, 36 GRU fits, 4 second-order selections",flush=True)


if __name__=="__main__":
    main()
