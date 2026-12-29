"""Nonlinear evaluation of trained observer alternatives, carried out after coefficient lock."""
import json
from dx_bench import *
from dx_online import *
CHUNK=4
def methods():
    from dx_small import PROFILES,SEEDS2,LOW,LOWSEED
    for k in PROFILES:
        for s in SEEDS2:yield "dxneural",k,s
    for k in LOW:
        for s in LOWSEED:yield "dxsmall",k,s

def get_net(q,k,s):
    from dx_small import load_update,LocalUpdate,torch
    path=verify(DIR/q/f"net_{k}_{s}")
    if q=="dxneural":return load_update(path,k)
    net=LocalUpdate(k)
    net.load_state_dict(torch.load(path/"observer.pt",map_location="cpu",weights_only=True))
    return net.eval()

def lock(out):
    from dx_small import coordinates,setup,torch,tens
    setup(0)
    u=coordinates("check")
    x=tens(u,"cpu")
    modes=np.concatenate([np.load(verify(DIR/"dxobs"/g)/"history.npz")["mode"]for g in groups("check")])
    z=u["z"]
    snap=z.copy()
    snap[:,25:31]=np.rint(z[:,25:31]*2.)*.5
    coeffs={"online":z,"integer":snap}
    with torch.inference_mode():
        for q,k,s in methods():
            net=get_net(q,k,s)
            value,score0=net(x)
            coef=value.numpy().astype("d")
            assert np.isfinite(coef).all() and np.max(abs(coef))<=1.
            coeffs[f"{k}_{s}"]=coef
    assert len(modes)==FAM*SHIFT
    v=np.stack(list(coeffs.values()),axis=1)
    # Equal input packets must give equal estimates irrespective of future intervention.
    np.testing.assert_allclose(v[3::7],v[6::7],atol=1.e-6,rtol=0.)
    save(out/"locked.npz",theta=v,mode=modes)
    result(dict(denominator=SHIFT,rows=len(z),methods=list(coeffs),model_count=len(coeffs),labels_open=False))

def execute(first,out):
    folder=dep("lock")
    with np.load(folder/"locked.npz")as v:
        firstrow=first*FAM;lastrow=(first+CHUNK)*FAM
        z=v["theta"][firstrow:lastrow];mode=v["mode"][firstrow:lastrow]
    raw=subset(part(first,CHUNK))
    a=[];start=time.monotonic()
    for i in range(len(z)):
        x={k:b[i]for k,b in raw.items()}
        preds=[]
        for t in z[i]:
            yh,uh=operational(x,t,int(mode[i]))
            assert np.all(abs(np.diff(uh,axis=1))<=.02500001)
            preds.append(yh)
        a.append(np.stack(preds))
        plant.robot.cache_clear()
        if i%7==6:print(first+i//7,len(a),round(time.monotonic()-start,1),flush=True)
    ys=np.stack(a,axis=1)
    # The simulator predictions above consumed no future label or program ID.
    y=part(first,CHUNK,"labels",("Y",))["Y"]
    scores=np.stack([score(v,y)for v in ys])
    save(out/"errors.npz",scores=scores)
    result(dict(first=first,parents=CHUNK,trajectories=8*len(ys)*len(y),seconds=time.monotonic()-start))

def plan():
    from dx_small import LOWFILE
    for a in ("dxneural","dxsmall","dxevidence","dxobs","dxdata"):verify_graph(a,True)
    inputs=LOWFILE+BENCH+("mx_dxneural.py","mx_dxsmall.py",DIR/"dxneural/summary/done.json",
                  DIR/"dxsmall/summary/done.json")
    jobs={"lock":Task("mx_dxpost.py",("lock",),files=inputs)}
    for i in range(0,SHIFT,CHUNK):jobs[f"p{i}"]=Task("mx_dxpost.py",(i,),("lock",))
    jobs["summary"]=Task("mx_dxpost.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1]
    out=Path(os.environ["MX_OUT"])
    if arg=="lock":lock(out)
    elif arg=="summary":
        k=json.loads((dep("lock")/"result.json").read_text())["methods"]
        data=np.concatenate([np.load(dep(f"p{i}")/"errors.npz")["scores"]for i in range(0,SHIFT,CHUNK)],1)
        assert data.shape==(len(k),SHIFT,FAM,len(QUESTIONS),3,len(VARS))and np.isfinite(data).all()
        save(out/"errors.npz",scores=data)
        result(dict(methods=k,parents=SHIFT,forecasts=len(k)*SHIFT*FAM*8,prelocked=True))
    else:execute(int(arg),out)
