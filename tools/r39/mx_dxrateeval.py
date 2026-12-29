"""Full nonlinear rollout after all posterior decisions have been sealed, no teacher outputs at test time."""
import json
from dx_ratemetrics import *
SZ=4

def prior_lock(out):
    from dx_learnrate import KIN,RSEEDS,from_rows,setup,torch,load_model
    setup(0)
    groups=keys_shape("check")
    heads=[dict(np.load(verify(DIR/"dxmixture"/k,False)/"input.npz"))for k in groups]
    v={k:np.concatenate([g[k]for g in heads])for k in ("z","mode","hard_z","hard_mode")}
    n=len(v["mode"]);row=np.arange(n)
    x=from_rows("check",device="cpu",train=False)
    modes=[np.zeros(n,dtype=int),v["mode"],v["hard_mode"]]
    weights=[v["z"][:,0],v["z"][row,modes[1]],v["hard_z"][row,modes[2]]]
    order=["memory","smooth","hard"]
    with torch.inference_mode():
        for k in KIN:
            for seed in RSEEDS:
                net=load_model(k,seed)
                z,l,_=net(x)
                m=l.argmax(1).cpu().numpy()
                modes.append(m)
                weights.append(z.cpu().numpy()[row,m].astype(float))
                order.append(f"{k}_{seed}")
    m=np.stack(modes,axis=1)
    z=np.stack(weights,axis=1)
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(m[::5],m[4::5])
    np.testing.assert_allclose(z[::5],z[4::5],rtol=0.,atol=2.e-6)
    save(out/"frozen.npz",z=z,m=m)
    result(dict(n=n,order=order,check_labels_seen=False))

def work(first,out):
    prior=dep("lock")
    where=slice(first*K_RANGE,(first+SZ)*K_RANGE)
    with np.load(prior/"frozen.npz")as v:
        z=v["z"][where];m=v["m"][where]
    g=f"check{first//CH*CH}"
    qslice=slice(first%CH*K_RANGE,(first%CH+SZ)*K_RANGE)
    x={k:y[qslice]for k,y in packet_group(g).items()}
    forecasts=[]
    for i in range(len(m)):
        d=at(x,i)
        results=[]
        for k in range(m.shape[1]):
            results.append(simulate_estimate(d,z[i,k],m[i,k],k==2))
        forecasts.append(np.stack(results))
        plant.robot.cache_clear()
        if i%5==4:print(first+i//5,i+1,flush=True)
    pred=np.stack(forecasts,axis=1)
    y=np.load(verify(DIR/"dxshape"/g,False)/"labels.npz")["Y"][qslice]
    s=np.stack([score_shape(p,y)for p in pred])
    assert np.isfinite(s).all()
    save(out/"result.npz",scores=s)
    result(dict(parent=first,n=SZ,branches=int(pred.shape[0]*pred.shape[1]*pred.shape[2])))

def plan():
    from dx_learnrate import LEARN_FILES
    for g in ("dxlearnrate","dxmixture","dxshape"):verify_graph(g,True)
    track=MF+LEARN_FILES+("mx_dxlearnrate.py",DIR/"dxlearnrate/summary/done.json")
    tests={f"q{i}":Task("mx_dxrateeval.py",("unit",i),files=track)for i in range(0,32,4)}
    jobs=dict(tests)
    jobs["lock"]=Task("mx_dxrateeval.py",("lock",),tuple(tests))
    for i in range(0,FOLDS["check"][1],SZ):jobs[f"a{i}"]=Task("mx_dxrateeval.py",(i,),("lock",))
    jobs["summary"]=Task("mx_dxrateeval.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="unit":
        i=int(sys.argv[2])
        err=max(max(exact_check(4014312,j))for j in range(i,i+4))
        assert err<1.e-8
        result(dict(first=i,max_error=err))
    elif arg=="lock":prior_lock(out)
    elif arg=="summary":
        order=json.loads((dep("lock")/"result.json").read_text())["order"]
        err=[json.loads((dep(f"q{i}")/"result.json").read_text())["max_error"]for i in range(0,32,4)]
        n=FOLDS["check"][1]
        scores=np.concatenate([np.load(dep(f"a{i}")/"result.npz")["scores"]for i in range(0,n,SZ)],1)
        assert scores.shape==(len(order),n,K_RANGE,5,3,11)
        save(out/"scores.npz",scores=scores)
        result(dict(order=order,n=n,programs=EVAL_SHAPES,replay_error=max(err),tests=32,root=FOLDS["check"][0]))
    else:work(int(arg),out)
