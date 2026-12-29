"""Arm contact and slide: chronological checks, free-space fit and continuation labels."""
import json
from dx_surface import *
TOUCH={"train":(4017101,4096),"tune":(4017102,192),"cal":(4017103,192),"check":(4017104,256)}
TOUCH_BLOCK=32
def blocks(k):return [f"{k}{i}"for i in range(0,TOUCH[k][1],TOUCH_BLOCK)]

def verify_one(i):
    seed=4017050
    f=C_DRIVER[i%4];law=C_MATERIALS[i%3]
    tr=trial(seed,i,f,law)
    z,j=calibrate(tr)
    withfork,truth=contact_record(tr,z,j,True)
    direct,test=contact_record(tr,z,j,False)
    for key in direct:np.testing.assert_array_equal(direct[key],withfork[key])
    np.testing.assert_array_equal(test["y"],truth["y"])
    # Change unknown surface only after t=1700. Observations through 1700ms cannot disclose it.
    after=tr["real"].copy()
    after[1700:,3]*=1.35
    unobserved,_=contact_record(dict(tr,real=after),z,j,False)
    for k in direct:np.testing.assert_array_equal(direct[k][:35],unobserved[k][:35])
    # Reference plane moved far below the tool -> zero normal force throughout.
    absent=tr["real"].copy();absent[:,2]=-2.
    _,b=contact_record(dict(tr,real=absent),z,j,False)
    assert abs(b["y"][:,0]).max()==0.
    # At identical known mass and coefficients, turning on the expanded contact law leaves free motion unchanged.
    e=env_for(0,230)
    u=tr["tape"][0]+np.sin(.07*np.arange(230)[:,None])*.006
    o=actual(seed,i,f);s=o.state();a=o.step(u,e)
    o.restore(s);o.fn=surface_fn(f);c=o.step(u,e)
    np.testing.assert_allclose(c,a,atol=1.e-12,rtol=0.)
    # Isolated density test: replay the same feedback policy in contact from the same 2400ms snapshot.
    sim=tr["sim"]
    sim.sub=4
    _,fine=contact_record(tr,z,j,False)
    error=rms(fine["y"][:,0]-truth["y"][:,0])
    return [float(error),float(truth["quality"][:,2].max()),float(abs(test["y"][:,0]-truth["y"][:,0]).max())]

def sample(k,i,out):
    seed,n=TOUCH[k]
    obs=[];labels=[];estimates=[]
    for j in range(i,i+TOUCH_BLOCK):
        d,y,z=make_example(seed,j,k)
        obs.append(d);labels.append(y);estimates.append(z)
        plant.robot.cache_clear()
        if j%8==7:print(k,j,flush=True)
    x=pack(obs);y=pack(labels);coef=pack(estimates)
    for b in (x,y,coef):
        for key,v in b.items():assert np.isfinite(v).all(),key
    assert x["x"].shape[-2:]==(LC,NREAD+NFILT)
    assert y["post"].shape[-3:]==(4,3,15)
    # No exact calibration coefficients or future sensor outputs in the network packet.
    save(out/"legal.npz",**{k:v.astype("f")for k,v in x.items()})
    save(out/"targets.npz",**{k:v.astype("f")for k,v in y.items()})
    save(out/"identified.npz",**coef)
    result(dict(first=i,split=k,parents=TOUCH_BLOCK,n=int(np.prod(y["y"].shape[:2])),saturated=int(y["quality"][...,1].sum()),
                clipped=int(y["quality"][...,0].sum()),no_contact=int((y["quality"][...,2].max(-1)==0.).sum())))

def plan():
    verify_graph("dxshift",True)
    files=SURFILES+(DIR/"dxshift/summary/done.json",)
    jobs={f"test{i}":Task("mx_dxtouch.py",("test",i),files=files)for i in range(0,48,4)}
    tests=tuple(jobs)
    for k in TOUCH:
        for j,g in enumerate(blocks(k)):jobs[g]=Task("mx_dxtouch.py",(k,j*TOUCH_BLOCK),tests)
    jobs["summary"]=Task("mx_dxtouch.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    tag=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if tag=="test":
        first=int(sys.argv[2])
        rows=[verify_one(i)for i in range(first,first+4)]
        result(dict(first=first,rows=rows))
    elif tag=="summary":
        a=[json.loads((dep(g)/"result.json").read_text())for g in json.loads(os.environ["MX_DEPS"])]
        tests=np.stack([t for r in a if "rows"in r for t in r["rows"]])
        sums={k:{q:sum(v[q]for v in a if v.get("split")==k)for q in ("parents","n","saturated","clipped","no_contact")}for k in TOUCH}
        assert all(sums[k]["parents"]==TOUCH[k][1]for k in TOUCH)
        result(dict(seeds=TOUCH,rows=sums,cuts=MOMENTS,drivers=C_DRIVER,materials=C_MATERIALS,
                checks=len(tests),force_rms_between_densities=np.quantile(tests[:,0],[.5,.95,1.]).tolist(),
                replay_max=float(tests[:,2].max())))
    else:sample(tag,int(sys.argv[2]),out)
