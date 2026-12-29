"""Recovery graph after fixing the unused route-only correction export. No scores from first attempt."""
from mx_dxguard import plan as base_plan
from mx_dxguard import GNET,Task,DIR,at,verify,np,weights_ok,table_weights,save,os,Path,result
def plan():
    jobs=base_plan()
    jobs["weights"]=Task("mx_dxguard2.py",("weights",),files=jobs["weights"].files+("mx_dxguard.py",))
    return jobs

if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    obs=[]
    for block in ("train0","train32","tune0","check0"):
        with np.load(verify(DIR/"dxmixture"/block)/"input.npz")as f:b=dict(f)
        obs.extend([at(b,j)for j in range(len(b["z"]))])
    err=[]
    for k in GNET:
        W=table_weights(k)
        err.append(float(weights_ok(W,k,obs)))
        save(out/(k+".npz"),**W)
    result(dict(seed=40401,max_diff=max(err),n=len(obs),per_model=dict(zip(GNET,err))))
