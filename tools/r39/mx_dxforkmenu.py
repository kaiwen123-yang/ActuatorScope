"""Oracle candidate availability and empirical action-ranking robustness on intact check parents."""
from mx_dxforkforce import *
from scipy.stats import t as student
MENUFILES=FORKFILES+("mx_dxforkforce.py","mx_dxlawscore.py","dx_lawscore.py","dx_lawnet.py","mx_dxlawtrain.py",
         "dx_fit.py","dx_belief.py","mx_dxdata.py",DIR/"dxlawscore/summary/done.json")

def plan():
    for k in ("dxlawscore","dxforkforce"):verify_graph(k,True)
    return {"summary":Task("mx_dxforkmenu.py",files=MENUFILES)}

def score(y,goal):
    return np.maximum(y[...,0],0.)+.045*np.maximum(y[...,1],0.)+.20*np.maximum(0.,y[...,2]-np.maximum(goal[...,None],.15)-.12)

def main(out):
    root=FORCE_FOLDS["check"][0]
    y=np.concatenate([np.load(verify(DIR/"dxforkforce"/g,False)/"post.npz")["y"]for g in ffblocks("check")]).astype(float)
    goal=np.load(
        verify(DIR/"dxlawscore/physical")/"pred.npz")["target"]
    delta=y[:,:,:,1:]-y[:,:,:,:1]
    avail=delta[...,0]<-1.e-7
    kine=avail&(delta[...,1]<=1.e-7)
    task=kine&(delta[...,2]<=1.e-7)&(delta[...,4]<=1.e-7)
    loads=(delta[...,5:]<=1.e-7).all(-1)
    relax=(delta[...,5:]<=.05*y[:,:,:,:1,5:]+1.e-7).all(-1)
    counts=dict(force=avail,xy=kine,task=task,load=loads,all_items=task&loads,within5=task&relax)
    data=[]
    for j,label in enumerate(("any","a1","a2","a3","a4","a5","a6","a7","a8","a9")):
        sel={k:(v.any(-1)if j==0 else v[...,j-1])for k,v in counts.items()}
        for i,name in enumerate(("all",*PHASES)):
            view={k:(v if i==0 else v[:,i-1:i])for k,v in sel.items()}
            data.append(dict(action=label,material=name,n=view["task"].size,**{k:int(v.sum())for k,v in view.items()}))
    export(out/"opportunity.csv",data)
    # Verify the deterministic regret inequality numerically for each saved model.
    truth=score(y,goal)
    a0=truth[...,0]
    rows=[]
    for k in ("physical","ridge",*[f"{name}_{seed}"for name in ("raw","sensed","rollout_input","rollout","raw_joint","rollout_joint","sensed_joint")for seed in (40801,40802,40803)]):
        folder="physical"if k in ("physical","ridge")else k
        field=k if folder=="physical"else "y"
        v=np.load(verify(DIR/"dxlawscore"/folder,False)/"pred.npz")[field].astype(float)
        pred=score(v,goal);act=pred.argmin(-1)
        err=(pred-pred[...,:1])-(truth-truth[...,:1])
        bound=2.*abs(err).max(-1)
        achieved=np.take_along_axis(truth,act[...,None],-1)[...,0]
        regret=achieved-truth.min(-1)
        assert (regret<=bound+1.e-10).all()
        rows.append(dict(model=k,choices=regret.size,mean_error=regret.mean(),mean_upper=bound.mean(),
                  p95_error=np.quantile(regret,.95),p95_upper=np.quantile(bound,.95),worse=int(sum((achieved>a0+1.e-7).flatten())),
                  improved=int(sum((achieved<a0-1.e-7).flatten())),same_cost=int(sum((abs(achieved-a0)<=1.e-7).flatten()))))
    export(out/"regret.csv",rows)
    result(dict(seed=root,shape=y.shape,nonzero=delta[...,0].size,leaves=y[...,0].size,
                checks=len(rows)*truth[...,0].size,unavailable=int((~(task&loads).any(-1)).sum()),
                complete_cases=int((task&loads).sum()),known_materials=PHASES))

if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
