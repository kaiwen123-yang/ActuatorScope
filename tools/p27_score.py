"""Rebuild per-parent tests, event strata, ablations and timing diagnostics with NumPy."""
import argparse,json
from pathlib import Path
import numpy as np
from p27_cross_score import put
from p26_score import ROOT,RES,sha
from p21_score import compare,check_code


def stratify(view,x,picks,flags,ctx,meta):
    rows=[]
    ix=np.arange(2048)
    groups={name:flags[:,0]==j for j,name in enumerate(["free","speed_only","accel_only","both"])}
    groups.update({"synchronous":flags[:,6]>0,"serial_both":(flags[:,0]==3)&(flags[:,6]==0),
                   "new_limit":(flags[:,0]!=flags[:,1]),"no_release":flags[:,9]==0,
                   "repeated_release":flags[:,9]>=10,"action_same":flags[:,8]==0,
                   "action_changes":flags[:,8]>0,"action_changes_10pct":flags[:,8]>=.1,
                   "finite_VA":flags[:,10]==1,"off_grid":ix%4==2})
    for t in range(4):groups["T"+str(t+1)]=(ix//8)%4==t
    names=meta["methods"]
    for label,mask in groups.items():
        if not mask.any():continue
        parent=ix[mask]//8
        nn=np.bincount(parent,minlength=256)
        for name in ["longvote","longjoint","joint","vote","no_action","no_event","uncoupled","locked","secant"]:
            j=names.index(name)
            y=x[j,mask]
            def gap(base):
                change=y[:,0]-x[names.index(base),mask,0]
                return np.sum(np.bincount(parent,weights=change,minlength=256)/np.maximum(nn,1))/np.sum(nn>0)
            rows.append(dict(view=view,stratum=label,model=name,parents=int((nn>0).sum()),histories=int(mask.sum()),
                  dq=y[:,0].mean(),q=y[:,1].mean(),iq=y[:,2].mean(),torque=y[:,3].mean(),regret=y[:,4].mean(),
                  lag_error=y[:,9].mean(),ramp_error=y[:,10].mean() if label=="finite_VA" else "",
                  gate=y[:,12].mean(),gate_spread=y[:,13].mean(),opp_pilot=ctx[mask,8:14].mean(),
                  gap_vs_vote=gap("vote"),gap_vs_longvote=gap("longvote")))
    return rows


def score(write):
    f=RES/"p27_results.npz"
    m=json.loads(f.with_suffix(".json").read_text())
    assert m["sha"]==sha(f) and m["new"]==27122101 and m["training"]==19122001 and not m["hardware"]
    assert m["seeds"]==[5101,5102,5103] and len(m["modes"])==8
    assert len(set(r["sha"] for r in m["fits"]))==len(m["fits"])==24
    for seed in m["seeds"]:
        group=[v for v in m["fits"] if v["seed"]==seed]
        assert len({r["order"] for r in group})==1 and set(m["modes"])==set(r["variant"] for r in group)
        assert all(r["trace"][-1][0]==1024 and len(r["trace"])==16 for r in group)
    for k,h in m["scripts"].items():
        if (ROOT/"tools"/k).exists():assert sha(ROOT/"tools"/k)==h
        else:check_code(k,h)
    a=np.load(f,allow_pickle=False)
    x=a["scores"].astype(float)
    single=a["individual"].astype(float)
    y=a["interaction"].astype(float)
    picks=a["picks"]
    ctx=a["context"].astype(float)
    flags=a["flags"].astype(float)
    assert x.shape==(2,20,2048,17) and single.shape==(2,3,20,2048,2)
    assert y.shape==(2,20,256,2) and ctx.shape==(2,2048,17) and flags.shape==(2048,11)
    for t in (x,single,ctx,flags,y):assert np.isfinite(t).all()
    np.testing.assert_allclose(single.mean(1),x[...,[0,4]],rtol=2e-6,atol=2e-6)
    np.testing.assert_allclose(a["seed_means"].mean(1),x.mean(2),rtol=2e-6,atol=2e-6)
    anchor=x[...,4]+x[...,16]
    np.testing.assert_allclose(anchor,np.broadcast_to(anchor[0,0],anchor.shape),rtol=1e-5,atol=2e-5)
    names=m["methods"]
    pairs=[];summary=[];seeds=[];strata=[];activation=[]
    for panel,v in enumerate(m["views"]):
        z=x[panel];raw=single[panel];p=picks[panel];cross=y[panel]
        strata+=stratify(v,z,p,flags,ctx[panel],m)
        for j,c in enumerate(("hist_v","hist_a","future_v","future_a")):
            obs=flags[:,j+2]
            prob=ctx[panel,:,j]
            duty=ctx[panel,:,j+4]
            active=obs>0
            activation.append(dict(panel=v,channel=c,true_active=int(active.sum()),n=len(obs),
                predicted_active=int((prob>.5).sum()),false_pos=int(((prob>.5)&~active).sum()),
                false_neg=int(((prob<=.5)&active).sum()),brier=np.mean((prob-active)**2),
                actual_duty=obs.mean(),predicted_duty=duty.mean(),duty_mae=np.mean(abs(obs-duty))))
        for k,name in enumerate(names):
            v0=z[k]
            diff=(v0[:,0]-z[0,:,0]).reshape(256,8).mean(1)
            harm=(v0[:,4]-z[names.index("vote"),:,4]).reshape(256,8)
            summary.append(dict(panel=v,model=name,parents=256,histories=2048,
                  **dict(zip(m["metrics"],v0.mean(0))),q95=np.quantile(v0[:,1],.95),
                  interaction=cross[k].mean(),worse_grid_gt1=int((diff>1.).sum()),worst_grid=diff.max(),
                  loss_vs_vote_gt1=int((harm>1.).any(1).sum()),win_vs_vote_gt1=int((harm< -1.).any(1).sum()),
                  max_regret_increase=harm.max(),different_pick_rate=np.mean(p[:,k]!=p[:,names.index("vote")])))
            for l,s in enumerate(m["seeds"]):
                seeds.append(dict(panel=v,model=name,seed=s,dq=raw[l,k,:,0].mean(),regret=raw[l,k,:,1].mean()))
        checks=[("joint",k) for k in names if k!="joint"]
        checks += [(k,j) for k in ["secant","locked","vote","longjoint","longvote"] for j in
                   ("vote","grid","longvote") if k!=j]
        checks += [("joint_weights","vote"),("vote_path","vote"),("no_action","vote"),("no_event","vote")]
        for i,j in checks:
            ii,jj=names.index(i),names.index(j)
            for col in [0,1,2,3,4,5,6,7,8,9,11]:
                pairs.append(compare(v,i,j,m["metrics"][col],z[ii,:,col].reshape(256,8),
                                     z[jj,:,col].reshape(256,8)))
            pairs.append(compare(v,i,j,"interaction",cross[ii],cross[jj]))
        # Decompose J-V exactly over each parent. Readout includes gate and posterior.
        vals={k:z[names.index(k),:,0].reshape(256,8) for k in ("vote","joint_weights","vote_path","joint")}
        mixed=vals["joint"]+vals["vote"]-vals["joint_weights"]-vals["vote_path"]
        row=compare(v,"cross_term","zero","dq",mixed,np.zeros_like(mixed))
        row["improvement_pct"]=""
        pairs.append(row)
    for k,rows in (("summary",summary),("pairs",pairs),("strata",strata),("activation",activation),("seeds",seeds)):
        put(k,rows,write)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    score(p.parse_args().write)
