"""Paired B x C training effects and a common/differential decomposition on fixed real control outputs."""
from zb_measure import *
from mx_flow import dep,result
from mx_qxscore import tables
from mx_zkcontrol import adjust,tag
from qx_stats import export
from dx_contactctl import joint_contact
import json
LINKS=("zb_report.py",)
def matrix_report(out,truth,base,names):
    pairs=[("both",k)for k in ("only_B","only_C","none")]
    s=tables(out,"cross",truth,names,pairs,{"any":list(range(4))},base=base)
    adjust(out,"x3")
    rng=np.random.default_rng(57141)
    weights=np.hstack([rng.multinomial(72,np.full(72,1./72),size=16000)for j in range(2)])/144.
    rows=[]
    for k in ("joint","task","large","over5","slide_N","full_N"):
        v=s[k].astype(float);u,b,c,n=v.T
        effects={"B_at_on":u-c,"B_at_off":b-n,"C_at_on":u-b,"C_at_off":c-n,
                 "B":.5*((u-c)+(b-n)),"C":.5*((u-b)+(c-n)),"interaction":u-b-c+n}
        for key,d in effects.items():
            lo,hi=np.quantile(weights@d,[.025,.975])
            rows.append(dict(metric=k,term=key,n=len(d),mean=d.mean(),lo=lo,hi=hi,
                positive=int((d>1.e-12).sum()),negative=int((d< -1.e-12).sum())))
    export(out/"interaction.csv",rows)
def summary(out):
    from mx_zbfield import GRID,INDEX
    means=[];unique=[];counts=[];main=[];scores=[];hold=[];tr=[];gaps=[];steps=[]
    for r,i in GRID:
        t=tag(r,i);v=dep(t);other=dep("run"+t)
        x=dict(np.load(v/"pairs.npz"));y=dict(np.load(other/"labels.npz"))
        scores.append(y["y"]);hold.append(y["hold"])
        estimates=x["pred"];actual=y["trace"]
        assert estimates.shape==(6,7,39,49)and actual.shape==(2,7,39,49)
        keep=[0]
        for j,z in enumerate(x["moves"][1:],1):
            if all(abs(z-x["moves"][h]).max()>1.e-10 for h in keep):keep.append(j)
        counts.append(len(keep))
        means.append(pieces(estimates,actual,list(range(7))))
        unique.append(pieces(estimates,actual,keep if len(keep)>1 else [0,1]))
        main.append(pieces(estimates,actual,[0,1]))
        z,error=force_terms(estimates,actual)
        tr.append(z);gaps.append(error)
        steps.append([json.loads((v/"result.json").read_text()),json.loads((other/"result.json").read_text())])
    matrix_report(out,np.stack(scores),np.stack(hold)[:,:,:,None],INDEX)
    rec=[];terms=[];t=np.stack(tr);active=np.array(counts)>1
    for group,g in (("all",np.ones(144,bool)),("unseen",np.arange(144)%4>=2),("known",np.arange(144)%4<2)):
        for panel,z,mask in (("all",means,g),("unique",unique,g&active),("main",main,g)):
            h=np.stack(z)[mask]
            for i,method in enumerate(MODELS):
                for j,(unit,s,scale)in enumerate(UNITS):
                    total,common,diff,dv,floor,noise=h[:,i,j].mean(0)
                    rec.append(dict(group=group,window=panel,model=method,unit=unit,n=len(h),
                      total_sq=total,common_sq=common,specific_sq=diff,share=common/max(1.e-24,total),
                      delta_rms=np.sqrt(dv),future_floor=np.sqrt(floor),remaining=np.sqrt(max(dv-floor,0.)),
                      centered_floor=np.sqrt(noise)))
        for i,method in enumerate(MODELS):
            for panel,a in (("all",t[g,i,:,1:]),("main",t[g,i,:,1:2])):
                m=a.reshape(-1,4);coef=m[:,0,None]*m[:,1:]
                # Signed shares sum to one. Negative shares mean cancellation.
                energy=coef.mean(0)/max(1.e-22,(m[:,0]**2).mean())
                assert abs(energy.sum()-1.)<1.e-5
                values=np.sqrt((m*m).mean(0))
                terms.append(dict(group=group,window=panel,model=method,n=len(a),total=values[0],
                     common=values[1],delta=values[2],cross=values[3],
                     common_share=energy[0],delta_share=energy[1],cross_share=energy[2]))
    export(out/"energy.csv",rec);export(out/"attribution.csv",terms)
    result(dict(parents=len(scores),unique_histogram=np.bincount(counts,minlength=8).tolist(),
              force_identity=max(gaps),preserved=sum(v["verified"]for v,q in steps),rechecked=sum(q["tests"]for v,q in steps),
              max_plan=max(v["gap"]for v,q in steps),max_replay=max(q["gap"]for v,q in steps),
              calls=sum(q["calls"]for v,q in steps),modes=MODELS,policies=TRAJECTORIES))
