"""Complete the closed-loop value ablations, preserving every threshold outcome without trajectory files."""
from common import *
import b2_veto as gate,b2_value_score as score,b2_belief as net,b2_valuebase as v,b2_data as data,b2_plant as p
import torch as t,sys
def summarize(tag):
    model,ref,y,initial=score.scales(tag)
    robust=model["robust"]
    first=v.policy(robust)
    eligible=(robust[...,1:]<=1.e-8).all(3)&(robust[...,0]<-1.e-6)
    candidates=(np.arange(5)[None,None]!=ref[...,None])
    winners=((y[...,0]<-4.e-6)&(y[...,1:]<=1.e-8*v.UNIT[1:]).all(3))
    def errors(q,mask):
        return np.mean(abs(q-y)[mask],axis=0).tolist()
    main={"physical":v.audit(y,first)}
    main["diagnostic"]={k:errors(model[k],candidates)for k in ("point","uniform","robust","low")}
    combos={}
    for name in net.MODES:
        source=OUT/f"b2_value_{tag}_{name}.json";data0=json.loads(source.read_text())
        actions=OUT/f"b2_gate_{tag}_{name}.json";data1=json.loads(actions.read_text())
        check(data0["source"]==sha(Path(score.__file__)) and data0["code"]==score.pred.src(),"value sources")
        check(data1["source"]==sha(Path(gate.__file__)) and data1["signature"]==score.pred.src(),"gate sources")
        activity=data0["summary"][name]
        alt=data1["methods"]
        signal=score.law(tag,name).mean(0)
        mean=signal[...,:9]*v.UNIT
        pwin=signal[...,11]
        def calibrate(mask):
            scores=pwin[mask].astype(float);truth=winners[mask]
            return dict(count=len(truth),rate=float(truth.mean()),estimate=float(scores.mean()),
                brier=float(((scores-truth)**2).mean()),mae=errors(mean,mask))
        # At a fixed physical best action, this veto can only skip a time. A gate on
        # *all* eligible actions can select a different one in the same time step.
        best=np.where(eligible,robust[...,0],np.inf).argmin(2)
        chosen=(np.arange(5)[None,None]==best[...,None])&eligible
        restricted=v.policy(robust,chosen&(pwin>=.25))
        clean=gate.summary(y,restricted,first)
        main[name]=dict(all=calibrate(candidates),eligible=calibrate(eligible),fixed_action=clean,
                   full=activity["robust_1.0"],quarter=activity["robust_0.25"],
                   abort=alt["veto_0.25"],reconsider=alt["rearm_0.25"],
                   receipt=[sha(net.path(name,s))for s in data.SEEDS])
        combos[name]=dict(value=activity,gate={k:{h:q[h] for h in ("changed","higher","better","worse","avg")}for k,q in alt.items()})
        print(tag,name,round(main[name]["all"]["mae"][0],5),round(main[name]["eligible"]["brier"],5),
              round(-main[name]["full"]["delta"][0],6),round(-clean["avg"][0],6),flush=True)
    report(f"b2_choice_{tag}",root=p.SPLITS[tag][0],n=p.SPLITS[tag][1],summary=main,
           signature=[*score.pred.src(),sha(Path(gate.__file__)),sha(Path(score.__file__)),sha(Path(__file__))])
    report(f"b2_grid_{tag}",root=p.SPLITS[tag][0],n=p.SPLITS[tag][1],results=combos)
if __name__=="__main__":
    verify()
    for s in data.SEEDS:
        for mode in net.MODES:net.frozen(mode,s,device="cpu")
    for tag in ("dev","cal"):summarize(tag)
