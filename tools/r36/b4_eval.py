"""Evaluate all 16 continuous coordinates, structural atoms and counterfactual readout on common histories."""
from common import *
import b4_model as m,b2_data as d,b2_plant as b,b2_valuebase as v
import sys,torch as t,math
def classify(net,batch):
    law=m.physical(batch[:m.FEATURES])if net is None else net(*batch[:m.FEATURES])
    m0,l=m.loss_parts(law,batch[9],batch[10])
    return law[0],m.predict(law),m0+l,m0
def stats(prob,mean,density,mass,feature):
    true,mode,jac,original,effect=feature[9:]
    n=len(mode)
    z=mean-true[:,None]
    residual=(original+(mean-feature[1][:,:,15:31]).unsqueeze(2).matmul(jac.flatten(3).float()).reshape_as(original))-effect
    labels=(prob.argmax(2)==mode[:,None]).float()
    hard=prob.argmax(2)
    mae=abs(z)
    val=abs(residual[:,:,1:])*z.new_tensor(v.UNIT)
    # The two signs of a jump or rate are meaningful only for an active mechanism.
    speed=t.where(true[:,11:15].abs()[:,None]>0,(mean[:,:,11:15]*true[:,None,11:15]<=0.).float(),0.)
    rows=t.bincount((6*mode+hard[:,-1]).long(),minlength=36).view(6,6)
    return dict(nll=float(density.mean()),mode_nll=float(mass.mean()),mode_accuracy=float(labels.mean()),
                mode_accuracy_cut=labels.mean(0).tolist(),mode_confusion_last=rows.tolist(),
                continuous_mae=float(mae.mean()),mae_by_coordinate=mae.mean((0,1)).tolist(),
                mae_first=mae[:,0].mean(0).tolist(),mae_last=mae[:,-1].mean(0).tolist(),
                mae_by_tick=mae.mean((0,2)).tolist(),wrong_sign_by_active=(speed.sum((0,1))/
                    (12*(true[:,11:15].abs()>0).sum(0)).clamp_min(1)).tolist(),
                linearized_abs=val.mean((0,1,2)).tolist(),linearized_track_cut=val[...,0].mean((0,2)).tolist(),
                conditions=n)
@t.inference_mode()
def analyze(name,pack):
    results={};allrows=[]
    for seed in (d.SEEDS if name!="physical"else [0]):
        model=None if seed==0 else m.ready(name,seed)
        rows=[]
        if model is not None:m.test(model,m.base.take(pack,slice(0,24)))
        for k in range(0,len(pack[0]),128):
            items=m.base.take(pack,slice(k,k+128))
            rows.append(classify(model,items))
        lp,mu,nll,ce=[t.cat(x)for x in zip(*rows)]
        check(bool(t.isfinite(nll).all())and bool(t.isfinite(mu).all()),"readout")
        results[str(seed)]=stats(lp.exp(),mu,nll,ce,pack)
        allrows.append((lp.exp(),mu,nll,ce))
    q,x,e1,e2=[t.stack(x,0)for x in zip(*allrows)]
    avg=lambda a:math.log(len(a))-t.logsumexp(-a,0)
    results["ensemble"]=stats(q.mean(0),x.mean(0),avg(e1),avg(e2),pack)
    return results
def main(tag,modes):
    verify();m.base.old.setup(4101,.095)
    check(tag in ("dev","cal"),"development")
    root,n=b.SPLITS[tag];pack=m.dataset(tag)
    for mode in modes:
        models=[] if mode=="physical" else [m.path(mode,s)for s in d.SEEDS]
        while not all(path.exists()for path in models):
            check(not (RUN/"state"/"b4_train.rc").exists(),"training did not produce weights")
            time.sleep(9)
        rows=analyze(mode,pack);q=rows["ensemble"]
        print(tag,mode,np.round([q["mode_accuracy"],q["continuous_mae"],q["nll"],q["linearized_abs"][0]],6),flush=True)
        report(f"b4_posterior_{tag}_{mode}",root=root,parents=n,results=rows,weights=[sha(path)for path in models],
               code=[*m.src(),sha(Path(__file__))])
if __name__=="__main__":main(sys.argv[1],sys.argv[2:]or ("physical",*m.MODES))
