"""When both deployment information sets coincide, can a contrast of posterior means teach a mechanism?"""
from base39 import *
import torch as t
import alias_data39 as d
import alias_model39 as net
import alias_features39 as prior
import alias_labels39 as labels
from latent_predict38 import tensor,setup

ROOT=OUT/"branch"
for folder in ("report","model","pilot","test","kernel","input","pred","label","score"):
    (ROOT/folder).mkdir(exist_ok=True,parents=True)
R=ROOT/"report"


def teacher_records():
    results=[]
    for tag in d.TRAIN:
        v=d.get(tag)
        h=d.get(tag,True)
        y=labels.get(tag)
        common=np.stack([np.ones_like(y["identical"],bool)for _ in SEEDS])
        for j,s in enumerate(SEEDS):
            x=prior.load_features(tag,s)
            for key,a in x.items():
                common[j]&=(a[:,::2]==a[:,1::2]).reshape(3,len(h["load"]),-1).all(2)
        for j,(r,end) in enumerate(d.CUTS):
            identical=y["identical"][j]
            np.testing.assert_array_equal(identical,(v["packet"][::2,r,:end]==v["packet"][1::2,r,:end]).all((1,2)))
            assert common[:,j,identical].all()
            action=y["sequence"][j,...,4:7].astype("d")
            e=action[:,2:]-action[:,:1]
            d0=e[::2]-e[1::2]
            rms=np.sqrt((d0*d0).mean((1,2)))
            for part,keep in (("positive",h["load"]>0.),("zero",h["load"]==0.)):
                same=keep&identical
                out=dict(group=tag,cut=d.PHASE[j],part=part,parents=int(keep.sum()),shared=int(same.sum()),
                     nonzero_shaft=int((same&(rms[:,1]>1.e-8)).sum()),all_shaft_Nm=rms[keep,1].mean())
                for i,name in enumerate(("angle_rad","shaft_Nm","current_A")):
                    out[name]=float(rms[same,i].mean())if same.any()else ""
                results.append(out)
    export(R/"contrast_support.csv",results)
    return results


def test_model():
    setup()
    # Every actor input at this cut has arisen from real, identical packets in both trajectories.
    tag=d.TRAIN[0]
    y=labels.get(tag)
    h=d.get(tag,True)
    idx=np.flatnonzero(y["identical"][0]&(h["load"]>0.))[:128]
    x=prior.load_features(tag,6101)
    actor=net.fetch("pair",6101).train()
    # cuDNN saves RNN backward workspace in training mode. There are no stochastic layers here.
    assert actor.seq.dropout==0. and not any(isinstance(x,t.nn.Dropout)for x in actor.modules())
    obs=tuple(tensor(a[0,2*idx])for a in net.features(x))
    menu=tensor(labels.menu())[None].expand(len(idx),-1,-1).contiguous()
    truth=tensor(y["sequence"][0].reshape(-1,2,17,20,11)[idx])
    state=actor(obs,menu)
    marginal=state[6][:,None].expand(-1,2,-1,-1,-1)
    branch=state[5].transpose(1,2)
    assert branch.shape==truth.shape==marginal.shape
    checks={}
    for name,est in (("mean",marginal),("conditional",branch)):
        err=(est[...,1:]-truth[...,1:])/actor.scale
        objective=net.interaction(err.flatten(0,1))
        parameters=list(actor.parameters())
        a=t.autograd.grad(objective,parameters,allow_unused=True,retain_graph=True)
        weights=[v for v in a if v is not None]
        norm=float(t.sqrt(sum(v.double().square().sum()for v in weights)))
        assert np.isfinite(norm)
        checks[name]=dict(loss=float(objective.detach()),norm=norm,paths=len(weights),
              active=sum(int((v!=0.).sum())for v in weights))
    assert checks["mean"]["loss"]>0. and checks["mean"]["norm"]==0.
    assert checks["conditional"]["norm"]>1.e-8
    print(checks,flush=True)
    return dict(training_group=tag,parents=len(idx),seed=6101,
            weights=sha(net.files("pair",6101)[0]),counterfactuals=17,actual_gradient=checks)


if __name__=="__main__":
    cl=test_model()
    data=teacher_records()
    table0=R/"contrast_support.csv"
    write(R/"contrast_result.json",dict(**cl,rows=len(data),table=sha(table0),
          source=signed(__file__,net.__file__,prior.__file__,d.__file__,labels.__file__)))
    for k in d.PHASE:
        items=[v for v in data if v["cut"]==k and v["part"]=="positive"]
        print(k,sum(v["shared"]for v in items),sum(v["nonzero_shaft"]for v in items),flush=True)
