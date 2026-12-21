"""Component times for a single cold-history update with all libraries already initialized."""
from pathlib import Path
import json,argparse,time
import numpy as np
import torch
import p21_cache as pc
from p26_train import configure
from p26_model import tensor
from p26_core import profiles
from p25_prepare import reconstruct
from p19_bench import digest,store_json
from p31_stream import api,models,policy,Stream,proposals,simulate,infer,norm,history,estimate,SIGN
from p31_data import inputs,read

NAMES=["catalogue","evidence","drive_profiles","screen","probes","transformer","states","first_step"]


@torch.inference_mode()
def by_part(x,d,b,u,obs,target,model,nets):
    stamps=[]
    def stamp():
        stamps.append((time.perf_counter_ns(),time.thread_time_ns()))
    stamp()
    rx=np.ascontiguousarray(obs[None],dtype=float)
    valid=rx[:,:,4]==0
    a=rx.copy()
    a[:,:,1:][~valid]=0.
    a[:,:,4]=~valid
    p=np.empty((1,4,16));state=np.empty((1,4,19));w=np.empty((1,4));delta=np.empty((1,11,480))
    assert pc.native(x).p21_prior(1,*(v.ctypes.data for v in (pc.BANK,a,p,state,w,delta)))==0
    stamp()
    info,_=pc.evidence(delta,valid)
    raw=dict(rx=rx,p=p,w=w,info=info)
    stamp()
    extra,_=profiles(x,raw)
    stamp()
    bank=proposals(x,b,rx,p,extra)
    stamp()
    raw.update(extra=bank["impact_extra"],errors=bank["impact_errors"],plan=np.zeros((1,7,200)),gain=np.zeros((1,7)))
    z=simulate(d,raw,5)
    stamp()
    post=norm(infer(model,history(dict(raw,hist=z["hist"])),tensor(z["action"]))[0])[0]
    stamp()
    states=np.concatenate([reconstruct(pc.native(x),rx,raw[k])[0] for k in ("p","extra")],1)[0]
    est=states,np.concatenate([p,raw["extra"]],1)[0],post
    stamp()
    with Stream(u,est,target,nets) as stream:choice=stream.step()
    stamp()
    return np.diff(np.array(stamps),axis=0)*1.e-6,est,choice


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("x","d","b","c","t","u"):cli.add_argument(k,type=Path)
    a=cli.parse_args()
    configure(5101);api(a.u)
    model=models(a.c)[0][0];nets=policy(a.u,5101)
    values=[]
    for key in ("light","nominal","heavy","shift"):
        path=a.u/"roots"/key/"dense/fresh/batch_0000.npz"
        assert digest(path)==json.loads(path.with_suffix(".json").read_text())["sha"]
        with np.load(path,allow_pickle=False) as z:rx=z["rx"];targets=z["ref"]
        ref=inputs(read(a.u,key,0),0)
        for iteration,j in enumerate([0,*range(0,256,16)]):
            t,init,choice=by_part(a.x,a.d,a.b,a.u,rx[j],targets[j],model,nets)
            for v,r in zip(init,ref[:3]):np.testing.assert_allclose(v,r[j],atol=1.e-6,rtol=1.e-6)
            if not iteration:continue
            values.append(t)
    v=np.stack(values)
    f=a.u/"export/p31_profile.npz"
    assert not f.exists()
    np.savez_compressed(f,durations=v)
    store_json(f.with_suffix(".json"),dict(code={**SIGN,Path(__file__).name:digest(Path(__file__))},hardware=False,
               sha=digest(f),names=NAMES))
    print("PASS",len(v),"component timings; median and summed CPU time")
    print(np.median(v,0)[:,1],v.sum((0,1)))
