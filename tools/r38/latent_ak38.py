"""Apply the very same frozen latent observation, dynamics and readout to prior AK60 windows."""
import sys
import numpy as np
import torch as t
from core38 import D,SEEDS,sha,read,write,load,save,signed
from after38 import wait_stage
import latent_predict38 as pred
import transfer38 as prior
import real_calibrate38 as sensor
from records38 import STORE,export_csv

BASE=STORE/"latent_ak"
BASE.mkdir(exist_ok=True)
WAVES=prior.wave.WAVES


def source():
    return dict(code=signed(__file__,prior.__file__,sensor.__file__,pred.__file__),
                version=sha(prior.DIR/"inputs.json"),readout=sha(sensor.OUT/"calibrated.json"))


@t.inference_mode()
def forecast(name,model,b):
    p,z,h=pred.snapshot(name,model,b["cmd"],b["packet"],b)
    prev=pred.tensor(b["cmd"][:,-1])
    obs=pred.tensor(b["packet"][:,-1])
    plans=pred.tensor(b["open"])
    w,y=model.given(p,z,h,prev,obs,plans)
    assert y.shape[1]==1 and y.size(3)==10
    mean=(w[:,:,None,None]*y[:,0]).sum(1)
    return mean[:,:,:3].cpu().numpy()


def pilot():
    pred.setup()
    x=prior.inputs("chirp")
    b={k:v[:32].copy() for k,v in x.items()}
    check=dict(b,open=b["open"].copy())
    check["open"][:,:,4:]*=-.5
    same=[]
    for m in pred.FRESH:
        t.manual_seed(6101)
        model=pred.ob.Observer(pred.actual_name(m)).eval().cuda()
        x=forecast(m,model,b)
        y=forecast(m,model,check)
        np.testing.assert_array_equal(x[:,:4],y[:,:4])
        assert np.max(abs(x[:,5:]-y[:,5:]))>1.e-4 and np.isfinite(x).all()
        same.append(m)
    write(BASE/"pilot.json",dict(source=source(),methods=same,cuts=32,identical=4))
    print("passed",len(same))


def run():
    pred.setup()
    ver=source()
    assert read(BASE/"pilot.json")["source"]==ver
    visible={k:prior.inputs(k)for k in WAVES}
    locked={}
    models={}
    for name in pred.FRESH:
        for seed in SEEDS:
            key=f"{name}_{seed}"
            model=pred.network(name,seed)
            models[key]=pred.signature(name,seed)
            for wave,v in visible.items():
                result=np.concatenate([forecast(name,model,{k:a[j:j+256] for k,a in v.items()})
                                  for j in range(0,len(v["cmd"]),256)])
                f=BASE/f"{wave}_{key}.npz"
                save(f,pred=result)
                locked[f.name]=sha(f)
            print("locked",key,flush=True)
    assert len(locked)==66
    write(BASE/"frozen.json",dict(files=locked,models=models,version=ver))
    calibrated={}
    for i,wave in enumerate(WAVES):
        other=WAVES[1-i]
        values={}
        for name in pred.FRESH:
            for seed in SEEDS:
                key=f"{name}_{seed}"
                paths=[BASE/f"{tag}_{key}.npz" for tag in (other,wave)]
                assert all(sha(f)==locked[f.name]for f in paths)
                a,b=[load(f)["pred"]for f in paths]
                for mode in ("live","stale"):
                    values[f"{key}_{mode}"]=sensor.calibrated(visible[other],prior.targets(other),a,visible[wave],b,mode)
        path=BASE/f"fit_{wave}.npz"
        save(path,**values)
        calibrated[path.name]=sha(path)
    write(BASE/"calibrated.json",dict(source=ver,locked=sha(BASE/"frozen.json"),files=calibrated))


def score():
    spec=read(BASE/"calibrated.json")
    assert spec["source"]==source() and spec["locked"]==sha(BASE/"frozen.json")
    raw=read(BASE/"frozen.json")
    rows=[]
    for wave in WAVES:
        f=BASE/f"fit_{wave}.npz"
        assert sha(f)==spec["files"][f.name]
        y=prior.targets(wave)
        post=load(f)
        for name in pred.FRESH:
            for seed in SEEDS:
                key=f"{name}_{seed}"
                p=BASE/f"{wave}_{key}.npz"
                assert sha(p)==raw["files"][p.name] and pred.signature(name,seed)==raw["models"][key]
                for mode in ("frozen","live","stale"):
                    q=load(p)["pred"] if mode=="frozen" else post[key+"_"+mode]
                    prior.measure(rows,wave,name,seed,mode,q,y)
    assert len(rows)==594
    export_csv("latent_ak.csv",rows)
    write(BASE/"done.json",dict(source=source(),frozen=sha(BASE/"frozen.json"),
          calibrated=sha(BASE/"calibrated.json"),result=sha(STORE/"latent_ak.csv"),rows=len(rows)))
    print("verified",len(rows))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        if sys.argv[1]=="after":
            wait_stage("latenttrain")
        run()
        score()
