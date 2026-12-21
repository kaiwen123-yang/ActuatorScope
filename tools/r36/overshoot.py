"""Where does peak improvement come from? Cross-backend audit of 12 matched H models at full budget."""
from common import *
import pilot, roll, longrun as lr, peakloss as pl
import torch as t
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from evidence import CI

@t.inference_mode()
def run(job):
    kind,seed,aux,device=job
    t.set_num_threads(1)
    pilot.DEVICE=device
    if device=="cuda":pilot.seed_all(seed)
    train=pilot.sample("H_train")
    test=pilot.sample("H_validation")
    idx=t.tensor(roll.select(),device=device)
    rec=test[-1][idx[:,0]]
    x,d,y=lr.label(test,idx)
    f=(pl.path if aux else lr.name)(kind,seed,"T6",8)
    ck=t.load(f,weights_only=True,map_location="cpu")
    weights,identity=lr.source(kind,seed,"T6",False)
    g=ck["sig"]
    check(g["init"]==identity and sorted(g["records"])==list(range(96)) and g["seed"]==seed,"split")
    check(g["code"]==(pl.sig(kind,seed,"T6",8,g["records"],identity)["code"] if aux else lr.signature()),"version")
    net=pilot.Shared(kind).to(device);head=pilot.Head(6).to(device)
    net.load_state_dict(weights);head.load_state_dict(ck["head"])
    z=lr.unroll(net.eval(),head.eval(),x,d,pilot.scales(train))
    target=y[...,1]*1000
    pred=z[...,1]*1000
    top=target.abs().flatten(1).max(1)
    hat=pred.abs().flatten(1).max(1)
    ids=t.arange(len(x),device=device)
    gap=hat.values-top.values
    err=(pred-target).abs()
    # Decompose the difference between matched maxima and error at the true peak's joint/time.
    pred_true=pred.abs().flatten(1)[ids,top.indices]
    true_pred=target.abs().flatten(1)[ids,hat.indices]
    metrics=t.stack([gap.abs(),(-gap).clamp_min(0),gap.clamp_min(0),gap,(gap>0).float(),
            err.mean((1,2)),(top.values-pred_true).abs(),top.values-true_pred,
            (hat.indices%6==top.indices%6).float(),(hat.indices//6-top.indices//6).abs().float(),
            (pred[:,1:]-pred[:,:-1]).abs().mean((1,2)),(target[:,1:]-target[:,:-1]).abs().mean((1,2)),
            err[:,0].mean(1),err[:,-1].mean(1),top.values,hat.values],1)
    out=t.stack([metrics[rec==i].mean(0) for i in range(12)]).cpu().numpy().astype(float)
    check(np.isfinite(out).all(),"values")
    old=np.array(ck["values"])[3]
    # CPU and CUDA linear algebra can round slightly differently.
    diff=float(np.abs(out[:,[5,0,1]]-old[:,1:]*1000).max())
    if device=="cuda":check(diff<.1,"reference replay")
    np.testing.assert_allclose(out[:,0],out[:,1]+out[:,2],atol=.00005)
    return kind+("_aux" if aux else "_orig"),seed,out,diff

if __name__=="__main__":
    verify()
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",12))) as pool:
        cpu=list(pool.map(run,product(("plain","signed"),SEEDS,(False,True),("cpu",))))
    for k,s,_,d in cpu:print(k,s,"CPU vs stored max mA",d,flush=True)
    results=[run(job) for job in product(("plain","signed"),SEEDS,(False,True),("cuda",))]
    check([a[:2] for a in results]==[a[:2] for a in cpu],"paired")
    table={k:np.stack([row[2] for row in results if row[0]==k]) for k in sorted({r[0] for r in results})}
    names=["peak_mae_mA","under_mA","over_mA","bias_mA","fraction_over","current_mae_mA","mae_at_actual_peak_mA",
        "observed_gap_at_pred_peak_mA","joint_match","time_gap_steps","pred_abs_step_mA","actual_abs_step_mA",
        "current_first_mA","current_last_mA","true_max_mA","pred_max_mA"]
    report("d18",cpu_max_mA=max(v[-1] for v in cpu),cpu_fail_0p1mA=sum(v[-1]>=.1 for v in cpu),
           cpu_means={k:np.stack([row[2] for row in cpu if row[0]==k]).mean((0,1)).tolist() for k in table},
           models=len(results),max_replay_discrepancy_mA=max(z[-1] for z in results),files=12,blocks=367,
           columns=names,means={k:a.mean((0,1)).tolist() for k,a in table.items()},
           change_aux_minus_orig={m:CI(table[m+"_aux"]-table[m+"_orig"]) for m in ("plain","signed")})
