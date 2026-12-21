"""Axis and underprediction tails for the D11 trial. Validate every replay against its stored score."""
from common import *
import torch as t
import pilot, roll, longrun as lr, peakloss as pl, axispeak, decorrelate as dc
from itertools import product
from evidence import CI

@t.inference_mode()
def main():
    verify()
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(.14)
    train=pilot.sample("H_train")
    val=pilot.sample("H_validation")
    idx=t.tensor(roll.select(),device="cuda")
    rec=val[-1][idx[:,0]]
    x,d,y=lr.label(val,idx)
    pk=y[...,1].abs().amax((1,2))
    result={}
    for n in pl.SIZES:
        vals={};tail={};pairs={}
        for m,arm in product(("plain","signed"),pl.ARMS):
            for old in (False,True):
                key=m+"_"+arm+("_orig" if old else "")
                rows=[];tips=[]
                for s in SEEDS:
                    pilot.seed_all(s)
                    before,split=dc.get(m,s,arm,n)
                    weights,identity=pl.source(m,s,arm)
                    alt=t.load(pl.path(m,s,arm,n),weights_only=True,map_location="cpu")
                    check(alt["sig"]==pl.sig(m,s,arm,n,split[0],identity) and alt["cuts"]==split[2],"paired data")
                    if old:
                        f=(dc.D if arm=="rotate" else lr.DEST)/f"{m}_{s}_{arm}_{n}.pt"
                        alt=t.load(f,weights_only=True,map_location="cpu")
                    net=pilot.Shared(m).cuda()
                    net.load_state_dict(weights)
                    head=pilot.Head(6).cuda()
                    head.load_state_dict(alt["head"])
                    fit=t.nonzero(t.isin(train[3],t.tensor(split[0],device="cuda"))).flatten()
                    sc=pilot.scales(train,fit)
                    pred=lr.unroll(net.eval(),head.eval(),x,d,sc)
                    z=axispeak.measure(pred,y,rec)
                    np.testing.assert_allclose(z[:,-1],np.array(alt["values"])[3,:,2]*1000,rtol=5e-5,atol=5e-5)
                    rows.append(z[:,[0,1,2,3,4,5,12,13,14]])
                    lower=(pk-pred[...,1].abs().amax((1,2))).clamp_min(0)*1000
                    tips.append(t.topk(lower,19).values.mean().item())
                vals[key]=np.stack(rows)
                tail[key]=float(np.mean(tips))
        for m in ("signed","plain"):
            k=m+"_T6"
            for ref in (k+"_orig",m+"_T5",m+"_rotate"):
                pairs[k+"_over_"+ref]=CI(vals[ref]-vals[k])
        pairs["signed_over_plain"]=CI(vals["plain_T6"]-vals["signed_T6"])
        result[str(n*12)]=dict(means={k:v.mean((0,1)).tolist() for k,v in vals.items()},
                               pairs=pairs,worst19_under=tail)
        print("axes checked",12*n,flush=True)
    report("d11axis",results=result,models=144,blocks=367,files=12,units="mA",
           labels=["J1","J2","J3","J4","J5","J6","axis_mean","without_J3","all"])
if __name__=="__main__":main()
