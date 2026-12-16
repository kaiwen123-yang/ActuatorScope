"""Verify and score real-time software queues on independent simulated execution paths."""
import argparse
import json
import numpy as np
from p13_net_score import OUT,table,hash_file,intervals

ROOT=OUT.parent/"local/p13/neural/menu"
PANELS={"full":"paced","secant":"secant/paced","admit":"secant/admission"}
PATH=OUT/"p13_paced_stats.npz"


def extract():
    out,configs={},{}
    for name,sub in PANELS.items():
        values=[]
        configs[name]=[]
        for i in range(4):
            folder=ROOT/sub/str(i)
            done=json.loads((folder/"final.done").read_text())
            cfg=done["config"]
            assert done["exit"]==0 and cfg["shard"]==i and cfg["absolute_clock"] and not cfg["hardware"]
            configs[name].append(cfg)
            for j in range(64*i,64*i+64):
                path=folder/f"segment_{j:03d}.npz"
                assert json.loads(path.with_suffix(".done").read_text())==dict(
                    config=cfg,index=j,sha=hash_file(path),exit=0)
                with np.load(path) as f:
                    rms=1000*np.sqrt(((f["y"]-f["ref"])**2).mean(-1))
                    np.testing.assert_array_equal(rms,f["rms"])
                    values.append((rms,f["trace"]))
        out[name+"_rms"],out[name+"_trace"]=map(np.stack,zip(*values))
    np.savez_compressed(PATH,**out)
    (OUT/"p13_paced_receipt.json").write_text(json.dumps(dict(sha=hash_file(PATH),config=configs),
          sort_keys=True,indent=2)+"\n",newline="\n")


def score(write):
    meta=json.loads((OUT/"p13_paced_receipt.json").read_text())
    assert meta["sha"]==hash_file(PATH)
    rows,comparisons,tail=[],[],[]
    for name in PANELS:
        names=meta["config"][name][0]["methods"]
        assert all(cfg["methods"]==names and cfg["seed"]==5101 for cfg in meta["config"][name])
        isgate=name=="admit"
        with np.load(PATH) as data:
            r,tr=data[name+"_rms"],data[name+"_trace"]
        assert r.shape==(256,len(names)) and tr.shape==(*r.shape,12,11 if isgate else 9)
        # This assertion pertains only to these measured panels. Never impute
        # an RMS if a new platform produces a no-output event.
        assert np.isfinite(r).all() and tr[...,0].min()>=0 and tr[...,0].max()<4+int(isgate)
        assert (tr[...,8]<=0).all() and (tr[...,1]>=0).all() and (tr[...,1]<7).all()
        for j,key in enumerate(names):
            x=tr[:,j]
            main=x[:,:,0]==0
            if isgate:
                attempt=x[:,:,5].astype(bool)
                assert (attempt==(x[:,:,2]>=0)).all()
                if key=="gn":
                    assert not attempt.any()
                else:
                    expected=np.ones_like(attempt) if key=="always" else x[:,:,4]>=(4 if key=="secant" else 8)*10**6
                    np.testing.assert_array_equal(attempt,expected)
                    np.testing.assert_array_equal(main,attempt&(x[:,:,10]<=0))
                    assert (x[:,:,1][main]==x[:,:,2][main]).all()
                fresh=x[:,:,0]==1
                assert (x[:,:,1][fresh]==x[:,:,9][fresh]).all()
                count=main.sum() if key=="gn" else attempt.sum()
            else:
                assert (x[:,:,1][main]==x[:,:,2][main]).all()
                np.testing.assert_array_equal(main,x[:,:,5]<=0)
                fresh=np.zeros_like(main)
                count=main.size
            idx=1+int(isgate)
            assert int((x[:,:,0]>=idx).sum()+main.sum()+fresh.sum())==3072
            for section,sel in [("first",slice(0,1)),("later",slice(1,12)),("all",slice(0,12))]:
                z=x[:,sel]
                duration=z[:,:,6]
                duration=duration[duration>0]/1e6
                tail.append(dict(run=name,method=key,stage=section,slots=z.shape[0]*z.shape[1],
                    primary=int((z[:,:,0]==0).sum()),p99_debt_ms=np.quantile(z[:,:,3],.99)/1e6,
                    p99_end_relative_ms=np.quantile(z[:,:,7],.99)/1e6,
                    late_update_max_ms=z[:,:,7].max()/1e6,readout_count=len(duration),
                    readout_median_ms=np.median(duration) if len(duration) else "NA",
                    readout_p99_ms=np.quantile(duration,.99) if len(duration) else "NA"))
            nominal=key=="gn" and isgate
            rows.append(dict(run=name,method=key,parents=32,trajectories=256,slots=3072,
                  attempts=3072 if nominal else int(count),skips=0 if nominal else int(3072-count),
                  primary=int(main.sum()),fresh_gn=int(fresh.sum()),preview=int((x[:,:,0]==idx).sum()),
                  backup=int((x[:,:,0]==idx+1).sum()),registered=int((x[:,:,0]==idx+2).sum()),
                  missing=0,tracking=r[:,j].mean(),worst_parent=r[:,j].reshape(-1,8).mean(1).max()))
        comps=[(j,0) for j in range(1,len(names))]
        if isgate:
            comps.extend((2,k) for k in (1,3,4,5))
        else:
            j=names.index("bridge8")
            comps.extend((j,k) for k in range(1,len(names)) if k!=j)
        for task in range(5):
            par=r.reshape(32,8,len(names)).mean(1)
            if task:
                par=par[task-1::4]
            diff=np.stack([par[:,j]-par[:,k] for j,k in comps],1)
            ci=intervals(diff)
            for i,(j,k) in enumerate(comps):
                d=diff[:,i]
                comparisons.append(dict(run=name,task=task,method=names[j],comparison=names[k],
                     parents=len(d),mean=d.mean(),low=ci[0,i],high=ci[1,i],
                     better=int((d< -1.e-8).sum()),worse=int((d>1.e-8).sum())))
    table("paced_summary",rows,write)
    table("paced_timing",tail,write)
    table("paced_pairs",comparisons,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    args=cli.parse_args()
    if args.extract:
        extract()
    score(args.extract)
