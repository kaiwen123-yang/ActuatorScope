"""Reconstruct the effect of injecting learned state and parameter estimates into the ODE."""
import argparse
from pathlib import Path
import json
import numpy as np
from p15_tables import OUT,hash_file,intervals,table

DEST=OUT/"p15_ode_stats.npz"
RECEIPT=OUT/"p15_ode_receipt.json"
IDS=("unchanged","quarter","state","parameters","both")
KEYS=[f"long_{s}_{k}_5101" for s in ("1440k","14400k") for k in ("fork","plain","gru")]


def extract():
    work=OUT.parent/"local/p15/reintegration"
    data={}
    for panel in ("repeat","shift"):
        directory=work/panel
        end=json.loads((directory/"complete.json").read_text())
        assert end["exit"]==0 and end["config"]["panel"]==panel
        records=[];bounds=[]
        for i in range(4):
            src=directory/f"out_{i}.npz"
            m=json.loads(src.with_suffix(".done").read_text())
            assert m["sha"]==hash_file(src) and m["receipt"]==end["config"] and m["exit"]==0
            assert m["code"]==hash_file(Path(__file__).with_name("p15_reintegrate.py"))
            with np.load(src) as z:
                records.append(z["values"])
                bounds.append(z["clipped"])
        raw=np.concatenate(records,1).reshape(6,5,2,256,5)
        with np.load(OUT/f"p15_{panel}_stats.npz",allow_pickle=False) as src:
            actual=src["actual"][:256]
            original=src["picks"][0,:256]
        prices=actual[np.arange(256),raw[...,4].astype(int)]
        np.testing.assert_allclose(prices,raw[...,2],rtol=0.,atol=1.e-6)
        # Preserve the original FP64 reference replay, but compare policies
        # on the same labels and against the actual native GN4 anchor.
        data[panel+"_raw"]=raw
        v=raw.copy()
        v[:,0,0,:,4]=original
        v[...,2]=actual[np.arange(256),v[...,4].astype(int)]
        v[...,3]=v[...,2]-actual.min(1)
        data[panel]=v
        data[panel+"_clipped"]=np.stack(bounds).sum(0).reshape(6,5)
    np.savez_compressed(DEST,**data)
    receipt=dict(sha=hash_file(DEST),keys=KEYS,variants=IDS,parents=32,
           weights=hash_file(OUT/"p15_model_receipt.json"),hardware=False)
    RECEIPT.write_text(json.dumps(receipt,indent=2)+"\n",newline="\n")


def score(write):
    meta=json.loads(RECEIPT.read_text())
    assert meta["sha"]==hash_file(DEST) and meta["weights"]==hash_file(OUT/"p15_model_receipt.json")
    assert meta["keys"]==KEYS and meta["variants"]==list(IDS)
    metrics=("position","effect","tracking","regret")
    rows=[];pairs=[]
    for panel in ("repeat","shift"):
        with np.load(OUT/f"p15_{panel}_stats.npz",allow_pickle=False) as src:
            actual=src["actual"][:256]
            original=src["picks"][0,:256]
        with np.load(DEST,allow_pickle=False) as src:
            v=src[panel]
            raw=src[panel+"_raw"]
            clip=src[panel+"_clipped"]
        before=actual[np.arange(256),raw[...,4].astype(int)]
        np.testing.assert_allclose(before,raw[...,2],atol=1.e-6,rtol=0.)
        np.testing.assert_array_equal(raw[:,1:,:,:,4],v[:,1:,:,:,4])
        np.testing.assert_array_equal(raw[:,0,1,:,4],v[:,0,1,:,4])
        delta=before[0,0,0]-actual[np.arange(256),original]
        print(panel,"native tie changes",(raw[0,0,0,:,4]!=original).sum(),"max cost",abs(delta).max())
        assert v.shape==(6,5,2,256,5) and np.isfinite(v).all()
        assert np.all(clip[:,[0,2]]==0)
        chosen=v[...,4].astype(int)
        assert chosen.min()>=0 and chosen.max()<49
        cost=actual[np.arange(256),chosen]
        np.testing.assert_allclose(v[...,2],cost,atol=1.e-9,rtol=1.e-10)
        np.testing.assert_allclose(v[...,3],cost-actual.min(1),atol=1.e-9,rtol=1.e-10)
        np.testing.assert_array_equal(chosen[:,0,0],np.broadcast_to(original,(6,256)))
        for j,name in enumerate(KEYS):
            for mode,k in enumerate(IDS):
                for level,label in enumerate(("prior","posterior")):
                    y=v[j,mode,level]
                    rows.append(dict(panel=panel,model=name,variant=k,weight=label,
                            parents=32,segments=256,clipped_coefficients=int(clip[j,mode]),
                            **dict(zip(metrics,y[:,:4].mean(0))),
                            switches=int((chosen[j,mode,level]!=original).sum()),
                            over5=int((y[:,3]>5).sum()),maximum=y[:,3].max()))
            idx=[(u,w,0,w) for u in range(1,5) for w in range(2)]+[(u,1,u,0) for u in range(5)]
            diff=np.stack([v[j,a,b,:,:4]-v[j,c,d,:,:4] for a,b,c,d in idx],1)
            # Tracking and regret differences coincide for common truth.
            np.testing.assert_allclose(diff[:,:,2],diff[:,:,3],atol=1.e-9)
            par=diff.reshape(32,8,-1,4).mean(1)
            ci=intervals(par)
            for s,(a,b,c,d) in enumerate(idx):
                for t in (0,1,3):
                    pairs.append(dict(panel=panel,model=name,variant=IDS[a],weight=("prior","posterior")[b],
                        control=IDS[c],control_weight=("prior","posterior")[d],metric=metrics[t],
                        parents=32,mean=par[:,s,t].mean(),low=ci[0,s,t],high=ci[1,s,t],
                        better=int((par[:,s,t]< -1.e-8).sum()),worse=int((par[:,s,t]>1.e-8).sum())))
    table("ode_summary",rows,write)
    table("ode_pairs",pairs,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract:
        extract()
    score(a.extract)
