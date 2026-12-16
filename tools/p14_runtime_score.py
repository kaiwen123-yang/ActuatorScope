"""Paired availability, time and decision contributions on the 32 original clock parents."""
import argparse
import json
from pathlib import Path
import numpy as np
from p14_score import LIST,LIMIT,STAGES,read,pair_rows
from p14_tables import OUT,table,hash_file,intervals

WORK=OUT.parent/"local/p14"
PATH=OUT/"p14_runtime_stats.npz"
RECEIPT=OUT/"p14_runtime_receipt.json"


def extract():
    data={}
    meta=dict(check=json.loads((WORK/"vector/match.json").read_text()))
    for v in ("approx","exact"):
        folder=WORK/"vector/runs"/v/"paced"
        cfg=json.loads((folder/"worker_0/final.done").read_text())["config"]
        for shard in range(4):
            assert json.loads((folder/f"worker_{shard}/final.done").read_text())==dict(shard=shard,config=cfg,exit=0)
        meta[v]=cfg
        r,t=[],[]
        for i in range(0,32,4):
            p=folder/f"part_{i:04d}.npz"
            assert json.loads(p.with_suffix(".done").read_text())==dict(config=cfg,first=i,exit=0,sha=hash_file(p))
            with np.load(p,allow_pickle=False) as z:
                np.testing.assert_array_equal(z["cost"],np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1))*1000)
                r.append(z["cost"])
                t.append(z["trace"])
        data[v+"_rms"],data[v+"_tr"]=np.concatenate(r),np.concatenate(t)
        for b in ("stock","vector"):
            root=WORK/"cross"/(v+"_"+b)
            base=WORK if b=="stock" else WORK/"vector"
            token=json.loads((root/"final.done").read_text())
            assert token["exit"]==0
            z=[]
            for i in range(0,32,4):
                p=root/f"part_{i:04d}.npz"
                actual=base/"runs"/v/"paced"/p.name
                assert json.loads(p.with_suffix(".done").read_text())==dict(config=token["config"],first=i,
                         exit=0,sha=hash_file(p),source=hash_file(actual))
                with np.load(p) as d:
                    z.append(d["cost"])
            data[v+"_"+b]=np.concatenate(z)
    np.savez_compressed(PATH,**data)
    RECEIPT.write_text(json.dumps(dict(config=meta,sha=hash_file(PATH)),indent=2)+"\n",newline="\n")


def score(write):
    meta=json.loads(RECEIPT.read_text())
    assert hash_file(PATH)==meta["sha"]
    cfg=meta["config"]
    assert cfg["check"]["branches"]==75264 and cfg["check"]["exit"]==0
    with np.load(PATH,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    rows,pairs,components=[],[],[]
    for v in ("approx","exact"):
        vc=cfg[v]
        assert vc["methods"]==LIST and vc["labels"]==STAGES and vc["thread_limit"]=="1"
        assert vc["base"]["vector"]==cfg["check"]["code"]
        stock=json.loads((OUT/("p14_"+v+"_receipt.json")).read_text())["config"]["paced"]
        assert all(vc[k]==stock[k] for k in ("methods","labels","seed","networks","margin","parents","noise"))
        for b in ("stock","vector"):
            if b=="stock":
                r,t=read(v,"paced")
            else:
                r,t=data[v+"_rms"],data[v+"_tr"]
            assert r.shape==(256,12) and np.isfinite(r).all() and t.shape==(256,12,12,14)
            assert t[:,:,:,0].min()>=0 and t[:,:,:,0].max()<=4 and (t[:,:,:,13]<=0).all()
            for code in range(5):
                where=t[:,:,:,0]==code
                np.testing.assert_array_equal(t[:,:,:,1][where],t[:,:,:,2+code][where])
            np.testing.assert_array_equal(t[:,:,:,0]==0,t[:,:,:,9]<=0)
            x=data[v+"_"+b]
            np.testing.assert_array_equal(x[:,[0,1,4,7]],r[:,[0,2,3,4]])
            for i,key in enumerate(LIST):
                z=t[:,i]
                status=z[:,:,0]
                live=np.arange(12)<LIMIT[i]
                rows.append(dict(version=v,backend=b,method=key,parents=32,segments=256,
                        tracking=r[:,i].mean(),slots=status.size,
                        ontime=int((status==0).sum()),neural=int(((status==0)&live).sum()) if i>1 else 0,
                        first=int((status[:,0]==0).sum()),fresh=int((status==1).sum()),preview=int((status==2).sum()),
                        backup=int((status==3).sum()),registered=int((status==4).sum()),
                        debt_p99_ms=np.quantile(z[:,:,7],.99)/1.e6,
                        end_p99_ms=np.quantile(z[:,:,9],.99)/1.e6,
                        packet_us_p99=np.quantile(z[:,:,9]-z[:,:,12],.99)/1.e3))
            for row in pair_rows(r,[(2,0),(2,3),(2,4),(2,5),(3,0),(4,0),(1,0),(6,0),(9,0)]):
                pairs.append(dict(version=v,backend=b,**row))
            for j,key in enumerate(("fork","plain","gru")):
                a=x[:,0]
                d,learn_at_gn,gn_at_learn=x[:,1+3*j:4+3*j].T
                choice=((learn_at_gn-a)+(d-gn_at_learn))*.5
                waiting=((gn_at_learn-a)+(d-learn_at_gn))*.5
                np.testing.assert_allclose(choice+waiting,d-a,atol=1.e-10,rtol=0)
                effects=np.stack((d-a,choice,waiting,learn_at_gn-a,d-gn_at_learn),1).reshape(32,8,5).mean(1)
                bounds=intervals(effects)
                for k,label in enumerate(("observed","choices","schedule","given_gn","given_model")):
                    c=effects[:,k]
                    components.append(dict(version=v,backend=b,method=key,part=label,parents=32,mean=c.mean(),
                        low=bounds[0,k],high=bounds[1,k],better=int((c< -1.e-8).sum()),worse=int((c>1.e-8).sum())))
    table("runtime_summary",rows,write)
    table("runtime_pairs",pairs,write)
    table("runtime_cross",components,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract:
        extract()
    score(a.extract)
