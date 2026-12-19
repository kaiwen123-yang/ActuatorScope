"""Aggregated feedback comparison of the additional neural variants. No timing claims."""
from pathlib import Path
import argparse
import json
import numpy as np
from p15_tables import OUT,table,hash_file,intervals

DEST=OUT/"p15_final_roll.npz"
RECEIPT=OUT/"p15_final_roll.json"
PANELS=("repeat","shift")


def extract():
    work=OUT.parent/"local/p15/depth/roll"
    files={}
    configs={}
    for panel in PANELS:
        folder=work/panel
        cfg=json.loads((folder/"plant.done").read_text())["config"]
        configs[panel]=cfg
        for w in range(4):
            assert json.loads((folder/str(w)/"complete.json").read_text())==dict(config=cfg,shard=w,exit=0)
        groups=[]
        for first in range(0,256,32):
            file=folder/f"run_{first:03d}.npz"
            assert json.loads(file.with_suffix(".done").read_text())==dict(
              config=cfg,first=first,sha=hash_file(file),exit=0)
            with np.load(file,allow_pickle=False) as z:
                rms=1000*np.sqrt(((z["y"]-z["ref"][:,None])**2).mean(-1))
                groups.append((rms,z["actions"],z["pairs"],z["local_gn"],z["nodes"]))
        for key,x in zip(("rms","actions","pairs","local","nodes"),zip(*groups)):
            files[panel+"_"+key]=np.concatenate(x)
    np.savez_compressed(DEST,**files)
    RECEIPT.write_text(json.dumps(dict(configs=configs,sha=hash_file(DEST)),indent=2)+"\n",newline="\n")


def score(write):
    receipt=json.loads(RECEIPT.read_text())
    assert receipt["sha"]==hash_file(DEST)
    summary=[];pairs=[];run=[]
    for panel in PANELS:
        cfg=receipt["configs"][panel]
        assert cfg["lock"]==hash_file(OUT/"p15_depth_receipt.json")
        assert cfg["sha"]==hash_file(Path(__file__).with_name("p15_final_roll.py"))
        assert cfg["root"]==dict(repeat=15121906,shift=15121907)[panel] and cfg["parents"]==32
        assert cfg["seed"]==[5101,5102,5103] and not cfg["timed"] and not cfg["hardware"]
        names=cfg["names"]
        assert len(names)==len(set(names))==38 and names[:2]==["gn4","signed"]
        with np.load(DEST,allow_pickle=False) as z:
            rms,act,pick,gn,nodes=[z[panel+"_"+k] for k in ("rms","actions","pairs","local","nodes")]
        assert rms.shape==(256,38) and act.shape==gn.shape==(256,38,12)
        assert np.isfinite(rms).all() and 0<=act.min()<=act.max()<7
        assert nodes.shape==(96,) and (nodes[::12]==32).all()
        np.testing.assert_array_equal(act,pick//7)
        np.testing.assert_array_equal(act[:,0],gn[:,0])
        with np.load(OUT/f"p15_depth_{panel}.npz",allow_pickle=False) as f:
            labels=f["labels"].tolist()
            y=f["actual"][:256]
            previous=f["chosen"][[labels.index(k) for k in names],:256].T
        first=y[np.arange(256)[:,None],pick[:,:,0]]
        diff=first-y[np.arange(256)[:,None],previous]
        groups={"gn4":[0],"signed":[1]}
        for j,k in enumerate(names[2:],2):
            groups.setdefault(k.rsplit("_",1)[0],[]).append(j)
            eq=(act[:,j]==act[:,0]).all(-1)
            np.testing.assert_array_equal(rms[eq,j],rms[eq,0])
            run.append(dict(panel=panel,key=k,parents=32,segments=256,tracking=rms[:,j].mean(),
                  mean_delta=(rms[:,j]-rms[:,0]).mean(),changes=int((act[:,j]!=gn[:,j]).sum()),
                  same_prefix=int(eq.sum()),first_different=int((pick[:,j,0]!=previous[:,j]).sum()),
                  max_abs_first=abs(diff[:,j]).max()))
        comp=[(k,"gn4") for k in list(groups)[1:]]
        for s in ("eight","coupled"):
            for size in ("1440k","14400k"):
                prefix=s+"_"+size+"_"
                comp.extend((prefix+"fork",prefix+k) for k in ("plain","gru"))
                comp.append((prefix+"fork","signed"))
            comp.append((s+"_14400k_fork",s+"_1440k_fork"))
        for task in range(5):
            idx=np.arange(256)
            if task: idx=idx[idx//8%4==task-1]
            n=len(idx)//8
            mp={};of={}
            for name,ids in groups.items():
                r=rms[idx][:,ids].mean(1).reshape(n,8).mean(1)
                once=first[idx][:,ids].mean(1).reshape(n,8).mean(1)
                h=rms[idx][:,ids]-rms[idx,:1]
                mp[name]=r;of[name]=once
                summary.append(dict(panel=panel,task=task,model=name,parents=n,histories=len(idx),
                   seeds=len(ids),tracking=r.mean(),first=once.mean(),peak_parent=r.max(),
                   worst5=np.sort(r)[-int(np.ceil(.05*n)):].mean(),over1=int((h>1.).sum()),
                   better1=int((h< -1.).sum()),changed=int((act[idx][:,ids]!=gn[idx][:,ids]).sum())))
            for title,results in (("once",of),("rolling",mp)):
                d=np.stack([results[a]-results[b] for a,b in comp],1)
                ci=intervals(d)
                for j,(a,b) in enumerate(comp):
                    x=d[:,j]
                    loo=(x.sum()-x)/(n-1)
                    pairs.append(dict(panel=panel,task=task,metric=title,model=a,control=b,parents=n,
                       mean=x.mean(),low=ci[0,j],high=ci[1,j],better=int((x< -1.e-8).sum()),
                       worse=int((x>1.e-8).sum()),loo_min=loo.min(),loo_max=loo.max()))
        print(panel,len(rms),"histories",rms.size,"paths",act.size,"choices")
    table("final_summary",summary,write)
    table("final_pairs",pairs,write)
    table("final_seeds",run,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--extract",action="store_true")
    a=cli.parse_args()
    if a.extract:
        extract()
    score(a.extract)
