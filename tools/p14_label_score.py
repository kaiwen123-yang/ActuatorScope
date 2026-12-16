"""Replay parent-paired intervention values using only public simulation statistics."""
import argparse
import json
import numpy as np
from p14_tables import OUT,table,hash_file,intervals


def score(write):
    meta=json.loads((OUT/"p14_labels_receipt.json").read_text())
    path=OUT/"p14_labels_stats.npz"
    assert meta["sha"]==hash_file(path)
    with np.load(path,allow_pickle=False) as f:
        names=f["labels"].tolist()
        act,gn,bill,rms=[f[k] for k in ("pick","gn","bill","rms")]
        q,follow,fixed=[f[k] for k in ("q","follow","fixed")]
    assert q.shape==follow.shape==fixed.shape==bill.shape==(1024,12,7)
    assert act.shape==(24,1024,12) and act.max()<7 and np.isfinite(q).all()
    np.testing.assert_array_equal(gn,bill.argmin(2))
    for x in (q,follow):
        np.testing.assert_allclose(np.take_along_axis(x,gn[...,None],axis=2)[:,:,0],
              np.broadcast_to(rms[:,None],gn.shape),rtol=0,atol=1.e-8)
    checks=meta["check"]["rows"]
    assert len(checks)==len(names)==24 and meta["check"]["live_steps"]==384
    plan={}
    for row,name in zip(checks,names):
        m=meta["models"][name]
        c=m["config"]
        key=c["seed"]
        assert c["batch"]==64 and c["steps"]==2048 and c["tie"]==.03
        assert m["exit"]==0 and c["signature"]==meta["lock"]["signature"]
        assert row["kind"]==c["kind"] and row["seed"]==key and row["error"]<1.e-4
        assert row["weights"]==m["sha"]["weights.bin"] and row["n"]==1024
        assert plan.setdefault(key,c["batch_sha"])==c["batch_sha"]
        assert [v["step"] for v in m["curve"]]==list(range(256,2049,256))
    table("labels_export",checks,write)
    names0=[name.rsplit("_",1)[0] for name in names[::3]]
    take=lambda x:np.take_along_axis(x[None],act[...,None],axis=-1)[...,0]
    changes=take(q)-rms[None,:,None]
    proxy=take(follow)-rms[None,:,None]
    choices=np.take_along_axis(fixed,gn[...,None],axis=-1)[...,0]
    direct=take(fixed)-choices[None]
    by_parent=changes.reshape(8,3,128,8,12).mean((1,3)).transpose(1,0,2)
    matrices=np.concatenate([by_parent,by_parent[:,:1]-by_parent[:,1:]],axis=1)
    matrices=np.concatenate([matrices.mean(2,keepdims=True),matrices],axis=2)
    ci=intervals(matrices)
    pairs,summary=[],[]
    for j in range(15):
        for t in range(13):
            x=matrices[:,j,t]
            pairs.append(dict(tick=t-1,model=names0[j] if j<8 else names0[0],
                    comparison="gn" if j<8 else names0[j-7],parents=128,
                    mean=x.mean(),low=ci[0,j,t],high=ci[1,j,t],
                    win=int((x< -1.e-8).sum()),loss=int((x>1.e-8).sum())))
    for j,key in enumerate(names):
        for t in range(-1,12):
            sl=slice(None) if t<0 else slice(t,t+1)
            diff=changes[j,:,sl]
            nominal=proxy[j,:,sl]
            mismatch=(np.sign(diff)!=np.sign(nominal))&(abs(diff)>1.e-8)&(abs(nominal)>1.e-8)
            summary.append(dict(model=key,tick=t,decisions=diff.size,
                changed=int((act[j,:,sl]!=gn[:,sl]).sum()),improved=int((diff< -1.e-8).sum()),
                harmed=int((diff>1.e-8).sum()),over1=int((diff>1.).sum()),worst=diff.max(),
                actual=diff.mean(),follow=nominal.mean(),fixed=direct[j,:,sl].mean(),
                opposite=int(mismatch.sum()),abs_proxy_gap=abs(diff-nominal).mean()))
    table("labels_pairs",pairs,write)
    table("labels_summary",summary,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    score(cli.parse_args().write)
