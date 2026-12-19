"""Recompute P16-C simulator diagnostics from released outcomes, without private states."""
import argparse
import hashlib
import math
import json
from pathlib import Path
import numpy as np
from p15_tables import OUT, hash_file, intervals
from p16_tables import table
from p16_static import sets

ROOT=OUT.parent
METHODS=("gn4","C2","C3","C4","C3_one","C3_four")


def check():
    file=OUT/"p16_shadow.npz"
    meta=json.loads(file.with_suffix(".json").read_text())
    cfg=meta["config"]
    assert not cfg["hardware"] and not cfg["timed"] and cfg["root"]==16000101
    assert meta["sha"]==hash_file(file) and meta["replay"] and meta["parents"]==32
    assert cfg["methods"]==list(METHODS) and cfg["streams"]==[1,2,4]
    for name,digest in cfg["source"].items():
        paths=[p for p in (ROOT/"tools"/name, ROOT/"tools/deploy"/name) if p.exists()]
        assert len(paths)==1,name
        # Linux receipts record the LF source bytes. Git can check out the
        # two pre-P13 translation units with CRLF on Windows.
        content=paths[0].read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha256(content).hexdigest()==digest,name
    with np.load(file,allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    act,gn,own,y,q,p,ch=[data[k] for k in ("acts","local","choices","tracking","q","opening","changes")]
    assert act.shape==gn.shape==(256,6,12) and own.shape==(256,6,12,5)
    assert q.shape==(256,7) and ch.shape==(256,6,12,2)
    assert p.shape==(256,5,7) and y.shape==(256,6) and data["nodes"].shape==(256,)
    assert all(np.isfinite(v).all() for v in data.values())
    assert (act>=0).all() and (act<7).all()
    assert 0<=ch.min() and ch.max()<=56 and (ch[:,:,:,1]<=ch[:,:,:,0]).all()
    assert (ch[:,:,-1]==0).all()
    np.testing.assert_array_equal(act[:,0],gn[:,0])
    np.testing.assert_array_equal(act[:,1:,0],p.argmin(2))
    np.testing.assert_array_equal(own[:,:,-1],np.broadcast_to(own[:,:,-1,:1],own[:,:,-1].shape))
    r=np.arange(len(y))
    for j in range(1,len(METHODS)):
        np.testing.assert_array_equal(act[:,j],own[:,j,:,j-1])
        for k in range(j):
            same=(act[:,j]==act[:,k]).all(1)
            np.testing.assert_array_equal(y[same,j],y[same,k])
    for key in ("q","follow"):
        np.testing.assert_allclose(data[key][r,act[:,0,0]],y[:,0],atol=1e-9,rtol=0)
    # All controllers choose their opening before observing the next packet.
    assert ((own>=0)&(own<7)).all()
    for key in ("follow","once"):
        assert data[key].shape==q.shape
    assert np.all((data["nodes"]>=12)&(data["nodes"]<=67))
    np.testing.assert_array_equal(own[:,:,0],np.broadcast_to(own[:,:1,0],own[:,:,0].shape))
    return data


def observability(d):
    path=OUT/"p16_visible.npz"
    meta=json.loads(path.with_suffix(".json").read_text())
    assert meta["source"]==hash_file(OUT/"p16_shadow.npz")
    assert meta["code"]==hash_file(Path(__file__).with_name("p16_visible.py"))
    assert meta["sha"]==hash_file(path) and meta["replay"] and meta["root"]==16000101
    with np.load(path,allow_pickle=False) as f:
        t,w,ids,cost=(f[k] for k in ("first","timing","ids","cost"))
        np.testing.assert_array_equal(t<17,f["visible"])
    assert t.shape==(256,9) and w.shape==(256,4) and ((t>=0)&(t<=200)).all()
    np.testing.assert_allclose(cost[:,0],d["once"][ids],rtol=0,atol=1e-9)
    np.testing.assert_allclose(cost[:,1],d["q"][ids],rtol=0,atol=1e-9)
    q,y=d["q"],d["tracking"]
    regrets=q[np.arange(256),d["once"].argmin(1)]-q.min(1)
    review=[int(regrets.argmax()),int((y[:,2]-y[:,0]).argmax()),int((y[:,2]-y[:,1]).argmin())]
    np.testing.assert_array_equal(ids,review)
    large=np.ptp(q,axis=1)>1.
    records=[]
    for task,ix in sets(32):
        for horizon in (17,34,51,100,200):
            rr=t[ix,0]<horizon
            mm=t[ix,1:].min(1)<horizon
            records.append(dict(task=task,parents=len(ix)//8,episodes=len(ix),horizon_ms=horizon,
                  distinct_commands=int((w[ix,0]>1).sum()),different_drive=int((w[ix,1]<horizon).sum()),
                  different_analog=int((w[ix,2:].min(1)<horizon).sum()),
                  visible=int(rr.sum()),predicted_any=int(mm.sum()),both=int((rr&mm).sum()),
                  large=int(large[ix].sum()),large_visible=int((rr&large[ix]).sum()),
                  opening_scores_changed=int((np.abs(d["opening"][ix,1]-d["opening"][ix,2]).max(1)>1e-10).sum())))
    cases=[]
    for i in ids:
        cases.append(dict(history=i,parent=i//8,drive=(i%8)//2,side="AB"[i%2],
             drive_ms=w[i,1],analog_ms=w[i,2:].min(),packet_ms=t[i,0],model_ms=t[i,1:].min(),
             once_best=d["once"][i].argmin(),q_best=q[i].argmin(),proxy_loss=regrets[i],
             gn=y[i,0],blind=y[i,1],feedback=y[i,2],permuted=y[i,3]))
    return records,cases


def run(write):
    d=check()
    y,q,act,ch,own=[d[k] for k in ("tracking","q","acts","changes","choices")]
    # Seven fair choices at the single common opening. Oracle reads are not policies.
    initial=q[np.arange(len(q))[:,None],act[:,:,0]]
    best=q.min(1)
    rows,pairs,opening,timing=[],[],[],[]
    for task,ix in sets(32):
        n=len(ix)//8
        a=y[ix]
        base=a[:,:1]
        parent=a.reshape(n,8,6).mean(1)
        first=initial[ix].reshape(n,8,6).mean(1)
        for j,name in enumerate(METHODS):
            harm=a[:,j]-a[:,0]
            top=math.ceil(len(ix)*.01)
            rows.append(dict(task=task,policy=name,parents=n,episodes=len(ix),tracking=a[:,j].mean(),
                first_regret=(initial[ix,j]-best[ix]).mean(),changed=int((act[ix,j]!=d["local"][ix,j]).sum()),
                worse=int((harm>1e-8).sum()),better=int((harm< -1e-8).sum()),
                harm1=int((harm>1.).sum()),affected=int((harm.reshape(n,8)>1.).any(1).sum()),
                best_gain=-harm.min(),peak_harm=harm.max(),worst1=np.sort(a[:,j])[-top:].mean(),
                top_count=top,worst1_harm=np.sort(harm)[-top:].mean()))
        refs=[(2,1),(2,3),(2,4),(2,5)]+[(j,0) for j in range(1,6)]
        for label,value in (("all_ticks",parent),("opening_then_gn",first)):
            z=np.stack([value[:,i]-value[:,j] for i,j in refs],1)
            lo,hi=intervals(z)
            for k,(i,j) in enumerate(refs):
                v=z[:,k]
                loo=(v.sum()-v)/(n-1)
                pairs.append(dict(task=task,quantity=label,method=METHODS[i],control=METHODS[j],
                         parents=n,mean=v.mean(),low95=lo[k],high95=hi[k],better=int((v< -1e-8).sum()),
                         worse=int((v>1e-8).sum()),loo_min=loo.min(),loo_max=loo.max()))
        for name in ("follow","once","q"):
            aidx=d[name][ix].argmin(1)
            loss=q[ix,aidx]-best[ix]
            opening.append(dict(task=task,proxy=name,parents=n,episodes=len(ix),
                       mean=loss.mean(),over1=int((loss>1.).sum()),max_loss=loss.max(),
                       changed=int((aidx!=act[ix,0,0]).sum()),gn_room=(base[:,0]-best[ix]).mean(),
                       fixed_plan_rms=d["fixed"][ix].mean()))
        # Always use the same GN4 prefixes when comparing hypothetical decisions here.
        for k in range(12):
            h=ch[ix,0,k]
            v=own[ix,0,k]
            timing.append(dict(task=task,tick=k,parents=n,episodes=len(ix),queries=56*len(ix) if k<11 else 0,
                      changed_pair=h[:,0].sum(),changed_next_first=h[:,1].sum(),
                      changed_current=int((v[:,1]!=v[:,0]).sum()),
                      versus_wrong=int((v[:,1]!=v[:,2]).sum()),
                      versus_one=int((v[:,1]!=v[:,3]).sum()),versus_four=int((v[:,1]!=v[:,4]).sum())))
    # Additional attribution, not a stopping criterion. Hold all GN4 prefixes
    # fixed for change counts. Paired full-episode costs always use own feedback.
    diagnostic=[]
    for task, ix in sets(32):
        for j in (0,1,3,4,5):
            d0=initial[ix,2]-initial[ix,j]
            full=y[ix,2]-y[ix,j]
            ch0=(act[ix,2,0]!=act[ix,j,0])
            different=(act[ix,2]!=act[ix,j])
            assert np.all(abs(d0[~ch0])<1e-9)
            assert np.all(abs(full[~different.any(1)])<1e-9)
            diagnostic.append(dict(task=task,method=METHODS[2],control=METHODS[j],episodes=len(ix),
                opening_changed=int(ch0.sum()),opening_better=int((d0< -1e-8).sum()),
                opening_worse=int((d0>1e-8).sum()),any_changed=int(different.any(1).sum()),
                all_better=int((full< -1e-8).sum()),all_worse=int((full>1e-8).sum()),
                net_gain=float(np.maximum(-full,0).mean()),net_harm=float(np.maximum(full,0).mean()),
                harm_gt1=int((full>1).sum()),gain_gt1=int((full< -1).sum()),max_harm=full.max(),
                max_gain=-full.min()))
    windows,cases=observability(d)
    for k,records in (("visibility",windows),("examples",cases),("shadow_attribution",diagnostic),("shadow_summary",rows),("shadow_pairs",pairs),("shadow_oracle",opening),
                      ("shadow_steps",timing)):
        table(k,records,write)
    print("PASS",len(q)*6,"episodes",act.size,"decision positions",int(d["nodes"].sum()),"prefixes")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--write",action="store_true")
    run(p.parse_args().write)
