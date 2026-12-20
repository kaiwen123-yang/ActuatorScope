"""Recompute supplemental tables from anonymous simulation decisions and traces."""
import argparse
import json
import numpy as np
from p17_score import OUT,ROOT,TEST,load,hash_file,put,contrast,risk


def check(panels,write):
    gates=[]
    cases=[]
    decoders=[]
    pairs=[]
    meta=json.loads((OUT/"p17_readout.json").read_text())
    assert meta["sha"]==hash_file(OUT/"p17_readout.npz")
    assert meta["training_root"]==15121901 and meta["parents"]==1024
    assert len(meta["weights"])==13 and all(w["code"]==hash_file(ROOT/"tools/p17_readout.py")
                                            for w in meta["weights"])
    import hashlib
    lock={k:v for k,v in meta.items() if k not in ("sha","lock")}
    assert hashlib.sha256((json.dumps(lock,sort_keys=True,indent=2)+"\n").encode()).hexdigest()==meta["lock"]
    with np.load(OUT/"p17_cases.npz",allow_pickle=False) as traces, \
            np.load(OUT/"p17_gate.npz",allow_pickle=False) as gate, \
            np.load(OUT/"p17_readout.npz",allow_pickle=False) as decoder:
        for name,z in panels.items():
            costs=z["cost"]
            y,g=costs[:,0],costs[:,4]
            delta=g-y
            x=gate[name]
            assert x.shape==(len(y),6) and np.isfinite(x).all()
            np.testing.assert_array_equal(z["pairs"][:,[0,4],0],x[:,[1,3]])
            for key,use in [("half",x[:,2]<=x[:,0]*.5),("quarter",x[:,2]<=x[:,0]*.25),
                            ("three_quarters",x[:,2]<=x[:,0]*.75),("clock",x[:,4]==1),
                            ("fine",x[:,5]<.0002),("all",np.ones(len(g),bool))]:
                selected=np.where(use,g,y)
                # Expected uniform switching at the same within-task count, without outcome selection.
                freq=use.reshape(-1,4,8).mean((0,2))
                expected=freq[np.arange(len(g))//8%4]*delta
                gates.append(dict(panel=name,rule=key,admitted=int(use.sum()),n=len(g),
                                  random_expected=expected.mean(),**contrast(selected-y),**risk(selected,y)))
            for label,i in [("win",delta.argmin()),("loss",delta.argmax())]:
                key=f"{name}_{label}"
                u=traces[key+"_a"]
                tr=traces[key+"_y"]
                r=traces[key+"_ref"]
                assert tr.shape==(14,200) and u.shape==(14,12)
                np.testing.assert_array_equal(u[:,0],np.tile(np.arange(7),2))
                np.testing.assert_array_equal(tr[:7,:17],tr[7:,:17])
                a,b=z["pairs"][i,[0,4],0]//7
                np.testing.assert_array_equal(u[[a,7+b]],z["pairs"][i,[0,4]]//7)
                score=np.sqrt(((tr-r)**2).mean(1))*1000
                base,first,late,both=score[[a,b,7+a,7+b]]
                np.testing.assert_allclose([base,both],[y[i],g[i]],rtol=0,atol=1e-10)
                cases.append(dict(panel=name,case=label,index=i,parent=i//8,slot=i%8,task=1+i//8%4,
                    a=a,b=b,gn4=base,first_grid=first,then_grid=late,grid=both,
                    first_delta=first-base,continuation_delta=late-base,
                    interaction=both-first-late+base,total=both-base))
            np.testing.assert_array_equal(z["inputs"],decoder[name+"_inputs"])
            h=decoder[name+"_hit"]
            assert h.shape==(len(y),13,4) and h.dtype==bool
            for j,w in enumerate(meta["weights"]):
                decoders.append(dict(panel=name,method=w["kind"],seed=w["seed"],n=len(y),
                    params=w["parameters"],joint=h[:,j].all(1).mean(),
                    **dict(zip(("lag","filter","speed","accel"),h[:,j].mean(0)))))
            groups={k:h[:,[j for j,w in enumerate(meta["weights"]) if w["kind"]==k]]
                    for k in dict.fromkeys(w["kind"] for w in meta["weights"])}
            groups["grid"]=z["hit"][:,4:5]
            for key,val in groups.items():
                m=val.mean(1)
                decoders.append(dict(panel=name,method=key,seed="mean",n=len(y),params="",
                    joint=val.all(2).mean(),**dict(zip(("lag","filter","speed","accel"),m.mean(0)))))
                if key=="cnn_diff":
                    continue
                for j,metric in enumerate(["lag","filter","speed","accel","joint"]):
                    def rate(v):
                        return (v.all(2) if j==4 else v[:,:,j]).mean(1)
                    pairs.append(dict(panel=name,a="cnn_diff",b=key,metric=metric,
                                      **contrast(rate(groups["cnn_diff"])-rate(val))))
    for key,rows in [("gate",gates),("cases",cases),("readout",decoders),("readout_pairs",pairs)]:
        put(key,rows,write)


def fusion(panels,write):
    rows=[]
    meta=json.loads((OUT/"p17_fusion.json").read_text())
    assert meta["sha"]==hash_file(OUT/"p17_fusion.npz")
    assert meta["src"]==hash_file(ROOT/"tools/p17_fusion.py")
    assert meta["cpp"]==hash_file(ROOT/"tools/deploy/p17_fusion.cpp")
    assert meta["lock"]==json.loads((OUT/"p17_readout.json").read_text())["lock"]
    assert meta["rules"]==["diff","rotated","plain"]
    with np.load(OUT/"p17_fusion.npz",allow_pickle=False) as f:
        for name in ("validation","nominal","both"):
            z=panels[name]
            np.testing.assert_array_equal(z["inputs"],f[name+"_inputs"])
            y=f[name+"_cost"]
            a=f[name+"_action"]
            assert y.shape==(2048,3) and a.shape==(2048,3,12)
            assert np.isfinite(y).all() and a.max()<7
            same=(a==z["pairs"][:,4:5]//7).all(2)
            np.testing.assert_allclose(y[same],np.broadcast_to(z["cost"][:,4:5],y.shape)[same],
                                       rtol=0,atol=1e-10)
            for j,method in enumerate(meta["rules"]):
                refs={"gn4":z["cost"][:,0],"grid":z["cost"][:,4]}
                if not j:
                    refs.update(rotated=y[:,1],plain=y[:,2])
                for key,ref in refs.items():
                    rows.append(dict(panel=name,method=method,ref=key,rms=y[:,j].mean(),
                        changed_vs_grid=int((~same[:,j]).sum()),**contrast(y[:,j]-ref),**risk(y[:,j],ref)))
    put("fusion",rows,write)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--no-fusion",action="store_true")
    args=cli.parse_args()
    data={p:load(p) for p in TEST}
    check(data,args.write)
    if not args.no_fusion:
        fusion(data,args.write)
