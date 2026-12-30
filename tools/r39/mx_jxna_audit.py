"""Independent entry-point parity and measurement-channel sensitivity for the published validation trajectories.
Reference telemetry is a counterfactual stress test only. No physical channels from future rows are shifted.
"""
import contextlib,io,sys,os
from pathlib import Path
from mx_jxofficial import api,manifest,RELEASE,SOURCE,BLOBS,MIRROR,UP_DIR
from mx_jxomxscore import metric,FIELDS
from mx_jxomxfit2 import finite_center,parent
from mx_flow import Task,DIR,verify,verify_graph,result
from jx_omx import get_split,mapped,nine,OO,OMX_SEEDS,OMX_FILES,export
import numpy as np
import torch
NAC_FILES=OMX_FILES+("mx_jxofficial.py","mx_jxomxfit.py","mx_jxomxfit2.py","mx_jxomxscore.py",
          DIR/"jxofficial/official/done.json",DIR/"jxomxscore/summary/done.json",RELEASE,*[UP_DIR/f for f in BLOBS])

def main(out):
    parent.setup(42200)
    _,inf,cfg,net,weights,norm=api()
    import jax.numpy as jnp
    # Run the original CLI parser and main function on one file per axis.
    files=manifest();data,truth=get_split("dev")
    c=data["rec"]
    original=np.load(verify(DIR/"jxofficial/official")/"prediction.npz")["force"]
    gaps=[]
    for i in (96,98,100):
        dest=out/f"cli_{i}.npz"
        old=sys.argv[:]
        try:
            sys.argv=["infer_actuator.py","--robot","omx","--checkpoint",str(RELEASE),"--config",str(SOURCE),
                     "--force_only","--csv",str(MIRROR/files[i]),"--out",str(dest)]
            with contextlib.redirect_stdout(io.StringIO()):inf.main()
        finally:sys.argv=old
        with np.load(dest)as a:
            gaps.append(float(abs(a["force_pred"]-original[c==i]).max()))
            np.testing.assert_allclose(a["force_gt"],truth["force"][c==i],atol=1.e-5)
    assert max(gaps)<1.e-5,gaps
    forward,_=inf._build_force_only(net,cfg,norm,"omx")
    def estimate(x):
        rows=[]
        for i in range(96,108):
            xb=x[c==i]
            padded=np.zeros((800,36),dtype="f");padded[:len(xb)]=xb
            y=forward(weights,jnp.zeros((8,36),dtype=jnp.float32),jnp.asarray(padded))[1]
            rows.append(np.asarray(y[:len(xb)]))
        return np.concatenate(rows)
    idx=np.concatenate([np.flatnonzero(c==i)for i in (*range(102,108),*range(96,102))])
    assert np.array_equal(data["at"][idx],data["at"])
    output=[];actual=[];detail=[]
    for tag,span in (("original",None),("exchange_temperature",slice(25,30)),
                     ("exchange_voltage",slice(20,25)),("exchange_both",slice(20,30))):
        x=data["x"].copy()
        if span is not None:x[:,span]=x[idx,span]
        forecast={"NeuralActuator":estimate(x)[None]}
        if tag=="original":actual.append(float(abs(forecast["NeuralActuator"][0]-original).max()))
        for k in ("informed","project","linked","linked_noenv"):
            trials=[]
            for s in OMX_SEEDS:
                rec=verify(DIR/"jxomxfit2"/parent.jx_name(k,s))
                with np.load(rec/"training.npz")as u:stats=u["mean"],u["std"]
                obs=nine(data,finite_center(mapped(dict(data,x=x)),stats)[0])
                model=parent.Head(k)
                model.load_state_dict(torch.load(rec/"model.pt",map_location="cpu",weights_only=True));model.eval()
                with torch.no_grad():
                    prediction=torch.cat([model(torch.tensor(obs[j:j+768]),torch.tensor(data["P"][j:j+768]))[0]
                            for j in range(0,len(x),768)]).numpy()
                trials.append(prediction)
            forecast[k]=np.stack(trials)
            if tag=="original" or k=="linked_noenv":
                prev=np.load(verify(DIR/"jxomxfit2"/k)/"estimate.npz")["force"]
                actual.append(float(abs(prev-forecast[k]).max()))
        for k,v in forecast.items():
            per=[]
            for i in range(96,102):
                z=np.mean([metric(truth["force"][c==i],p[c==i].astype(float),p[c==i+6].astype(float))for p in v],0)
                per.append(z)
                detail.append(dict(mode=tag,model=k,direction=files[i].split("/")[-3],**dict(zip(FIELDS,z))))
            output.append(dict(mode=tag,model=k,n=6,**dict(zip(FIELDS,np.mean(per,0)))))
    assert max(actual)<2.e-5,actual
    export(out/"summary.csv",output);export(out/"directions.csv",detail)
    result(dict(cli_records=3,cli_gap=max(gaps),max_reproduction=max(actual),metric="current force, base coordinates",
                 frames=len(c),test_files=0,swap="same row of paired trace, counterfactual only"))

def plan():
    verify_graph("jxomxscore",True)
    return {"summary":Task("mx_jxna_audit.py",files=NAC_FILES,cpu=3)}
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
