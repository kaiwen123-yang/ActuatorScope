"""Fit an inner response surrogate separately for each observation law, before deployment."""
import os,sys,json
from pathlib import Path
import numpy as np
import torch
from mx_flow import Task,DIR,dep,result,verify_graph,verify
from base39 import export
from mx_jxscore import load_net,JS_FILES
from jx_state import J_SEEDS,setup
from dx_separate import slow_lp,branches_b
from dx_surrogate import sur_inputs,infer_coefficients,sur_views,new_kernel,FIT_SUR_FILES
from dx_factordata import fa_parts
from mx_dxswitch import switch_tasks
from dx_switch import learn_sensor
from dx_duoscore import ridge_predict_d
from dx_duonet import flatten_data,tens
from dx_banked import BANK_FILES
from dx_replan import RC_FILES
ROLES=("local","linear","gru","plug","fuse","fuse_fx","gru_fx")
CAL_FILES=tuple(dict.fromkeys(FIT_SUR_FILES+BANK_FILES+RC_FILES+JS_FILES+
            ("mx_jxscore.py",DIR/"jxscore/summary/done.json",DIR/"dxswitch/summary/done.json")))
def base_law(role,d,net):
    if role=="local":return d["aux"][...,23].astype(float)
    if role=="linear":return ridge_predict_d(d,"ridge_split",net)[0][...,0]
    with torch.no_grad():
        a=flatten_data(tens(d,"cpu"))
        return net.observe(a)[0].numpy()[...,0].reshape(d["x"].shape[:-1]).astype(float)

def train_control(role,out):
    setup(42110)
    if role=="linear":net=dict(np.load(verify(DIR/"dxoctfit/ridge_split")/"packet.npz"))
    else:net=None if role=="local"else load_net(role,J_SEEDS[0])
    fields=[];observations=[];tag=[]
    for k in fa_parts("fit"):
        d=branches_b(k)
        p=verify(DIR/"dxfactordata"/k,False)
        with np.load(p/"truth.npz")as f:
            y=f["state"][...,0].astype(float);tag.extend(f["meta"][:,0,0].tolist())
        z=base_law(role,d,net)
        local=d["aux"][...,23].astype(float)
        sensor=local+np.maximum(0.,slow_lp(z-local))
        fields.append(sur_inputs(d["static"][...,20:54,0].astype(float),y[...,20:54]))
        observations.append(sensor[...,20:54])
    assert tag==list(range(512))
    design=np.concatenate(fields);goals=np.concatenate(observations)
    fits=infer_coefficients((design,goals))
    save(out/"params.npz",**fits)
    for k in ("effects","level"):new_kernel(tuple(fits[k]))
    result(dict(method=role,n=len(tag),weights={k:v.tolist()for k,v in fits.items()},seed=42101 if role not in ("local","linear")else 0))
def common(out):
    raw=np.concatenate([np.load(verify(DIR/"dxswitch"/k)/"bank.npz")["history"]for k in switch_tasks("fit")])
    # No test driver families and no outputs of the previous B readout in A.
    x=raw[np.arange(len(raw))%4<2]
    assert x.shape==(144,2,3,9,56)
    center,scale,coef=learn_sensor(x[...,:52],"hybrid",4)
    response=(x[:,0,2,5:,6]-x[:,0,1,5:,6])*.22/.32
    save(out/"detector.npz",center=center,scale=scale,coef=coef,rate=np.asarray(response.mean()))
    result(dict(train=4019591,parents=len(x),n_inputs=52,probe_types=2,gains=[0.,-.16,.16],rate=float(response.mean())))
def plan():
    for k in ("jxfit","dxswitch","dxfactordata"):verify_graph(k,True)
    jobs={k:Task("mx_jxcal.py",(k,),files=CAL_FILES)for k in (*ROLES,"sensor")}
    jobs["summary"]=Task("mx_jxcal.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="sensor":common(out)
    elif k=="summary":result(dict(transfer_train=4019471,summary={r:json.loads((dep(r)/"result.json").read_text())for r in (*ROLES,"sensor")}))
    else:train_control(k,out)
