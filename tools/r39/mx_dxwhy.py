"""Dissect MX4 models on the same MX5 checkpoints, commands and physical futures. No training."""
from pathlib import Path
import json,os,sys,csv
from collections import defaultdict
from scipy.stats import t
from mx_choice import *
from mx_forkscore import read_runs
from mx_flow import Task,verify_graph
from mx_core import source_files
from mx_test import infer

BASIS=("raw","gru","transformer","hybrid","residual","attention","fonly","uonly")
PROBES=("own","recorded","repeat","last2","noinnov","nohistory")
METRICS=("q_mrad","i_A","shaft_Nm","net_N","contact_N","q_action_mrad","t_action_Nm","i_action_A")

def histories():
    ids=range(0,128,8)
    a=legal_arrays([verify(DIR/"cross"/f"p{i}") for i in ids])
    b=read_runs([verify(DIR/"cross"/f"t{i}") for i in ids])
    return a,b

@torch.no_grad()
def study(name,out):
    setup(39600)
    a,b=histories()
    x={k:torch.as_tensor(v.reshape(-1,*v.shape[2:]),device="cuda").repeat_interleave(5,0) for k,v in a.items()}
    cmd=torch.tensor(b["cmd"][:,:,1].reshape(-1,4,6),device="cuda",dtype=torch.float32)
    opt=torch.tensor(OPTIONS,device="cuda",dtype=torch.float32).repeat(128*16)
    law=opt*0.+.18
    truth=b["y"][:,:,1]
    lines=[];error=0.
    prev=np.load(verify(DIR/"cross"/("m_"+name))/"forecast.npz")["y"]
    for sid,seed in enumerate(SEEDSET):
        net=model(name,seed)
        for action in PROBES:
            tape=x["past"].clone()
            if action=="last2":tape[:,:-2]=tape[:,-2:-1].clone()
            if action=="noinnov":tape[:,:,49:]=0.
            if action=="nohistory":tape[:,:-1]=tape[:,-1:].clone()
            if action in ("recorded","repeat"):
                inp=cmd if action=="recorded" else cmd[:,:1].expand_as(cmd)
                z=infer(net,tape,x["config"],x["mat"],inp)
            else:z=calc(dict(x,past=tape),law,opt,net)[0]
            if action in ("recorded","repeat"):
                # Match future-command changes using the same first command. Recorded vs own
                # can have tiny float32/float64 differences in the already-rounded reference.
                if action=="recorded":first=z[:,0]
                else:torch.testing.assert_close(z[:,0],first,rtol=0,atol=0)
            y=z.cpu().numpy().reshape(128,16,5,4,39)
            if action=="own":
                error=max(error,float(np.max(abs(y-prev[sid,:,:,1]))))
                np.testing.assert_allclose(y,prev[sid,:,:,1],rtol=2.e-4,atol=2.e-4)
            for i,task in enumerate(TASKS):
                err=(y-truth)[:,i*4:i*4+4,:,-1,:]
                diff=err[:,:,1:]-err[:,:,:1]
                def R(v):return np.sqrt(np.mean(v*v,axis=tuple(range(1,v.ndim))))
                values=np.stack([1000*R(err[...,:6]),R(err[...,6:12]),R(err[...,12:18]),R(err[...,24]),
                       R(err[...,25]),1000*R(diff[...,:6]),R(diff[...,12:18]),R(diff[...,6:12])],1)
                for k,data in enumerate(values):
                    row=dict(task=task,name=name,seed=seed,probe=action,parent=k,**dict(zip(METRICS,data)))
                    if task=="brake":row["contact_N"]=""
                    lines.append(row)
    export(out/"parents.csv",lines)
    result(dict(rows=len(lines),max_replay_delta=error,model=name,first_checks=len(cmd)*3))

def combine(out):
    rows=[]
    for name in BASIS:
        with (dep(name)/"parents.csv").open()as f:rows+=list(csv.DictReader(f))
    pool=defaultdict(list)
    for r in rows:
        for m in METRICS:
            if r[m]!="":
                pool[r["task"],r["name"],r["probe"],m,int(r["parent"])].append(float(r[m]))
    grouped={}
    for (task,name,probe,m,i),v in pool.items():
        assert len(v)==3
        grouped.setdefault((task,name,probe,m),np.empty(128))[i]=np.mean(v)
    assert len(pool)==len(grouped)*128
    summary=[];pairs=[]
    for (task,name,probe,m),v in sorted(grouped.items()):
        summary.append(dict(task=task,model=name,probe=probe,metric=m,n=128,mean=v.mean(),p95=np.quantile(v,.95)))
        if probe!="own" and name in ("gru","raw","hybrid"):
            ref=grouped[task,name,"own",m];tag="own"
        elif probe=="own" and name in ("raw","hybrid","residual","attention"):
            ref=grouped[task,"gru",probe,m];tag="gru"
        else:continue
        d=v-ref
        pairs.append(dict(task=task,model=name,probe=probe,metric=m,reference=tag,delta=d.mean(),se=d.std(ddof=1)/np.sqrt(128),
                          lower=int((d<0).sum())))
    for r in pairs:
        w=r["se"]*t.ppf(1-.025/len(pairs),127);r.update(lo=r["delta"]-w,hi=r["delta"]+w)
    export(out/"why.csv",summary);export(out/"why_pairs.csv",pairs)
    result(dict(models=len(BASIS),pairs=len(pairs),means=len(summary),rows=len(rows),
                largest=max(json.loads((dep(m)/"result.json").read_text())["max_replay_delta"]for m in BASIS)))

def plan():
    verify_graph("cross",True);verify_graph("learn",True)
    fs=tuple(source_files())+tuple("mx_"+k+".py" for k in ("belief","linear","choice","test","train","learn",
        "fork","forkscore","pack","roll","tasks","policy"))+(DIR/"cross/summary/done.json",DIR/"learn/summary/done.json")
    jobs={m:Task("mx_dxwhy.py",(m,),files=fs,gpu=4000) for m in BASIS}
    jobs["summary"]=Task("mx_dxwhy.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    path=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":combine(path)
    else:study(sys.argv[1],path)
