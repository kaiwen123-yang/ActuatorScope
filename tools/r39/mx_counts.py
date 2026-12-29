"""Aggregate development results by parent, never by the number of overlapping time steps."""
import numpy as np
import json,csv,os,sys
from pathlib import Path
from collections import defaultdict
from mx_flow import dep,result
from mx_policy import GROUPS
from base39 import export

BURDEN=[f"{stage}_{x}{i}_{metric}" for stage in ("win","all") for x in ("I","T")
         for i in range(1,7) for metric in ("rms","peak")]
COMMON=["xyz_mm","xy_mm","z_mm","end_mm","speed","clips","sat_ms","limit_ms",
        "all_I_rms_frac","all_I_peak_frac","all_T_rms_frac","all_T_peak_frac",
        "win_I_rms_frac","win_I_peak_frac","win_T_rms_frac","win_T_peak_frac"]
FIELDS=dict(pad=["press_N","peak_N","zero_ms","prior_rms_N","estimated_N","first_peak_N"],
            brake=["stop_mm","stop1_mm","overrun_mm","settle_ms","mass_est_kg"],
            lift=["H_mae_N","lift_mm","air_N","return_N","return_table_N","peak_N","first16_table_N"],
            pull=["press_N","peak_N","min20_N","side_mm","vexit","rebound_mm","ramp_N","holdspeed"])
BASE=dict(pad="feedback",brake="gravity",lift="retain",pull="fixed")
# A change in this primary field alone is never enough to pass a joint control comparison.
MAIN=dict(pad="press_N",brake="xyz_mm",lift="xyz_mm",pull="press_N")
ALT=dict(pad="peak_N",brake="overrun_mm",lift="peak_N",pull="vexit")
CASES=dict(pad=("carry","handover"),brake=("600","350"),lift=("lower","same"),pull=("normal","drop"))

def summarize_arm(task,out):
    fields=COMMON+FIELDS[task]
    m=fields.index(MAIN[task]);p=fields.index(ALT[task])
    jobs=json.loads(os.environ["MX_DEPS"])
    table=defaultdict(dict);total=0
    for key in jobs:
        folder=dep(key)
        for path in folder.glob("p*.csv"):
            with path.open() as fp:
                for r in csv.DictReader(fp):
                    j=(r["mode"],r["case"],int(r["parent"]),float(r["mass"]),float(r["k"]))
                    assert r["policy"] not in table[j] and r["task"]==task
                    vals=np.array([float(r[h])for h in fields+BURDEN])
                    assert np.isfinite(vals).all()
                    table[j][r["policy"]]=vals
                    total+=1
    ids=sorted({k[2] for k in table})
    assert ids==list(range(len(ids)))
    assert all(set(r)==set(GROUPS[task]) for r in table.values())
    boot=np.random.default_rng(3991701).integers(len(ids),size=(8000,len(ids)))
    means=[];relations=[];parents=[];deltas={}
    for mode,case in sorted({k[:2] for k in table}):
        within=[[key for key in sorted(table) if key[:3]==(mode,case,i)] for i in ids]
        assert len(set(map(len,within)))==1 and within[0]
        a=lambda name:np.array([[table[k][name] for k in v] for v in within])
        ref=a(BASE[task])
        for name in GROUPS[task]:
            x=a(name);dx=x-ref
            means.append(dict(task=task,mode=mode,case=case,policy=name,n=len(ids),reps=x.shape[1],
                              **dict(zip(fields,x.mean((0,1))[:len(fields)]))))
            if name==BASE[task]:continue
            inc=np.any(dx[:,:,len(fields):]>1e-7,axis=2)
            large=np.any(dx[:,:,len(fields):]>.05*ref[:,:,len(fields):]+1e-7,axis=2)
            arm=((dx[:,:,m]<0)&(dx[:,:,p]<=1.e-7)&~inc)
            u=dx[:,:,m].mean(1)
            deltas[mode,case,name]=u
            ci=np.quantile(u[boot].mean(1),[.025,.975])
            relations.append(dict(task=task,mode=mode,case=case,policy=name,base=BASE[task],n=len(ids),
              field=MAIN[task],diff=u.mean(),lo=ci[0],hi=ci[1],wins=(u<0).sum(),
              second=ALT[task],auxdiff=dx[:,:,p].mean(),bad_fraction=inc.mean(),plus5=large.mean(),
              main_aux_burden=arm.mean(),worst=u.max()))
            for i in ids:
                parents.append(dict(mode=mode,case=case,policy=name,parent=i,delta=u[i],
                    second=dx[i,:,p].mean(),bad=inc[i].mean(),joint=arm[i].mean()))
    inter=[]
    a,b=CASES[task]
    for (mode,case,name),v in deltas.items():
        if case!=b:continue
        w=deltas[mode,a,name];z=v-w
        ci=np.quantile(z[boot].mean(1),[.025,.975])
        inter.append(dict(task=task,mode=mode,policy=name,base=BASE[task],field=MAIN[task],
             contrast=b+"-"+a,n=len(z),effect=z.mean(),low=ci[0],high=ci[1],strict_flip=(w*v<0).sum()))
    for k,collection in zip(("means","pairs","parents","interaction"),(means,relations,parents,inter)):
        export(out/(k+".csv"),collection)
    result(dict(n=len(ids),task=task,trajectories=total,means=len(means),pairs=len(relations)))

def summarize_axis(out):
    rows=defaultdict(list)
    for key in json.loads(os.environ["MX_DEPS"]):
        folder=dep(key)
        with (folder/"axis.csv").open() as f:
            for r in csv.DictReader(f):
                rows[float(r["noise"]),int(r["packets"]),r["policy"]].append((key,int(r["parent"]),r))
    summaries=[]
    keys="acc_upper oracle_mrad masked_mrad expected_mrad read_mrad changed rms_Nm peak_Nm masked_rms_Nm masked_peak_Nm".split()
    for (noise,packets,policy),items in sorted(rows.items()):
        assert len(set(x[:2] for x in items))==len(items)
        ref=rows[noise,packets,"direct"]
        assert [x[:2] for x in items]==[x[:2] for x in ref]
        a,b=[np.array([[float(v[2][k])for k in keys]for v in data]) for data in [items,ref]]
        d=b[:,4]-a[:,4]
        # Paired 95% normal interval on per-parent effects, descriptive only.
        sem=np.std(d,ddof=1)/np.sqrt(len(d))
        summaries.append(dict(noise=noise,packets=packets,method=policy,n=len(a),
            **dict(zip(keys,a.mean(0))),improve_mrad=d.mean(),lo=d.mean()-1.96*sem,hi=d.mean()+1.96*sem,
            read_gain=(a[:,2]-a[:,4]).mean(),extra_gain=((a[:,2]-a[:,4])-(b[:,2]-b[:,4])).mean(),
            different=np.mean([x[2]["prefix"]!=y[2]["prefix"]for x,y in zip(items,ref)]),
            more=np.mean((a[:,6:8]>b[:,6:8]+1.e-7).any(1))))
    export(out/"axis_summary.csv",summaries)
    result(dict(n=len(items),rows=len(summaries)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="axis":summarize_axis(out)
    else:summarize_arm(sys.argv[1],out)
