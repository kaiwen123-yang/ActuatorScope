"""On exactly the DX82 parents, keep the running controller and remove privileged dynamics from the planner."""
import json,os,sys,time
from pathlib import Path
import numpy as np
from scipy.stats import t as student
from mx_flow import Task,DIR,dep,verify,verify_graph,result
from base39 import export
from dx_duet import save
from dx_multinoise import MN_N,MN_SEED,worlds_mn,run_mn,JOINT_FACTORS,direction_programs
from dx_replan import control_origin
from dx_contactctl import joint_contact
from dx_switch import sw_sample
from jx_control import CTRL_FILES,compute_bank,STYLES
from dx_contact import plant

BR_FIELDS=("true_nominal","true_stacked","estimated_nominal","estimated_mean","estimated_stacked","estimated_stack_one","masked_stacked","known_gain")
BR_FILES=tuple(dict.fromkeys(CTRL_FILES+("mx_dxmultinoise.py",DIR/"dxmultinoise/summary/done.json")))
def decision(seed,i,bundle):
    models,fn,slope=bundle
    # The first affected interval begins at 1000 ms. Only observations up to 950 ms are used here.
    sample=sw_sample(seed,i)
    m,off,adj,commands=control_origin(sample,models[0],"positive")
    bank,details,_,time_ms=compute_bank((m,off,adj),fn,slope)
    assert bank.shape==(3,4,44,6)and not bank[:,:,:5].any()
    return dict(bank=bank,prefix=commands,ms=time_ms,details=details)

def apply(i,out):
    design=dict(np.load(dep("d"+str(i))/"planned.npz"))
    bank=design["bank"]
    models=direction_programs()[0]
    truth=i//12%3
    archived=np.load(verify(DIR/"dxmultinoise"/f"t{i}")/"scores.npz")["y"]
    oracle=np.load(verify(DIR/"dxmultinoise"/f"d{i}")/"decision.npz")["edit"]
    empty=np.zeros((44,6))
    scores=[];flags=[];chosen=[];calls=0;gaps=[]
    for k,scene in enumerate(worlds_mn(MN_SEED,i,True)):
        for j,sub in enumerate((2,4)):
            original,pre,info=run_mn(scene,models,JOINT_FACTORS[truth],empty,sub)
            np.testing.assert_array_equal(original,archived[k,j,0])
            if sub==2:np.testing.assert_array_equal(pre[:20],design["prefix"])
            options=[oracle[0],oracle[5],*bank[info],bank[0,2],bank[truth,2]]
            active=[abs(x).max()>1.e-10 for x in options]
            output=[original];memo={}
            for a,p in enumerate(options):
                sig=p.tobytes()
                if not active[a]:v=original.copy()
                else:
                    if sig not in memo:
                        v,wire,measured=run_mn(scene,models,JOINT_FACTORS[truth],p,sub)
                        np.testing.assert_array_equal(wire,pre)
                        assert measured==info
                        memo[sig]=v
                        calls+=1
                    v=memo[sig]
                output.append(v)
            calls+=1
            for a,b in ((1,1),(2,6)):
                gap=float(abs(output[a]-archived[k,j,b]).max());gaps.append(gap)
                assert gap<1.e-10,gap
            scores.append(output);flags.append(active);chosen.append(info)
    plant.robot.cache_clear()
    v=np.array(scores).reshape(2,2,9,40)
    assert np.isfinite(v).all()
    save(out/"paired.npz",y=v,chosen=np.array(chosen).reshape(2,2),moved=np.asarray(flags).reshape(2,2,8))
    result(dict(i=i,executions=calls,maximum=max(gaps)))

def summarize(out):
    items=[dict(np.load(dep(f"v{i}")/"paired.npz"))for i in range(MN_N)]
    rows=[];tests=[];pairs=[];vectors=[]
    y=np.stack([r["y"]for r in items]);base=y[:,:,:,0]
    move=np.stack([r["moved"]for r in items])
    selection=np.stack([r["chosen"]for r in items])
    np.testing.assert_array_equal(selection[:,0],selection[:,1])
    for j,k in enumerate(BR_FIELDS):
        v=y[:,:,:,j+1]
        q=joint_contact(v,base)
        accepted=q["joint"].all(2);task=q["task"].all(2)
        over=q["burden"].any(2)
        good=accepted&((v-base)[...,1]<-.01).all(2)
        rows.append(dict(policy=k,privileged=int(j<2 or j==7),n=len(y),conditions=int(accepted.size),
                  nonzero=int(move[:,:,:,j].all((1,2)).sum()),task=int(task.sum()),joint=int(accepted.sum()),
                  repeat=int(accepted.all(1).sum()),large=int(good.sum()),large_both=int(good.all(1).sum()),
                  burden=int(over.sum()),over5=int(q["over5"].any(2).sum()),gain_full_N=(base-v)[...,0].mean(),
                  gain_slide_N=(base-v)[...,1].mean(),peak_delta_N=(v-base)[...,4].mean()))
        vectors.append(np.column_stack((task.mean(1),accepted.mean(1),accepted.all(1),over.mean(1),
                         (v-base)[...,1].mean((1,2)))))
    assert rows[0]["joint"]==21 and rows[1]["joint"]==40
    for i,j in ((4,1),(4,2),(4,3),(4,5),(4,6),(7,4)):
        for l,m in enumerate(("task","joint","repeated","burden","slide_N")):
            tests.append((dict(policy=BR_FIELDS[i],reference=BR_FIELDS[j],metric=m),vectors[i][:,l]-vectors[j][:,l]))
    for r,d in tests:
        h=student.ppf(1-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**r,n=len(d),delta=d.mean(),lo=d.mean()-h,hi=d.mean()+h))
    for name,table in (("summary",rows),("pairs",pairs)):export(out/(name+".csv"),table)
    info=[json.loads((dep(f"v{i}")/"result.json").read_text())for i in range(MN_N)]
    result(dict(root=MN_SEED,n=MN_N,tests=len(tests),new_runs=sum(q["executions"]for q in info),
            max_archive_difference=max(q["maximum"]for q in info),gain_identified=int((selection[:,0,0]==np.arange(MN_N)//12).sum())))
def plan():
    for k in ("jxcal2","dxmultinoise"):verify_graph(k,True)
    jobs={f"d{i}":Task("mx_jxbridge.py",("design",i),files=BR_FILES)for i in range(MN_N)}
    for i in range(MN_N):jobs[f"v{i}"]=Task("mx_jxbridge.py",("verify",i),(f"d{i}",),files=(
           DIR/"dxmultinoise"/f"d{i}"/"done.json",DIR/"dxmultinoise"/f"t{i}"/"done.json"))
    jobs["summary"]=Task("mx_jxbridge.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":summarize(out)
    elif k=="design":
        i=int(sys.argv[2]);d=decision(MN_SEED,i,direction_programs())
        save(out/"planned.npz",**d);result(dict(i=i,ms=d["ms"]))
    else:apply(int(sys.argv[2]),out)
