"""Where do improved force tasks fail? Audit timing, response signs, and the original 24-row criterion."""
from kv_predict import training_arrays,KV_SEEDS,RFILES
from mx_flow import Task,DIR,verify,verify_graph,result
from mx_kvmatch import NAMES
from dx_contactctl import joint_contact,DRY
from base39 import export
from pathlib import Path
import os,numpy as np
def plan():
    for k in ("kvrepeat","kvpeak","kvguard"):verify_graph(k,True)
    src=RFILES+("mx_kvpeak.py","mx_kvroll.py","mx_kvmatch.py","dx_contactctl.py","base39.py",
        DIR/"kvguard/summary/done.json",DIR/"kvrepeat/summary/done.json",DIR/"kvpeak/summary/done.json")
    return dict(summary=Task("mx_kvdiagnose.py",("summary",),files=src+
                tuple(DIR/f"kvmatch/t{i}/done.json"for i in range(72))))
def effect(x):
    current=x[...,5:,30:43].max(-2)
    return current[:,:,1:]-current[:,:,:1]
def stats(out):
    y=training_arrays("check",True)[0];truth=effect(y.astype(float))
    forecast={"physical":training_arrays("check")["trace"][None,...,:43]}
    for method,stage in (("hybrid","kvroll"),("late_mean","kvpeak"),("late_time","kvpeak")):
        forecast[method]=np.load(verify(DIR/stage/("pred_"+method))/"forecast.npz")["y"]
    rows=[]
    for name,mat in forecast.items():
        for k,s in enumerate([0]if len(mat)==1 else KV_SEEDS):
            z=effect(mat[k].astype(float))
            for key,sl in (("contact_N",slice(0,1)),("current_A",slice(1,7)),("shaft_Nm",slice(7,13))):
                d=truth[...,sl];p=z[...,sl]
                up=d>DRY;down=d<-DRY
                # Threshold is the historical qualification tolerance. No redefinition of success.
                correct=(up&(p>DRY))|(down&(p<-DRY))
                rows.append(dict(method=name,seed=s,measure=key,n=len(z),entries=d.size,
                    nonzero=int((up|down).sum()),correct=int(correct.sum()),increases=int(up.sum()),
                    missed_increases=int((up&(p<=DRY)).sum()),false_increases=int((~up&(p>DRY)).sum()),
                    effect_mae=float(abs(p-d).mean()),wrong_weight=float((abs(d)*((up|down)&~correct)).mean())))
    export(out/"signs.csv",rows)
    recorded=np.stack([np.load(verify(DIR/f"kvmatch/t{i}")/"t.npz")["y"]for i in range(72)])
    scores=[];channels=[]
    for method,base in (("shared_late","shared_stay"),("flat_late","flat_stay"),("shared_late","gru_stack")):
        a,b=[recorded[:,:,:,:,NAMES.index(k),:40]for k in (method,base)]
        for j,seed in enumerate(KV_SEEDS):
            x,v=a[:,:,:,j],b[:,:,:,j]
            flags=joint_contact(x,v)
            task=flags["task"].all(2)
            delta=(x-v)[...,16:]
            wrong=(delta>DRY).any(2)
            gross=(x[...,16:]>1.05*v[...,16:]+DRY).any(2)
            r=wrong[...,:12].any(-1);p=wrong[...,12:].any(-1)
            assert np.array_equal(task&~(r|p),flags["joint"].all(2))
            scores.append(dict(method=method,reference=base,seed=seed,n=len(a),conditions=task.size,
                task=int(task.sum()),rms_only=int((task&r&~p).sum()),peak_only=int((task&~r&p).sum()),
                both=int((task&r&p).sum()),neither=int((task&~r&~p).sum()),
                over5_with_task=int((task&gross.any(-1)).sum()),median_failed_rows=float(np.median(wrong.sum(-1)[task]))))
            for u in range(24):
                channels.append(dict(method=method,reference=base,seed=seed,axis=u%6+1,
                    measure=("current_rms_A","shaft_rms_Nm","current_peak_A","shaft_peak_Nm")[u//6],
                    task=int(task.sum()),increased=int((task&wrong[...,u]).sum()),over5=int((task&gross[...,u]).sum()),
                    worst=float(delta[...,u][task].max())))
    export(out/"drop.csv",scores);export(out/"axes.csv",channels)
    result(dict(observer_root=4030012,control_root=4030033,n_each=72,sign_rows=len(rows),control_rows=len(scores)))
if __name__=="__main__":stats(Path(os.environ["MX_OUT"]))
