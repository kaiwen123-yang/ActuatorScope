"""Finite M forecast and reference queue, signed against the training and input stages."""
import sys
from core38 import DOC,D,read,write
from after38 import wait_stage
import memory_queue38 as mq
from queue38 import add,test
import memory_predict38 as pred
import memory_score38 as score
from memory_data38 import S,TEST
from closed38 import export


def graph():
    g={}
    shared=(*mq.SOURCES,"memory_data38.py","memory_train38.py","program_predict38.py","transfer38.py")
    keys=[f"mm_train_{m}_{s}"for m,s in pred.fit.FIT]
    add(g,"mm_pred_pilot",["memory_predict38.py","test"],["memory/results/prediction_pilot.json"],
         keys,cpu=1,gpu=4900,ram=4100,sources=shared)
    fore=[]
    for m,s in pred.TASKS:
        tag=f"{m}_{s}"
        key="mm_predict_"+tag
        outputs=[str(pred.output(m,s,q).relative_to(D))for q in (*TEST,*pred.real.wave.WAVES)]
        add(g,key,["memory_predict38.py",m,str(s)],[*outputs,f"memory/pred/{tag}.json"],
            ["mm_pred_pilot"],gpu=5700,ram=4900,disk=280,sources=shared)
        fore.append(key)
    add(g,"mm_pred_lock",["memory_predict38.py","lock"],["memory/pred/locked.json"],fore,ram=4100,sources=shared)
    extra=(*shared,"memory_predict38.py","program_score38.py","program_report38.py","score38.py","latent_score38.py",
           "real_calibrate38.py","forecast_audit38.py","closed38.py")
    refs=[]
    for tag in TEST:
        name="mm_reference_"+tag
        add(g,name,["memory_score38.py",tag],["memory/results/actual_"+tag+"."+k for k in ("npz","json")],
                ["mm_pred_lock"],cpu=3,ram=4200,disk=130,sources=extra)
        refs.append(name)
    add(g,"mm_ak",["memory_score38.py","recorded"],["memory/pred/calibrated_"+wave+".npz"
           for wave in pred.real.wave.WAVES]+["memory/results/"+x for x in ("ak_lock.json","recorded.json","memory_ak.csv")],
           ["mm_pred_lock"],ram=4400,disk=50,sources=extra)
    add(g,"mm_measures",["memory_score38.py","score"],["memory/results/"+k+".csv"for k in score.TABLES]+
          ["memory/results/scores.json"],refs,cpu=2,ram=7600,disk=56,sources=extra)
    old=read(DOC/"memory_training.json")
    print(len(g),test({**old,**g})-test(old))
    write(DOC/"memory_forecast.json",g)


def training_report():
    mq.verify("memory_training")
    weights=[]
    steps=[]
    for m,s in pred.fit.FIT:
        p=pred.fit.model_file(m,s)
        r=read(p.with_suffix(".json"))
        assert pred.digest(m,s)==r["model"] and len(r["curve"])==12
        weights.append(dict(model=m,seed=s,initial=r["recipe"]["initial"],initial_method=r["recipe"]["initial_model"],
                final=r["model"],resume=r["resume"],seconds=r["curve"][-1]["elapsed"],
                parameters=r["parameters"],steps=r["steps"],peak_mib=r["peak_mib"]))
        for k,q in enumerate(r["curve"],1):
            assert k==q["epoch"]
            line=dict(model=m,seed=s,epoch=k,seconds=q["elapsed"])
            for group in ("train","valid"):
                fields=r["fields"]+(["grad"]if group=="train"else [])
                line.update(zip([group+"_"+key for key in fields],q[group],strict=True))
            steps.append(line)
    assert len(steps)==216 and len({a["final"]for a in weights})==18
    for s in pred.SEEDS:
        chosen=[a for a in weights if a["seed"]==s and a["initial_method"]=="drive"]
        assert len(chosen)==4 and len({a["initial"]for a in chosen})==1
    export(S/"memory_models.csv",weights)
    export(S/"memory_curves.csv",steps)
    print("verified training",len(weights),len(steps),flush=True)


def go():
    training_report()
    assert read(S/"distinct.json")["new"]==6144
    mq.run("memory_forecast",6)


if __name__=="__main__":
    if sys.argv[1]=="graph":
        graph()
    elif sys.argv[1]=="after":
        for stage in sys.argv[2:]:
            wait_stage(stage)
        go()
    elif sys.argv[1]=="run":
        go()
    elif sys.argv[1]=="fits":
        training_report()
    else:
        raise ValueError(sys.argv[1])
