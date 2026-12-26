"""A finite U control and independent replay queue. No deadlines and no hardware access."""
import sys
from core38 import D,DOC,SEEDS,write,read
from queue38 import add,test
from after38 import wait_stage,run
from program_control38 import JOBS
from program_data38 import LOOP,KINDS
from program_replay38 import TABLES


def graph():
    g={}
    shared=("program_data38.py","program_mechanics38.py","program_observer38.py","program_score38.py",
            "program_predict38.py","latent38.cu","latent_risk_fit38.py","latent_swap38.py","latent_planner38.py",
            "latent_predict38.py","latent_observer38.py","horizon_train38.py","horizon_feedback38.py",
            "direction38.py","closed38.py","planner38.py")
    refs=(*shared,"program_control38.py","control_audit38.py")
    add(g,"up_cpilot",["program_control38.py","pilot"],["program/results/control_pilot.json"],
        ["up_report","up_recorded"],gpu=4800,ram=4000,sources=shared)
    add(g,"up_lpilot",["program_replay38.py","pilot"],["program/results/replay_pilot.json"],
        ["up_cpilot"],gpu=4800,ram=4000,sources=refs)
    runs=[]
    for rule,m in JOBS:
        prefix=f"{rule}_{m}"
        files=[f"program/control/{prefix}_{tag}_{kind}.{s}" for tag in LOOP for kind in KINDS
               for s in ("npz","json")]
        key="up_run_"+prefix
        add(g,key,["program_control38.py",rule,m],[*files,"program/control/"+prefix+".json"],
            ["up_lpilot"],cpu=2,gpu=5500,ram=5200,disk=120,sources=shared)
        runs.append(key)
    add(g,"up_seal",["program_control38.py","lock"],["program/control/locked.json"],runs,ram=3600,sources=shared)
    audit=[]
    for tag in LOOP:
        for kind in KINDS:
            key="up_replay_"+tag+"_"+kind
            files=[f"program/control/ledger/{tag}_{kind}.{s}"for s in ("npz","json")]
            add(g,key,["program_replay38.py",tag,kind],files,["up_seal"],
                cpu=3,ram=3600,disk=90,sources=refs)
            audit.append(key)
    add(g,"up_totals",["program_replay38.py","report"],["program/results/"+k+".csv"for k in TABLES]+[
        "program/results/control_result.json"],audit,ram=4200,disk=12,sources=refs)
    old={**read(DOC/"program_forecast.json"),**read(DOC/"program_training.json")}
    print(len(g),test({**old,**g})-test(old))
    write(DOC/"program_control.json",g)


if __name__=="__main__":
    if sys.argv[1]=="graph":
        graph()
    else:
        if len(sys.argv)>1:
            wait_stage(sys.argv[1])
        run("chain38.py","after","program_forecast","program_control","--slots","6")
