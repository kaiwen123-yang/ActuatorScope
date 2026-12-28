"""Readback of development arm indicators and held-group masks. No device calls."""
import argparse
import csv
from pathlib import Path
import numpy as np

from arm_stopping39 import piper, nist, Kinematics, evaluate, measure, sha
from arm_public39 import records, laser_rows, evaluate as mass_scores


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(args):
    assert sha(args.h/"dev108/SHA256SUMS")=="a470742b3e67e587d5ee6bbf9c51a4bc34c742e296ba96b84747a61ae49b5198"
    assert sha(args.public/"SHA256SUMS")=="03aaa307714d0519789d986817a8ea0eb3d9ceb33e9803d3c2e65c71ec0f5afb"
    kin = Kinematics(args.h)
    ref = rows(args.output/"arm_stopping.csv")
    assert len(ref)==336
    coverage = rows(args.output/"arm_stopping_counts.csv")
    assert len(coverage)==102
    # Recompute a causal view from a prefix alone. No records after submission.
    for path in sorted((args.h/"dev108/validation").glob("*/command.npz")):
        with np.load(path,allow_pickle=False) as d:
            t = d["t_ns"]*1e-9
            i = len(t)//2
            q = d["q_rad"]
            u = d["goal_rad"]
            goal = u[i].copy()
            sub = float(d["submitted_ns"][i]*1e-9)
            z = measure("piper",sub,goal,(t[:i], q[:i],u[:i]))
            q[i:] += 5
            u[i:] -= 3
            zz = measure("piper",sub,goal,(t[:i],q[:i],u[:i]))
            np.testing.assert_array_equal(z[0],zz[0])
    for tag,total in (("hold",37),("early2",37),("early4",37),("next",5062),("UR5_NIST",347)):
        cases, counts = nist(args.public) if tag=="UR5_NIST" else piper(args.h,tag)
        assert sum(n for p,_,_,n in counts if p=="validation")==total
        assert len(cases)==sum(n for *_,n in counts)
        calc = evaluate(cases,tag,None if tag=="UR5_NIST" else kin)
        trusted=[r for r in ref if r["task"]==tag]
        assert len(calc)==len(trusted)
        for a,b in zip(calc,trusted):
            for k,v in a.items():
                if isinstance(v,str):
                    assert v==b[k]
                else:
                    np.testing.assert_allclose(v,float(b[k]),atol=1.e-9,rtol=1.e-9)
            assert a["train_files"] == (15 if tag=="UR5_NIST" else 80)
        print(tag, len(calc), total, "passed")
    laser=list(laser_rows(args.laser))
    assert sum(r["points"] for r in laser)==1216
    measured=rows(args.output/"arm_laser.csv")
    for a,b in zip(laser,measured):
        assert a["robot"]==b["robot"] and a["sha256"]==b["sha256"]
        np.testing.assert_allclose(a["mean_mm"],float(b["mean_mm"]))
    x,weight,stats=records(args.public)
    predicted=list(mass_scores(x,weight))
    tab=rows(args.output/"arm_franka_mass.csv")
    assert len(predicted)==len(tab)==210
    for a,b in zip(predicted,tab):
        assert a["inputs"]==b["inputs"] and a["windows"]==b["windows"]
        np.testing.assert_allclose(a["mae_g"],float(b["mae_g"]),atol=1e-9)
    for feature in ("pose","torque","angle_gap","all"):
        scores=[]
        for win in ("1","2","3","12"):
            subset=[r for r in tab if r["inputs"]==feature and r["windows"]==win]
            assert len(set(r["held_g"] for r in subset))==5
            scores.append(np.mean([float(r["mae_g"])for r in subset]))
        print(feature,np.round(scores,3))
    assert len(rows(args.output/"arm_franka_twist.csv"))==35
    length=rows(args.output/"arm_franka_time.csv")
    assert len(length)==1200
    assert all(float(v["mae_g"])>=0 for v in length)
    print("Franka rows and repeats", stats[:,:2].sum(0), "grid only", len(laser))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("h","public","laser","output"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    assert __debug__
    verify(args)
