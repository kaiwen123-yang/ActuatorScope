"""Offline P19 public result checks. No generator, lab equipment or data directory required."""
import csv
import math
import re
import statistics
from pathlib import Path
from p19_viewer import render,PAGE

ROOT=Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT/f"results/p19_{name}.csv").open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def keyed(name):
    a=rows(name)
    keys={(d["split"],int(d["first"])) for d in a}
    assert len(keys)==len(a)==56
    return keys,a


def check():
    assert __debug__, "Run without -O"
    keys,manifest=keyed("manifest")
    assert keys=={(k,i) for k,n in (("train",1024),("dev",256),("stress_ref",256),("stress",256))
                  for i in range(0,n,32)}
    for col in ("inputs","labels","check"):
        assert all(re.fullmatch("[a-f0-9]{64}",d[col]) for d in manifest)
    assert max(float(d["peak_balance_Nm"]) for d in manifest)<1e-9
    for table,failed in [("legacy_matlab",3),("matlab",0),("matlab64",0)]:
        common,items=keyed(table)
        assert keys==common
        assert sum(int(d["histories"]) for d in items)==14336
        assert sum(int(d["trajectories"]) for d in items)==100352
        assert sum(int(d["changed"]) for d in items)==0
        assert sum(int(d["passed"])==0 for d in items)==failed
        for d in items:
            peak=max(float(d[k]) for k in ("max_history","max_cut","max_terminal","max_future"))
            assert (peak<2e-8)==bool(int(d["passed"]))
    population={d["group"]:d for d in rows("population")}
    groups=("train","dev","stress_ref","stress")
    assert sum(int(population[k]["distinct_parents"]) for k in groups[:-1])==1536
    for k in groups:
        for c in ("histories","branches","gap_zero","gap_gt_1"):
            assert sum(int(population[k+"_T"+str(i)][c]) for i in range(1,5))==int(population[k][c])
    comparison=rows("convergence")
    for pair in ("solver","feedback","upgrade","reference"):
        selected={d["group"]:d for d in comparison if d["pair"]==pair}
        for key in ("branches","histories","changed","flagged","costly_changes"):
            assert sum(int(selected[k][key]) for k in groups)==int(selected["all"][key])
        assert max(float(selected[k]["q_max_mrad"]) for k in groups)==float(selected["all"]["q_max_mrad"])
    assert int(selected["all"]["flagged"])==1 and int(selected["all"]["changed"])==0
    boundary=rows("boundary")
    assert [int(d["steps"]) for d in boundary]==[128,256,512]
    assert float(boundary[0]["count_before"])>430.5>float(boundary[0]["count_after"])
    assert all(float(d["dq_mrad"])<2e-7 for d in boundary[1:])
    assert len(rows("refinement"))==83*7
    assert len(rows("bands"))==27 and PAGE.read_bytes()==render()
    for d in rows("frequency"):
        assert math.isclose(float(d["dq_pct"]),float(d["dtau_pct"]),abs_tol=1e-7)
    for d in rows("current"):
        s=2j*math.pi*float(d["hz"])
        a=1/(1+s/(2*math.pi*210))
        z=1/(1+s/(2*math.pi*420))**2
        assert math.isclose(100*abs(z-a)/abs(a),float(d["delta_pct"]),abs_tol=1e-9)
    replay=rows("order_replay")
    assert len(replay)==768
    for kind in ("rigid","three10","three30"):
        sub=[d for d in replay if d["model"]==kind]
        assert {int(d["parent"]) for d in sub}==set(range(256))
        assert all(float(d["dq_peak_mrad"])>=float(d["dq_rms_mrad"])>=0 and
                   float(d["dtau_peak_Nm"])>=float(d["dtau_rms_Nm"])>=0 for d in sub)
        print(kind,"medians (mrad, N m)",*[round(statistics.median(float(d[c]) for d in sub),6)
                                            for c in ("dq_rms_mrad","dtau_rms_Nm")])
    print("PASS 56 shard identifiers, 3 replay editions, 100352 final branches, "
          "step-size diagnostics, order and current comparisons, viewer")


if __name__=="__main__":
    check()
