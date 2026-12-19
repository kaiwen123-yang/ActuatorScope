"""Check the released P16 statistics and their links to the original P15 choices."""
import csv
import math
from p15_tables import OUT
from p13_verify import run


def rows(key):
    with (OUT/(key+".csv")).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def compare():
    old={(r["panel"],r["task"],r["name"]):r for r in rows("p15_depth_summary")}
    count=0
    for r in rows("p16_static"):
        src=old[r["panel"],r["task"],r["name"]]
        for field in ("regret","effect","position","energy","spread","all_miss","agree_miss","worst1"):
            assert math.isclose(float(r[field]),float(src[field]),abs_tol=1e-8,rel_tol=1e-8)
            count+=1
    assert count==640
    for r in rows("p16_static_runs"):
        assert r["final_mismatch"]=="0"
    print("PASS",count,"P15/P16 static fields and exact 49-plan selection")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    for script in ("p16_static","p16_feedback_score","p16_shadow_score"):
        run("tools/"+script+".py")
    run("tools/p16_shadow_score.py --repeat")
    compare()
