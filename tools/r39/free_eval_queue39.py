"""The calibrated contact readout is kept behind the current-prediction lock."""
from base39 import *
from jobs39 import job,run
import free_data39 as d
import free_fit39 as fit
import free_score39 as score
import free_sense39 as sense

STATIC=[SRC/("free_"+m+"39.py")for m in ("eval_queue","data","fit","score","sense")]


def graph():
    refs=[fit.LOCK,OUT/"state/freefit.report.json"]
    yield job("gain",["free_score39.py","fit"],[score.GAINS],inputs=refs,sources=STATIC)
    yield job("score",["free_score39.py","score"],
           [score.R/f"free_{key}.csv"for key in ("seed","records","summary")]+[score.R/"free_review.json"],
           deps=["gain"],sources=[*STATIC,SRC/"quiet39.py",SRC/"omx39.py"],
           inputs=[*refs,OUT/"quiet/quiet_selection.json",OUT/"omx/locked.json"])
    keys=[]
    for a in d.AXES:
        for s in SEEDS:
            key=a+"_"+str(s)
            keys.append(key)
            yield job(key,["free_sense39.py",a,s],sense.files(a,s),inputs=refs,sources=STATIC)
    yield job("responses",["free_sense39.py","summary"],
          [score.R/u for u in ("free_response.csv","free_responses.csv","free_sensitivity.json")],
          deps=keys,sources=STATIC)


if __name__=="__main__":
    run("freeeval",graph(),dict(cpu=5,gpu=1),check="--check"in sys.argv)
