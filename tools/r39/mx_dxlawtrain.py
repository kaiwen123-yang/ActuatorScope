"""Fixed-size, fixed-end training across matched branches."""
from dx_lawnet import *

def plan():
    verify_graph("dxforkforce",True)
    jobs={f"{k}_{s}":Task("mx_dxlawtrain.py",(k,s),files=LAWFILES,gpu=4900)for s in LAW_SEEDS for k in LAW_MODELS}
    jobs["summary"]=Task("mx_dxlawtrain.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    tag=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if tag=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text())for k in json.loads(os.environ["MX_DEPS"])]
        assert len(rows)==len(LAW_MODELS)*len(LAW_SEEDS)and all(r["n"]==STEPS_L for r in rows)
        result(dict(seeds=LAW_SEEDS,steps=STEPS_L,models=LAW_MODELS,rows=rows))
    else:train_law(tag,int(sys.argv[2]),out)
