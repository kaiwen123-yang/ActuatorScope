"""Execute after the original C outcomes and calibration have been signed."""
from base39 import *
from jobs39 import job,run
import coupling39 as ex
import coupling_score39 as summary
from coupling39 import BASE,POLICY,LOOP,closed

STATIC=[SRC/x for x in ("coupling39.py","coupling_score39.py","coupling_queue39.py",
            "loop39.py","control_score39.py","online39.py","joint39.py","forecast39.py")]


def graph(test=False):
    gate=[] if test else [BASE/"report/coupling_pilot.json",BASE/"report/coupling_numeric.json",
              closed.C/"review.json",closed.C/"selected.json",OUT/"state/closed.report.json"]
    alias=False if test else closed.codes("control","selected")=="strict15"
    leaders=[]
    for tag in LOOP:
        group=[]
        for name,(m,rule)in POLICY.items():
            key=tag+"_"+name
            files=ex.paths(tag,name)
            prior=[]if name=="dev"else [tag+"_dev"]
            data=list(gate)
            if m and not test:
                data.append(closed.targets("control",m,rule,tag)[1])
            if name=="selected":
                prior.append(tag+"_main")
                if alias:
                    files=files[1:]
            yield job(key,["coupling39.py",tag,name],files,deps=prior,inputs=data,
                     pool="cpu"if name=="dev"or(name=="selected"and alias)else "gpu",sources=STATIC)
            group.append(key)
        leaders.append(tag+"_metrics")
        yield job(leaders[-1],["coupling_score39.py",tag],summary.group(tag),deps=group,sources=STATIC)
    yield job("summary",["coupling_score39.py","report"],
            [BASE/"report"/("coupling_"+s)for s in ("pairs.csv","means.csv","cells.csv","check.json")],
            deps=leaders,sources=STATIC)


def verify():
    source=dict(graph(True))
    destinations=[j for v in source.values()for j in v["outputs"]]
    assert len(destinations)==len(set(destinations))==172
    assert len(source)==81 and sum(len(v["deps"])for v in source.values())==152
    print("dry",len(source),len(destinations),flush=True)


if __name__=="__main__":
    verify()
    if "test"not in sys.argv:
        run("coupling",graph(),dict(cpu=2,gpu=4),reserve=15500,check="--check"in sys.argv)
