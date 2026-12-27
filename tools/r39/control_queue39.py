"""Calibration, single frozen review, attribution and full control execution with recorded dependencies."""
from base39 import *
from jobs39 import job,run
import control_score39 as score
from loop39 import C, core, targets, CONDITIONS, data, LEARNED, METRICS

STATIC=[SRC/x for x in ["control_queue39.py","control_score39.py","loop39.py","online39.py","joint39.py",
                        "forecast39.py","sample39.py","choices39.py","servo39.py"]]


def graph(dry=False):
    base=[]if dry else [core.MODELS/"locked.json",data.ROOT/"split.json",OUT/"audit/online_check.json"]
    def generate(role,method,code,suffix,tags,after):
        key=f"{role}_{method}_{code}_{suffix}"
        outputs=[x for tag in tags for x in targets(role,method,code,tag)]
        return job(key,["loop39.py",role,method,code,*tags],outputs,deps=after,pool="gpu",sources=STATIC,inputs=base)
    select=[]
    for rule in LEARNED:
        item=generate("select","joint",rule,"fit",data.CAL[:4],[])
        select.append(item[0])
        yield item
    yield job("freeze",["control_score39.py","select"],[score.CHOICE,C/"selection.csv"],deps=select,sources=STATIC)
    # The actual selected rule is obtained only from the frozen receipt.
    yield job("probe",["control_queue39.py","selected"],[p for tag in data.CAL[4:]
             for p in check_targets(tag)],deps=["freeze"],pool="gpu",sources=STATIC,inputs=base)
    yield job("verify",["control_score39.py","review"],[score.REVIEW,C/"review.csv"],deps=["probe"],sources=STATIC)
    prior={t:[]for t in data.LOOP}
    for m,rule in CONDITIONS:
        for group in (0,1):
            tags=data.LOOP[group*4:group*4+4]
            deps=["verify"]
            if rule=="selected":
                deps.append(f"control_{m}_strict15_{group}")
            x=generate("control",m,rule,group,tags,deps)
            for tag in tags:
                prior[tag].append(x[0])
            yield x
    summaries=[]
    for tag in data.LOOP:
        key="report_"+tag
        summaries.append(key)
        yield job(key,["control_score39.py","summarize",tag],score.files(tag),deps=prior[tag],sources=STATIC)
    yield job("totals",["control_score39.py","report"],score.final_outputs(),deps=summaries,sources=STATIC)


def check_targets(tag):
    folder=C/"review"
    return [folder/(tag+".verified.json")]


def selected(verify=False):
    rule=read(score.CHOICE)["rule"]
    if not verify:
        score.policy.run("review","joint",rule,data.CAL[4:])
    for tag in data.CAL[4:]:
        f,p=targets("review","joint",rule,tag)
        assert sha(f)==read(p)["file"]
        link=dict(rule=rule,tag=tag,choice=sha(score.CHOICE),manifest=sha(p),data=sha(f))
        destination=check_targets(tag)[0]
        if verify:
            assert read(destination)==link
        else:
            write(destination,link)


def test():
    g=list(graph(True))
    assert len(set(k for k,v in g))==len(g)==182
    paths=set()
    keys=set()
    for key,v in g:
        assert set(v["deps"])<=keys
        assert not paths.intersection(v["outputs"])
        paths.update(v["outputs"])
        keys.add(key)
    print(len(keys),len(paths),sum(len(v["deps"])for k,v in g))
    for k in (0,8,160,500,512):
        for bad in (0,k//8,k//2,k):
            q=np.arange(512)
            zero=np.zeros(512)
            d=np.stack([zero,q<bad],1).reshape(1,512,1,2)
            x={"change":np.repeat(d,2,axis=1),"active":np.repeat(q<k,2)[None,:,None]}
            r=score.certify(x,.05/80.)
            assert r["triggers"]==k and r["failures"]==bad


if __name__=="__main__":
    if sys.argv[1:]==["selected"]:
        selected()
    elif sys.argv[1:]==["test"]:
        test()
    else:
        check="--check"in sys.argv
        run("closed",graph(),dict(cpu=4,gpu=6),reserve=10000,check=check)
        selected(True)
