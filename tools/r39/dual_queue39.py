"""Finite, restartable two-commitment graph. No test receipt before the respective lock."""
from base39 import *
import dual_data39 as data
import dual_world39 as worlds
import dual_truth39 as truth
import dual_policy39 as policy
from dual_data39 import D,CAL,TEST,TASK
from dual_world39 import MODELS
from jobs39 import job,run

CODE_SET=[SRC/("dual_"+m+"39.py")for m in ("data","world","policy","value","truth","queue")]


def common():
    return [D/"input/split.json",D/"report/dual_pilot.json",D/"report/dual_steps.json",
            D/"report/dual_policy_pilot.json",worlds.FITTED,OUT/"state/dualsplit.report.json"]


def graph(*,layout=False):
    def item(key,cmd,paths,parents=(),pool="cpu"):
        return job(key,cmd,paths,deps=parents,pool=pool,sources=CODE_SET,inputs=()if layout else common())
    ready=[]
    for tag in CAL:
        key=f"channel_{tag}"
        yield item(key,["dual_truth39.py","prefix",tag],truth.prefix(tag))
        ready.append(key)
    for tag in (*CAL,*TEST):
        for m in MODELS:
            key=f"world_{tag}_{m}"
            yield item(key,["dual_world39.py",tag,m],worlds.files(tag,m),pool="gpu")
            if tag in CAL:
                ready.append(key)
    channel_files=[policy.cfile(m,name)for m in MODELS for name in TASK]
    channel_files.extend([policy.COV,D/"report/dual_channel.csv"])
    yield item("calibration",["dual_policy39.py","channel"],channel_files,ready)
    for step in (1,2):
        keys=[]
        for tag in TEST:
            key=f"stage{step}_{tag}"
            if step==1:
                parents=[f"world_{tag}_{m}"for m in MODELS]+["calibration"]
            else:
                parents=[f"observation_{tag}"]
            out=[f for m in policy.NAMES for f in policy.files(tag,m,step)]
            yield item(key,["dual_policy39.py","stage",tag,step],out,parents)
            keys.append(key)
        lock=f"seal{step}"
        yield item(lock,["dual_policy39.py","lock",step],[truth.FIRST if step==1 else truth.SECOND],keys)
        for tag in TEST:
            if step==1:
                yield item("observation_"+tag,["dual_truth39.py","prefix",tag],truth.prefix(tag),[lock])
            else:
                yield item("reality_"+tag,["dual_truth39.py","score",tag],truth.suffix(tag),[lock])


def audit():
    g=dict(graph(layout=True))
    targets=[f for v in g.values()for f in v["outputs"]]
    assert len(targets)==len(set(targets))
    assert set(policy.NAMES)==set(MODELS)|{"sensor"}
    def preceding(k):
        steps=set()
        queue=[k]
        while queue:
            j=queue.pop()
            for v in g[j]["deps"]:
                if v not in steps:
                    steps.add(v)
                    queue.append(v)
        return steps
    for t in TEST:
        a=preceding("observation_"+t)
        b=preceding("reality_"+t)
        assert "seal1"in a and "seal2"not in a and "seal2"in b
        assert all(f"stage1_{k}"in a and f"stage2_{k}"in b for k in TEST)
        assert not any(x.startswith(("reality_","observation_"))for x in a)
    print("graph",len(g),sum(len(x["deps"])for x in g.values()),len(targets),flush=True)
    assert len(g)==147 and len(targets)==565


if __name__=="__main__":
    audit()
    if "test"not in sys.argv:
        run("dualtree",graph(),dict(cpu=5,gpu=2),reserve=12700,check="--check"in sys.argv)
