"""Use six CPU processes; training only reads causal telemetry and non-contact current targets."""
from base39 import *
import free_data39 as data
import free_fit39 as train
from free_data39 import NETS,LINEAR,AXES,ROOT,INNER
from jobs39 import job,run


def graph():
    signature=read(ROOT/"report/free_pilot.json")
    assert signature["inputs"]==sha(data.META) and signature["sources"]==train.source()
    refs=[data.META,data.DATA,ROOT/"report/free_pilot.json"]
    ids=[]
    for fold in INNER:
        for a,m,s in data.options():
            key=data.prefix(a,m,s,fold)
            yield job(key,["free_fit39.py",a,m,s,fold],data.paths(a,m,s,fold),
                        sources=[SRC/"free_data39.py",SRC/"free_queue39.py"],
                        inputs=refs[:1]+refs[2:])
            ids.append(key)
    assert len(ids)==270
    yield job("frozen",["free_fit39.py","lock"],[train.LOCK,ROOT/"report/free_models.csv"],
             sources=[SRC/"free_data39.py",SRC/"free_queue39.py"],inputs=refs,deps=ids)


if __name__=="__main__":
    run("freefit",graph(),dict(cpu=6,gpu=1),check="--check"in sys.argv)
