"""Data generator, shared first-48 calibration, and training teachers on disjoint roots."""
from base39 import *
from jobs39 import job,run
import alias_data39 as d
import alias_labels39 as labels
from alias_data39 import F,ALL,PILOT,TRAIN,VALID,TEST


def graph():
    a=SRC/"alias_data39.py"
    source=[SRC/"alias_queue39.py"]
    for tag in ALL:
        yield job(tag,[a.name,tag],d.paths(tag),sources=source)
    for tag in ALL:
        yield job("cal_"+tag,[a.name,"cal",tag],d.calfiles(tag),deps=[tag],pool="gpu",sources=source)
    for tag in (PILOT,*TRAIN,*VALID):
        yield job("truth_"+tag,["alias_labels39.py",tag],labels.paths(tag),deps=[tag],sources=[a,*source])
    yield job("distinct",[a.name,"split"],[F/"state/split.json"],deps=ALL,sources=source)


if __name__=="__main__":
    run("lawdata",graph(),dict(cpu=8,gpu=1),reserve=9500,check="--check"in sys.argv)
