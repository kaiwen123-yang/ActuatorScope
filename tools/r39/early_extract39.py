"""Precompute the repeated early-decision queries. The object is not given to this graph."""
from base39 import *
from jobs39 import job,run
import early_features39 as features
import early_data39 as data


def graph():
    for tag in (*data.TRAIN,*data.ALL):
        inputs=[features.core.MODELS/"locked.json",data.files(tag)[-1]]
        if tag in data.TRAIN:
            inputs.append(OUT/"state/delayloop.report.json")
        else:
            inputs.append(data.SPLIT)
        yield job(tag,["early_features39.py",tag],features.files(tag),pool="gpu",
               sources=[Path(data.__file__),Path(__file__),Path(features.dynamics.__file__)],inputs=inputs)


if __name__=="__main__":
    run("earlyfeatures",graph(),dict(cpu=1,gpu=3),reserve=20700,check="--check"in sys.argv)
