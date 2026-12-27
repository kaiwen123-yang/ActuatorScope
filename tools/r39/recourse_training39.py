"""Condition on the old T development trajectories before evaluating new histories."""
from base39 import *
from jobs39 import job,run
import recourse_data39 as d
import recourse_plant39 as sim


def training():
    for tag in d.TRAIN:
        yield job(tag,["recourse_plant39.py","update",tag],d.representations(tag,"post"),
                  sources=[Path(d.__file__),Path(__file__)],pool="gpu",inputs=[d.representations(tag,"input")[1],
                       sim.files(tag)[2],d.calibration(tag)[-1],OUT/"state/dualtotals.report.json"])


if __name__=="__main__":
    run("recoursehistory",training(),dict(cpu=1,gpu=2),reserve=20200,check="--check"in sys.argv)
