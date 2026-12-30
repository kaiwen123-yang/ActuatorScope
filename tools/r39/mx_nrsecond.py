"""Independent paired-command validation and real-clock run on the second confirmation cohort."""
import mx_nrshared as first
from dataclasses import replace
from nr_shared import *
import os,sys
ROOT_SECOND=4050032
def plan():
    verify_graph("nrshared",True)
    return {k:replace(t,script="mx_nrsecond.py",
            files=t.files+("mx_nrshared.py",DIR/"nrshared/summary/done.json")if k=="timed"else ())
            for k,t in first.plan().items()}
if __name__=="__main__":
    first.SEED_C=ROOT_SECOND
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    with shared_runtime():
        if key=="timed":first.clocked(out)
        elif key=="compare":first.compare()
        elif key=="summary":first.close(out)
        else:first.rerun(int(key),out)
