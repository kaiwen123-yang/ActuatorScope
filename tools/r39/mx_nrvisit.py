"""Convert the class ID to a rank-zero ndarray before adding the inference batch dimension."""
import mx_nrrevisit as original
from dataclasses import replace
from mx_nrrevisit import *
def numeric(*args):
    d=synthesize(*args)
    d["hyp"]=np.asarray(d["hyp"])
    return d
def configure():
    original.synthesize=numeric
def plan():
    return {k:replace(t,script="mx_nrvisit.py",files=t.files+("mx_nrrevisit.py",))for k,t in original.plan().items()}
if __name__=="__main__":
    configure();key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":collect(out)
    elif key=="plan":plan_one(int(sys.argv[2]),out)
    else:run(int(sys.argv[2]),int(sys.argv[3]),out)
