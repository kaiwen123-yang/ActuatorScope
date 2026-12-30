"""Explicit magnitude study. Route is the primary, no change to the independent budget replication."""
from of_router import *
def plan():
    verify_graph("ofbranch",True)
    jobs={task(k,s):Task("mx_ofrouter.py",(k,s),files=RFILES,gpu=4100)for s in ROUTE_SEEDS for k in MIX}
    jobs["summary"]=Task("mx_ofrouter.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":
        fits=[json.loads((dep(task(k,s))/"result.json").read_text())for k in MIX for s in ROUTE_SEEDS]
        result(dict(method="route",models=fits,training=4050011,targets=["tail","rise","fall"]))
    else:train_route(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
