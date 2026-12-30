"""New independently drawn development groups for the severity audit.
Uses exactly the original legal proposals and all three matched futures on both new seeds.
"""
from mx_nrdata import *
from mx_nrcost import COST_SRC
NEW=(4050041,4050042)
K=72
WIDTH=3
SIG=COST_SRC+("mx_nrcost.py",DIR/"nrcost/summary/done.json")
def nid(root,i):return f"p{root}_{i}"
def run(root,first,out):
    # index() deliberately uses all four families only for part="dev".
    old=DATA["dev"]
    try:
        DATA["dev"]=(root,K)
        block("dev",first,out)
    finally:DATA["dev"]=old
def finish():
    rows={}
    for root in NEW:
        jobs=[json.loads((dep(nid(root,i))/"result.json").read_text())for i in range(0,K,WIDTH)]
        assert sum([r["ids"]for r in jobs],[])==list(range(K))
        rows[str(root)]=dict(n=K,active=sum(r["active"]for r in jobs),runs=sum(r["calls"]for r in jobs),
                    gap=np.max([r["gap"]for r in jobs],0).tolist())
    result(dict(roots=rows,futures=3))
def plan():
    verify_graph("nrcost",True)
    assert WIDTH==BLOCK
    jobs={nid(r,i):Task("mx_nrunseen.py",(r,i),files=SIG)for i in range(0,K,WIDTH)for r in NEW}
    jobs["summary"]=Task("mx_nrunseen.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":finish()
    else:run(int(sys.argv[1]),int(sys.argv[2]),Path(os.environ["MX_OUT"]))
