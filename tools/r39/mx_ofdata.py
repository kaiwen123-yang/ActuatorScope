"""Untouched development groups for incremental B prediction, using NR paired commands."""
import mx_nrdata as nr
from mx_nrdata import *
ROOTS=(4060011,4060012)
OF_INPUT=FILES+("mx_nrdata.py",)
def key(r,j):return f"p{r}_{j}"
def load_b(r,truth=False):
    blocks=[]
    for j in range(0,72,BLOCK):
        with np.load(verify(DIR/"ofdata"/key(r,j),False)/("truth.npz"if truth else"legal.npz"))as f:
            blocks.append(dict(f))
    return {k:np.concatenate([b[k]for b in blocks])for k in blocks[0]}
def close_of():
    rows={}
    for r in ROOTS:
        t=[json.loads((dep(key(r,i))/"result.json").read_text())for i in range(0,72,BLOCK)]
        assert sum((a["ids"]for a in t),[])==list(range(72))
        rows[str(r)]=dict(n=72,calls=sum(a["calls"]for a in t),active=sum(a["active"]for a in t),
                           gap=np.max([a["gap"]for a in t],axis=0).tolist())
    result(dict(roots=rows,commands=NAMES,futures=3))
def plan():
    jobs={key(r,i):Task("mx_ofdata.py",(r,i),files=OF_INPUT)for r in ROOTS for i in range(0,72,BLOCK)}
    jobs["summary"]=Task("mx_ofdata.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    if sys.argv[1]=="summary":close_of()
    else:
        nr.DATA["dev"]=(int(sys.argv[1]),72)
        nr.block("dev",int(sys.argv[2]),Path(os.environ["MX_OUT"]))
