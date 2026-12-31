"""Seal decisions and readings; the dense plant cost table is read by a separate scorer."""
from ye_price import *
def run(r,j,out):
    setup(66111);now=time.perf_counter();net=load("joint","cuda")
    audit=[]
    with torch.no_grad():
        for h in range(j,j+4*STEP,STEP):
            d=source(r,j,h);v=mask(r,j,h)
            x,a=extract(d,v,r,h,net);audit.append(a)
            np.savez(out/(which(r,h)+".npz"),**x)
    result(dict(root=r,start=j,n=4*STEP,stamps=audit,gap=max(a["error"]for a in audit),
                  prices=sum(a["prices"]for a in audit),seconds=time.perf_counter()-now,peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={which(r,j):Task("mx_yeact.py",(r,j),files=PF+signature(r,j),gpu=12300)for r,j in pieces()}
    q["summary"]=Task("mx_yeact.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(n=sum(v["n"]for v in a),gap=max(v["gap"]for v in a),peak_mb=max(v["peak_mb"]for v in a),
                      forecasts=sum(v["prices"]for v in a),nodes=16))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
