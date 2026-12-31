"""Leave the controller absolutely unchanged. Score every policy with the sensor readings it actually elicited."""
from mx_ypmask import *
from yi_decide import programs,EF,torch,load
F0=tuple(dict.fromkeys(EF+FROM+("mx_ypact.py","mx_yiact.py","yi_decide.py",DIR/"ypmask/summary/done.json")))
def prepare(r,j,h):
    m=np.load(verify(DIR/"ypmask"/which(r,j))/(which(r,h)+".npz"))["mask"]
    return source(r,j,h),m
def assets(r,j):return (DIR/"ypprep"/which(r,j)/"done.json",DIR/"ypmask"/which(r,j)/"done.json")
def run(r,j,out):
    setup(67310);net=load("joint","cuda");proof=[];now=time.perf_counter()
    with torch.no_grad():
        for h in range(j,j+4*STEP,STEP):
            d,v=prepare(r,j,h);x,s=programs(d,v,r,h,net)
            np.savez(out/(which(r,h)+".npz"),**x);proof.append(s)
    result(dict(root=r,j=j,n=4*STEP,gap=max(a["gap"]for a in proof),stamps=proof,elapsed=time.perf_counter()-now,
            peak=torch.cuda.max_memory_allocated()/1.e6))
def plan():
    q={which(r,j):Task("mx_ypact.py",(r,j),files=F0+assets(r,j),gpu=13500)for r,j in pieces()}
    q["summary"]=Task("mx_ypact.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        result(dict(n=sum(v["n"]for v in a),gap=max(v["gap"]for v in a),peak=max(v["peak"]for v in a)))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
