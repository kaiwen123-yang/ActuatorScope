"""Both independent and previous development cases. All control decisions precede scoring."""
from yi_decide import *
def work(r,j,out):
    setup(66532);start=time.perf_counter();net=load("joint","cuda");proof=[]
    with torch.no_grad():
        for h in range(j,j+4*STEP,STEP):
            d,v=inputs(r,j,h);fn=which(r,h)+".npz"
            y,s=programs(d,v,r,h,net)
            if r in FIRST:
                q=dict(np.load(verify(DIR/"yeact"/which(r,j))/fn))
                s["checks"]=replay(q,y)
            proof.append(s);np.savez(out/fn,**y)
    result(dict(root=r,j=j,n=4*STEP,gap=max(x["gap"]for x in proof),identity=sum(x["checks"]for x in proof),
        stamps=proof,memory=torch.cuda.max_memory_allocated()/1.e6,seconds=time.perf_counter()-start))
def plan():
    q={which(r,j):Task("mx_yiact.py",(r,j),files=EF+assets(r,j),gpu=12800)for r,j in blocks()}
    q["summary"]=Task("mx_yiact.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in blocks()]
        result(dict(n=sum(v["n"]for v in a),gap=max(v["gap"]for v in a),memory=max(v["memory"]for v in a),
              identity=sum(v["identity"]for v in a)))
    else:work(int(sys.argv[1]),int(sys.argv[2]),out)
