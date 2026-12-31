"""Fixed early-bank commands replayed on the two previously declared timing witnesses."""
from mx_zipre import *
from mx_zghold import EXAMPLES,START,node,TEST
COMPARE=("hold","L0","L1","L5","nominal1","pre0","pre1","pre2","best1")
def block(r,i,k,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    selected=np.load(verify(DIR/"zipre"/tag(r,i))/"moves.npz")["u"]
    old=np.load(verify(DIR/"zghold"/node(r,i,k))/"extended.npz")["y"]
    groups=[];count=0
    for rep in range(k,k+8):
        cells=[]
        for j,w in enumerate(ws):
            for den in (2,4):
                memo={};scores=[]
                for t in COMPARE[4:]:
                    z=selected[j,ALL.index(t)-len(ROWS)]
                    if not z.any():
                        scores.append(old[rep-k,len(cells),0]);continue
                    key=z.tobytes()
                    if key not in memo:
                        memo[key]=episode(s,m,w[0],r,i,0,wrap(z),rep=rep,sub=den)["y"];count+=1
                    scores.append(memo[key])
                cells.append(scores)
        groups.append(cells)
    y=np.concatenate([old[:,:,[TEST.index(t)for t in COMPARE[:4]]],np.asarray(groups)],2)
    assert np.isfinite(y).all()
    np.savez(out/"evaluation.npz",y=y);result(dict(calls=count))
def finish(out):
    rows=[];calls=0
    for r,i in EXAMPLES:
        p=[dep(node(r,i,k))for k in START]
        y=np.concatenate([np.load(t/"evaluation.npz")["y"]for t in p])
        calls+=sum(json.loads((t/"result.json").read_text())["calls"]for t in p)
        z=joint_contact(y,y[:,:,:1])
        for j,t in enumerate(COMPARE):
            gain=y[:,:,0,1]-y[:,:,j,1]
            rows.append(dict(root=r,i=i,method=t,n=len(y),task=int(z["task"][:,:,j].all(1).sum()),
                  joint=int(z["joint"][:,:,j].all(1).sum()),large=int((z["joint"][:,:,j]&(gain>.01)).all(1).sum()),
                  high=int(z["over5"][:,:,j].any(1).sum()),mean_N=gain.mean(),min_N=gain.min()))
    export(out/"validation.csv",rows);result(dict(parents=2,selected=True,calls=calls,draws=64))
def plan():
    jobs={}
    for r,i in EXAMPLES:
        for k in START:
            f=IFILES+("mx_zghold.py",DIR/"zipre"/tag(r,i)/"done.json",DIR/"zghold"/node(r,i,k)/"done.json")
            jobs[node(r,i,k)]=Task("mx_zihold.py",(r,i,k),files=f)
    jobs["summary"]=Task("mx_zihold.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":finish(out)
    else:block(*map(int,sys.argv[1:]),out)
