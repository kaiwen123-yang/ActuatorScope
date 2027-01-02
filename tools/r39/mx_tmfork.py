"""All fit and calibration trajectories. No held development root is evaluated by this graph."""
from tm_program import TASKS,study,ACT,PREP,np,plant
from mx_tlroll import FILES,TOP,DIR,receipt,Task,verify,dep,result,groups,name,Path,os,sys,json,STRIDE,export
F=FILES+("mx_tmfork.py","tm_program.py","mx_tlroll.py",TOP/"experiments/r39/tm_design.md",DIR/"tlroll/summary/done.json")
def parts():return [(g,r,i)for g in ("fit","cal")for r,i in groups(g)]
def plan():
    q={name(r,i):Task("mx_tmfork.py",(g,r,i),files=F+(receipt(r,i),))for g,r,i in parts()}
    q["summary"]=Task("mx_tmfork.py",("summary",),tuple(q));return q
def get(r,j):
    with np.load(verify(DIR/"tmfork"/name(r,j))/"cost.npz")as f:return f["y"]
def run(g,r,j,out):
    costs=[];err=0.;same=0.
    with np.load(verify(receipt(r,j).parent)/"data.npz")as f:x=f["x"]
    for h in range(STRIDE):
        z=[]
        for k,t in enumerate(TASKS):
            y,m,v=study(r,j+h,g,t,not h and j%64==0)
            # Compare the issued history with the frozen observation features, after their FP32 encoding.
            a=x[h,k,:,:,:9]
            b=np.concatenate((a[...,8:14]+a[...,14:20],a[...,20:26]),-1)
            same=max(same,float(abs(m-b).max()))
            assert np.allclose(m,b,rtol=1.5e-6,atol=2.e-7)
            z.append(y);err=max(err,v)
        costs.append(z)
        plant.robot.cache_clear()
    y=np.array(costs)
    assert y.shape==(STRIDE,4,2,3,9,57)and np.isfinite(y).all()
    np.savez(out/"cost.npz",y=y)
    result(dict(group=g,r=r,j=j,n=STRIDE,actions=len(ACT),calls=STRIDE*4*2*3*9,controls_gap=err,history_gap=same,
            saturated=int((y[...,54]>0).sum()),outside=int((y[...,55]>0).sum())))
def grade(out):
    a=[json.loads((dep(name(r,j))/"result.json").read_text()) for g,r,j in parts()]
    export(out/"audit.csv",a)
    result(dict(parts=len(a),n=sum(t["n"]for t in a),calls=sum(t["calls"] for t in a),
                saturated=sum(t["saturated"]for t in a),outside=sum(t["outside"]for t in a),
                controls_gap=max(t["controls_gap"]for t in a),history_gap=max(t["history_gap"]for t in a)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),out)
