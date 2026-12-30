"""Stress every repeated success of the prospectively fixed joint-smooth strategy.
This is conditional testing, not a new independent population.
"""
from mx_nrconfirm import *
import csv
def passed():
    p=verify(DIR/"nrconfirm/summary")/"cases.csv"
    with p.open()as f:return [(int(q["root"]),int(q["parent"]))for q in csv.DictReader(f)if q["method"]=="joint"]
def label(k,r):return f"c{k}_{r}"
def test(root,i,r,out):
    m=load_control(["fuse"]);w=weigh();s=sw_sample(root,i)
    d=np.load(verify(DIR/"nrconfirm"/job(root,i,"d"))/"plans.npz")
    reports=[];details=[];hi=0.
    for j in range(3):
        for sub in (2,4):
            b=capture(s,m,w[j][0],root,i,np.zeros((44,6)),r,sub)
            q=capture(s,m,w[j][0],root,i,d["moves"][j,4],r,sub)
            detail,gap=paired(b,q);hi=max(hi,float(gap.max()))
            if sub==2:np.testing.assert_array_equal(q["cmd"][:25],d["cmd"][j])
            reports.append([b["scores"],q["scores"]]);details.append(detail)
    save(out/"pair.npz",y=np.array(reports).reshape(3,2,2,41),parts=np.array(details).reshape(3,2,12,10))
    result(dict(root=root,parent=i,rep=r,gap=hi))
def grade_proof(out):
    rows=[];axes=[]
    for k,(root,i)in enumerate(passed()):
        data=pack([dict(np.load(dep(label(k,r))/"pair.npz"))for r in range(2,18)])
        ref=data["y"][...,0,:40];a=data["y"][...,1,:40];d=a-ref
        z=joint_contact(a,ref);diag=diagnostic(data["parts"],ref,a)
        w=z["joint"].all((1,2))
        rows.append(dict(root=root,parent=i,n=len(w),force=int(z["force"].all((1,2)).sum()),task=int(z["task"].all((1,2)).sum()),
              joint=int(w.sum()),large=int((w&(-d[...,1]>.01).all((1,2))).sum()),min_gain_N=-d[...,1].max(),mean_gain_N=-d[...,1].mean(),
              rms_failed=int((d[...,16:28]>DRY).any((1,2,3)).sum()),peak_failed=int((d[...,28:40]>DRY).any((1,2,3)).sum()),
              over5=int(z["over5"].any((1,2)).sum())))
        for j in range(12):
            axes.append(dict(root=root,parent=i,axis=1+j%6,quantity=("current","shaft")[j//6],
                 **{key:int(val[...,j].sum())for key,val in diag.items()}))
    export(out/"cases.csv",rows);export(out/"axes.csv",axes)
    result(dict(n=len(rows),runs=192*len(rows),futures=16))
def plan():
    verify_graph("nrconfirm",True)
    files=ARM_FILES+("mx_nrconfirm.py",DIR/"nrconfirm/summary/done.json")
    tasks={label(k,r):Task("mx_nrproof.py",(root,i,r),files=files+(DIR/"nrconfirm"/job(root,i,"d")/"done.json",))
           for r in range(2,18)for k,(root,i)in enumerate(passed())}
    tasks["summary"]=Task("mx_nrproof.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade_proof(out)
    else:test(*map(int,sys.argv[1:]),out)
