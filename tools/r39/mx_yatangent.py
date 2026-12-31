"""Spot-check the emitted-command operator on fixed stored histories."""
from mx_yameter import (FILES,DIR,verify,dep,Task,Path,os,sys,np,panel,
    load_control,weigh,ensemble,models,source,result,export)
CASES=(("fit",0),("fit",54),("dev",2),("dev",3))
def plan():
    a=tuple(DIR/"zsdata"/("p"+source(k,j))/"done.json"for k,j in CASES)
    return {"check":Task("mx_yatangent.py",files=FILES+a)}
if __name__=="__main__":
    m=load_control(["fuse"]);w=weigh()[0][0];n=ensemble("joint");reader=models("tangent")
    rows=[]
    for k,j in CASES:
        z,tests,clipped=panel(k,j,m,w,n,reader,True)
        u=np.array(tests).reshape(-1,3)
        assert len(u)+clipped==12 and len(u)>0
        assert max(abs(z["K"][:,:6,49:]).ravel())<1.e-8
        rows.append(dict(group=k,j=j,n=len(u),clipped=clipped,median=np.max(u[:,0]),q95=np.max(u[:,1]),worst=np.max(u[:,2])))
    export(Path(os.environ["MX_OUT"])/"checks.csv",rows)
    result(dict(checks=sum(v["n"]for v in rows),clipped=sum(v["clipped"]for v in rows),
          median=max(v["median"]for v in rows),q95=max(v["q95"]for v in rows),worst=max(v["worst"]for v in rows)))
