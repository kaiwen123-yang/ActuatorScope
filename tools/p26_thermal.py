"""DaRUS identification files only. No reads of the archive validation folder."""
from pathlib import Path
import argparse,csv,hashlib,io
import numpy as np
from p26_score import table

def sample(path,v,sha):
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    a=np.loadtxt(path,delimiter=",",skiprows=1)
    assert np.isfinite(a).all() and a.shape[1]==6 and np.max(abs(np.diff(a[:,0])-.0025))<1e-7
    # Eligibility is based on backward velocity only. No post-cut rejection.
    j=np.arange(400,len(a)-80,400)
    behind=j[:,None]+np.arange(-399,1)
    old=a[behind]
    ok=np.mean(abs(old[:,:,4]),axis=1)>.8*v
    y=np.mean(abs(a[j[:,None]+np.arange(1,81),5]),axis=1)
    x=np.column_stack([np.ones(len(j))*v,a[j,0],a[j,1:4],np.mean(abs(old[:,:,5]),axis=1)])
    return x[ok],y[ok],len(j),len(a)

def regress(x,y,weight,z):
    mu=np.average(x,axis=0,weights=weight)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=weight)).clip(1e-6)
    X=(x-mu)/sd
    avg=np.average(y,weights=weight)
    beta=np.linalg.solve(X.T@(X*weight[:,None])+.002*np.eye(x.shape[1]),X.T@((y-avg)*weight))
    return (z-mu)/sd@beta+avg

def feat(x,which):
    v,t,oil,housing,ambient,last=x.T
    if which=="speed":return v[:,None]
    if which=="elapsed":w=t
    if which=="case":w=housing
    if which=="oil":w=oil
    if which=="case_ambient":w=housing-ambient
    return np.column_stack([v,w,w*w,w*v])


def run(source):
    with (source/"FILES.csv").open(encoding="utf-8-sig") as f:
        files=[r for r in csv.DictReader(f) if r["relative_path"].startswith("DaRUS-5015/v1/identification")
               and r["relative_path"].endswith(".csv")]
    assert len(files)==5
    groups={}
    for record in files:
        path=source/record["relative_path"]
        v=float(path.stem.split("=")[1].replace("p","."))
        groups[v]=sample(path,v,record["SHA256"])
    result=[]
    for test in sorted(groups):
        train=[g for v,g in groups.items() if v!=test]
        x,y=(np.concatenate([g[j] for g in train]) for j in range(2))
        z,target,all_cuts,raw=groups[test]
        w=np.concatenate([np.full(len(g[1]),.25/len(g[1])) for g in train])
        for mode in ("speed","elapsed","case","case_ambient","oil","last_second"):
            p=z[:,-1] if mode=="last_second" else regress(feat(x,mode),y,w,feat(z,mode))
            e=p-target
            result.append(dict(test_speed_rad_s=test,model=mode,rows=raw,cuts=len(target),
                     rejected_by_past=all_cuts-len(target),rmse_Nm=np.sqrt(np.mean(e**2)),
                     mae_Nm=np.mean(abs(e)),bias_Nm=e.mean(),peak_abs_Nm=np.max(abs(e))))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("public",type=Path);p.add_argument("--write",action="store_true")
    a=p.parse_args()
    table("thermal",run(a.public),a.write)
