"""Keep the system as axis zero during equipment subset selection. Preserve the old signed inputs."""
from mx_vmbound import *
def plan():
    f=("mx_vmbound.py",DIR/"vmbound/summary/done.json",*(DIR/"vmbound"/which(r,j)/"done.json"for r,j in pieces()))
    return {"summary":Task("mx_vmcorrect.py",files=f)}
def grade(out):
    parts=[verify(DIR/"vmbound"/which(r,j))for r,j in pieces()]
    q=np.concatenate([np.load(p/"metrics.npz")["y"]for p in parts]).reshape(-1,32,8,2,4)
    rows=[]
    for label in ("primary","interior","endpoints","shift","extra"):
        for name,I in (("all",slice(None)),(str(ROOTS[0]),slice(0,COUNT)),(str(ROOTS[1]),slice(COUNT,None))):
            for j,t in enumerate((5,7)):
                z=np.take(q[I],GROUP[label],axis=1)[:,:,:,j];v=z[...,2];change=z[...,3]>0
                assert v.shape==((2*COUNT if name=="all"else COUNT),len(GROUP[label]),8)
                rows.append(dict(group=label,panel=name,packet=t,parents=len(v),total=v.size,
                        changed=int(change.sum()),possible=int((v>1.e-9).sum()),possible_parents=int((v>1.e-9).any((1,2)).sum()),
                        capped=int(((v<=1.e-9)&change).sum()),static_gap_mrad=z[...,0].mean(),
                        posterior_gap_mrad=z[...,1].mean(),upper_mrad=v.mean(),max_mrad=v.max()))
    export(out/"bounds.csv",rows)
    result(dict(n=len(q),prefixes=len(q)*256,gap=max(json.loads((p/"result.json").read_text())["gap"]for p in parts)))

if __name__=="__main__":grade(Path(os.environ["MX_OUT"]))
