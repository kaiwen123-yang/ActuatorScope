"""Risk confusion under six decision-directed unit probes. Always show the base rate and both errors."""
from mx_yafactor import *
from mx_yadirect import bound
def matrix_score(x,truth,P):
    pred=x@P[...,:6];actual=truth@P[...,:6];out={}
    for label,ids in (("all",slice(6,30)),("rms",slice(6,18)),("peak",slice(18,30)),("first",[6,12,18,24])):
        a=pred[...,ids,:].max(-2);b=actual[...,ids,:].max(-2)
        for j,eps in enumerate((1.e-7,1.e-6,1.e-5)):
            y=b>eps;x=a>eps
            tabs=dict(tp=x&y,tn=~x&~y,fp=x&~y,fn=~x&y,inc=y,claim=x,error=x!=y)
            for k,v in tabs.items():out[f"{label}_{j}_{k}"]=av(v)
    return out
def main(k,j,out):
    m,*_=bound(read,scope=matrix_score)(k,j)
    np.savez(out/"signs.npz",**{n+"."+k:v for n,a in m.items()for k,v in a.items()})
    result(dict(split=k,start=j,n=N))
def plan():
    q={}
    for k,j in blocks():
        x=key(k,j);f=F0+("mx_yafactor.py",DIR/"yafactor"/x/"done.json")
        q[x]=Task("mx_yarisk.py",(k,j),files=f)
    q["summary"]=Task("mx_yarisk.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[]
        for k,(_,n)in GROUP.items():
            a=[dict(np.load(dep(key(k,j))/"signs.npz"))for t,j in blocks()if t==k]
            for g,ids in splits(k,n).items():
                groups={}
                for f in a[0]:
                    name,r=f.split(".");label,h,c=r.split("_")
                    groups.setdefault((name,label,int(h)),{})[c]=float(np.concatenate([v[f]for v in a])[ids].mean())
                for (name,label,h),d in groups.items():
                    p=d["inc"];q=d["claim"]
                    assert abs(d["fn"]+d["fp"]-d["error"])<1.e-9
                    rows.append(dict(split=k,group=g,method=name,bundle=label,eps=(1.e-7,1.e-6,1.e-5)[h],
                     parents=len(ids),directions=len(ids)*24,**d,miss=d["fn"]/p if p else "",
                     false_alarm=d["fp"]/(1.-p)if p<1. else "",risk_if_clear=d["fn"]/(1.-q)if q<1. else "",
                     balanced=.5*(d["fn"]/p+d["fp"]/(1.-p))if 0.<p<1. else ""))
        export(out/"confusion.csv",rows);result(dict(rows=len(rows),parents=600))
    else:main(sys.argv[1],int(sys.argv[2]),out)
