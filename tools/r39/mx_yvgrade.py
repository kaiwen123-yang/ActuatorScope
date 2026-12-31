"""Trial count is never used in place of independent parent count."""
from mx_yvexec import *
from mx_ylgrade import paired,groups,scorevals
from dx_contactctl import joint_contact
from mx_yuvariance import divide
from itertools import combinations
SECONDARY=(("shifted","expanded"),("shifted","averaged"),("shifted","wa"),("shifted","small"))
PAIRS=(("shifted","coarse"),*SECONDARY,("expanded","coarse"),("coarse","wa"),("averaged","coarse"),("small","coarse"))
def plan():
    f=SOURCE+("mx_yvgrade.py","mx_ylgrade.py","mx_yuvariance.py","mx_qxscore.py","qx_stats.py",
        DIR/"yvexec/summary/done.json")
    f+=tuple(DIR/"yvexec"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_yvgrade.py",files=f)}
def summarize(out):
    a=packseq([dict(np.load(verify(DIR/"yvexec"/tag(r,i))/"repeated.npz"))for r,i in POP])
    y=a["y"];n=len(y);assert y.shape==(144,3,10,2,len(LABELS),40)
    scores=[];pairs=[];across=[];panels=[]
    for name,s in (("initial",slice(0,2)),("extra",slice(2,10)),("all",slice(0,10))):
        v=y[:,:,s].reshape(n,3,-1,len(LABELS),40)
        p,u,b=paired(POP,v,LABELS,PAIRS,SECONDARY,None,67951)
        scores.extend(dict(subset=name,**r)for r in u)
        pairs.extend(dict(subset=name,**r)for r in b)
    pred=joint_contact(y,y[:,:,:,:,:1]);valid=pred["joint"];bad=pred["over5"]
    strict=valid.all((1,3));counts=strict.sum(1)
    slots=np.arange(10)
    for j,k in enumerate(LABELS[1:],1):
        # Every two-suffix subset gets equal weight. Order has no influence on this curve.
        two=[]
        for i,l in combinations(slots,2):
            obs=valid[...,j][:,:,[i,l],:].reshape(n,3,4)
            v,d,g=divide(obs);two.append(d)
        weight=np.stack(two).mean(0)
        for label,I in groups(POP):
            hist=counts[I,j];M=len(I)
            original=strict[I,:2,j].all(-1);beyond=strict[I,2:,j].all(-1)
            row=dict(group=label,method=k,n=M,cell=float(valid[I,...,j].mean()),individual=int(valid[I,...,j].sum()),
                 full=int((hist==10).sum()),ever=int((hist>0).sum()),two=int(original.sum()),other=int(beyond.sum()),
                 lost_extra=int((original&~beyond).sum()),only_extra=int((~original&beyond).sum()),
                 over5=int(bad[I,...,j].any((1,2,3)).sum()),
                 observer=float(weight[I,0].mean()),future=float(weight[I,1].mean()),density=float(weight[I,2].mean()))
            avg=hist*(hist-1)/90.
            row["average_two"]=float(avg.mean())
            assert abs(row["cell"]-row["average_two"]-weight[I].sum(-1).mean())<1.e-12
            across.append(row)
            from math import comb
            for size in range(1,11):
                prob=np.array([comb(int(h),size)/comb(10,size)for h in hist])
                panels.append(dict(group=label,method=k,n=M,required=size,rate=prob.mean(),expected=prob.sum(),
                  given_first=int(strict[I,:size,j].all(-1).sum())))
    for key,z in (("scores",scores),("pairs",pairs),("repeat",across),("curve",panels)):export(out/(key+".csv"),z)
    result(dict(n=n,methods=len(LABELS),roots=ROOTS,grids=60,all=int(np.prod(y.shape[:-1])),
                comparisons=len(pairs),selections=45))
if __name__=="__main__":summarize(Path(os.environ["MX_OUT"]))
