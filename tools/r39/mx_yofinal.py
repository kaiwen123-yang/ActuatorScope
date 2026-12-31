"""Separate mean, diagonal, coordinate permutation and true operating-point ablations."""
from mx_yorun import *
from mx_ylgrade import paired,diagnostics
SECONDARY=(("blend","mean"),("blend","reordered"),("blend","unweighted"),("blend","ref_wa"),
         ("match_blend","match_coarse"),("guard_blend","blend"),("guard_coarse","coarse"))
PAIRS=tuple(dict.fromkeys([("blend",q)for q in RUN if q!="blend"]+list(SECONDARY)+
          [("coarse","ref_wa"),("coarse","unweighted"),("coarse","size"),("coarse","common"),
           ("guard_coarse","ref_wa"),("guard_blend","ref_wa"),("error","mean")]))
def plan():
    f=GF+("mx_yofinal.py","mx_ylgrade.py","mx_qxscore.py","qx_stats.py",DIR/"yorun/summary/done.json")
    return {"summary":Task("mx_yofinal.py",files=f+tuple(DIR/"yorun"/tag(r,i)/"done.json"for r,i in POP))}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);fields=[]
    for r,i in POP:
        with np.load(verify(DIR/"yorun"/tag(r,i))/"scores.npz")as a:fields.append((a["y"],a["errors"]))
    y,e=map(np.stack,zip(*fields));assert np.array_equal(y[:,:,:,0],y[:,:,:,LABELS.index("zero")])
    s,u,v=paired(POP,y,LABELS,PAIRS,SECONDARY,None,67481)
    for k,q in dict(scores=u,pairs=v,**diagnostics(POP,LABELS,y,e,POL,s)).items():
        if q:export(out/(k+".csv"),q)
    j=LABELS.index("blend")
    result(dict(n=len(y),roots=ROOTS,methods=len(LABELS),task=int(s["task"][:,j].sum()),full=int(s["joint"][:,j].sum()),
           novel=int(s["joint"][np.arange(len(POP))%4>=2,j].sum())))
