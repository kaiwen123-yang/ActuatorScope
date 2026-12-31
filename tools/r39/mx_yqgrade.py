"""Prospective comparison plus diagnostic cross of identical plans with different sensor corrections."""
from mx_yqexec import *
from mx_ylgrade import paired,diagnostics
SECONDARY=((MAIN,"coarse"),(MAIN,"no_model"),(MAIN,"small_hybrid"),("guard",MAIN),(MAIN,"peaks"),(MAIN,"meter"))
PAIRS=((MAIN,"ref_wa"),*SECONDARY,("coarse","ref_wa"),(MAIN,"ref_short"),("small_hybrid","ref_wa"),("guard","ref_wa"),
        ("guard_original","coarse"),("small_hybrid","small_coarse"),(MAIN,"blind"),("peaks","coarse"),("meter","coarse"))
def plan():
    f=EX+("mx_yqgrade.py","mx_ylgrade.py","mx_qxscore.py","qx_stats.py",DIR/"yqexec/summary/done.json")
    f+=tuple(DIR/"yqexec"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_yqgrade.py",files=f)}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);q=[]
    for r,i in POP:
        with np.load(verify(DIR/"yqexec"/tag(r,i))/"scores.npz")as a:q.append((a["y"],a["errors"]))
    y,e=map(np.stack,zip(*q))
    assert np.array_equal(y[:,:,:,0],y[:,:,:,LABELS.index("zero")])
    s,u,w=paired(POP,y,LABELS,PAIRS,SECONDARY,(MAIN,"meter","peaks","coarse"),67521)
    for k,v in dict(scores=u,pairs=w,**diagnostics(POP,LABELS,y,e,POL,s)).items():
        if v:export(out/(k+".csv"),v)
    j=LABELS.index(MAIN)
    result(dict(n=len(POP),roots=ROOTS,methods=len(LABELS),task=int(s["task"][:,j].sum()),full=int(s["joint"][:,j].sum()),
       novel=int(s["joint"][np.arange(len(POP))%4>=2,j].sum())))
