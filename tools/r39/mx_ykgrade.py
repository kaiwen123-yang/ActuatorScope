"""Score every time cut, using the same 12 actual conditions for all methods."""
from mx_ykexec import *
from mx_ylgrade import paired,diagnostics
SECONDARY=(("three","coarse"),("three","ref_wa"),("three","ref_short"),("three","measurements"),
    ("three","commands"),("three","one"),("match_three","match_none"))
PAIRS=(("three","none"),*SECONDARY,("three","five"),("three","small"),("three","recurrent"),
       ("three","old_meter"),("three","historical"),("three","blind"),("coarse","ref_wa"),
       ("coarse","joint"),("coarse","no_model"),("coarse","no_metric"),("coarse","physics"))
def plan():
    f=EX+("mx_ykgrade.py","mx_ylgrade.py","mx_ylexec.py","mx_ylplan.py","mx_ylbank.py","mx_qxscore.py","qx_stats.py",
      DIR/"ykexec/summary/done.json")+tuple(DIR/"ykexec"/tag(r,i)/"done.json"for r,i in POP)
    return {"summary":Task("mx_ykgrade.py",files=f)}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);a=[]
    for r,i in POP:
        with np.load(verify(DIR/"ykexec"/tag(r,i))/"scores.npz")as p:a.append((p["y"],p["errors"]))
    y,e=map(np.stack,zip(*a))
    assert np.array_equal(y[:,:,:,0],y[:,:,:,LABELS.index("zero")])
    s,u,v=paired(POP,y,LABELS,PAIRS,SECONDARY,None,66975)
    for k,f in dict(scores=u,pairs=v,**diagnostics(POP,LABELS,y,e,POL,s)).items():
        if f:export(out/(k+".csv"),f)
    z=LABELS.index("three")
    result(dict(roots=ROOTS,parents=len(y),methods=len(LABELS),conditions=int(np.prod(y.shape[:-1])),
          full=int(s["joint"][:,z].sum()),novel=int(s["joint"][np.arange(len(POP))%4>=2,z].sum()),
          task=int(s["task"][:,z].sum())))
