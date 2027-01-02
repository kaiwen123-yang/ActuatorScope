"""Matched-density trajectories. Store *only* the sealed knowledge available to the controller."""
from mx_tbbase import TF,TOP,DIR,Task,tag,verify,dep,result,Path,np,os,sys,json
from tg_input import bank,init
from qx_stats import export
ROOTS=(4820031,4820032,4820033,4820034)
POP=tuple((r,i)for r in ROOTS for i in range(144) if i%4>=2)
SOURCE=TF+("mx_tgbase.py","tg_input.py","mx_ycscene.py","mx_yhseries.py","ze_expand.py","zh_bank.py","vb_signal.py",
           "mx_ujbase.py","mx_tbbase.py","mx_ujref.py","tc_core.py",TOP/"experiments/r39/tg_design.md",
           DIR/"tbref/summary/done.json")
def link(r,i):return DIR/"tgbase"/tag(r,i)/"done.json"
def plans(r,i,keys=None):
    with np.load(verify(link(r,i).parent)/"causal.npz")as f:return {k:f[k]for k in (keys or f.files)}
def plan():
    a={tag(r,i):Task("mx_tgbase.py",(r,i),files=SOURCE)for r,i in POP}
    a["summary"]=Task("mx_tgbase.py",("summary",),tuple(a));return a
def drift(d):
    def delta(k):
        return abs(d[k][::2]-d[k][1::2]).reshape(3,-1).max(1)
    def level(k):
        a=d["alpha"][:,k]
        from tg_input import T
        return abs(a@T.T).max(-1)
    size=level(0)
    return dict(cmd_rad=float(delta("cmd").max()),signals=float(delta("hist").max()),
           amp_changed=int((abs(size[::2]-size[1::2])>1.e-10).sum()),peak_rad=float(size.max()),
           max_coefficient_rad=float(delta("alpha").max()))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(tag(r,i))/"result.json").read_text())for r,i in POP]
        export(out/"inputs.csv",rows)
        result(dict(n=len(rows),histories=len(rows)*6,amp_changed=sum(v["amp_changed"]for v in rows),
            **{k:max(v[k]for v in rows)for k in ("gap","cmd_rad","signals","peak_rad","max_coefficient_rad")}))
    else:
        r,i=map(int,sys.argv[1:]);v,gap=bank(r,i,*init())
        assert v["hist"].shape==(6,25,178)and all(np.isfinite(q).all() for q in v.values())
        np.savez(out/"causal.npz",**v)
        result(dict(root=r,parent=i,gap=gap,**drift(v)))
