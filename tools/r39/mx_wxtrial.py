"""Paired support ablation on the original 428 groups. Identical observation times, heads and controller."""
from mx_wmtrial import (F,GRID,models,sw_sample,packseq,np,result,tag,test,report,OPTIONS,DIR,verify,Task,Path,sys,os,
                          export,dep,joint_contact,adjust)
from wx_delay import make,CUT
from mx_qxscore import tables
import json
S=F+("wx_delay.py","mx_wxtrial.py",DIR/"wpclock/clock/done.json")
def lock(r,i,out):
    m,ws,*banks=models();s=sw_sample(r,i)
    d=packseq([make(r,i,s,m,w[0],*banks)for w in ws])
    assert not d["u"][:,:,:CUT].any() and not d["z"][:,:,:5].any()
    np.testing.assert_array_equal(d["cmd"][:,:,:22],np.broadcast_to(d["cmd"][:,:1,:22],d["cmd"][:,:,:22].shape))
    np.savez(out/"planned.npz",**d)
    result(dict(root=r,parent=i,methods=OPTIONS,gap=float(d["disagreement"].max())))
def compare(out):
    # Diagnostic panel. No cross-graph measurements available to lock().
    report(out)
    data=[];gap=[];moved=[]
    labels=("hold","late_risk","primary","task","primary_masked","lower","pulse","primary_switch")
    ix=[OPTIONS.index(k)for k in labels]
    for r,i in GRID:
        key=tag(r,i)
        old=verify(DIR/"wmtrial"/key)
        original=verify(DIR/"wmtrial"/("x"+key))
        with np.load(original/"scored.npz")as a,np.load(dep("x"+key)/"scored.npz")as b:
            gap.append(abs(a["y"][:,:,:5]-b["y"][:,:,:5]).max())
            data.append(np.concatenate((a["y"][:,:,ix],b["y"][:,:,ix[2:]]),2))
        with np.load(old/"planned.npz")as a,np.load(dep(key)/"planned.npz")as b:
            earlier=a["u"][:,OPTIONS.index("primary")];later=b["u"][:,OPTIONS.index("primary")]
            for h,(p,q)in enumerate(zip(earlier,later)):
                moved.append(dict(root=r,parent=i,history=h,at18=int(p.any()),at22=int(q.any()),
                          probe18=int(a["probe"][h]),probe22=int(b["probe"][h]),
                          delta_mrad=float(abs(p-q).max()*1000.)))
    assert max(gap)<1.e-8
    names=(*labels[:2],*(t+"18"for t in labels[2:]),*(t+"22"for t in labels[2:]))
    pair=[(t+"22",t+"18")for t in labels[2:]]+[("primary22",k)for k in ("late_risk","task22","primary_masked22")]
    y=np.stack(data)
    s=tables(out,"shift",y,names,pair,None)
    export(out/"timelines.csv",moved);adjust(out,"x3")
    record=json.loads((out/"result.json").read_text())
    old=s["joint"][:,names.index("primary18")];new=s["joint"][:,names.index("primary22")]
    result(dict(**record,old_gap=float(max(gap)),changed=sum(v["delta_mrad"]>1.e-7 for v in moved),
          triggered18=sum(v["at18"]for v in moved),triggered22=sum(v["at22"]for v in moved),
          lost=int((old&~new).sum()),wins=int((~old&new).sum())))
def plan():
    q={}
    for r,i in GRID:
        k=tag(r,i);q[k]=Task("mx_wxtrial.py",("lock",r,i),files=S)
        q["x"+k]=Task("mx_wxtrial.py",("test",r,i),(k,))
    old=tuple(DIR/"wmtrial"/(p+tag(r,i))/"done.json"for r,i in GRID for p in ("","x"))
    q["summary"]=Task("mx_wxtrial.py",("report",),tuple(q),files=old)
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="report":compare(out)
    else:dict(lock=lock,test=test)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
