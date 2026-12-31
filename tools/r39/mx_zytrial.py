"""Transfer from held-path first-order supervision to feedback on an actually changed trajectory."""
from zy_live import run
from mx_zygrade import GG,MODES,load
from mx_zxtrial import (TAGS,XF,GRID,tag,DIR,verify,Task,dep,result,episode,wrap,load_control,
     sw_sample,weigh,export,tables,evidence,adjust,joint_contact,FIELDS)
import numpy as np,os,sys,json
from pathlib import Path
PRIOR=("hold","nr","wide","joint","ABC")
# The primary closed-loop alternative recomputes each knot from its own arrived history.
ARMS={"rolling":("closed",1.,"follow",-1),
      "repeated":("closed",1.,"hold_packet",-1),"fixed":("static",1.,"follow",-1),
      "read_only":("read_only",1.,"follow",-1),"no_cross":("nocross",1.,"follow",-1),
      "equal":("equal",1.,"follow",-1),"recurrent":("recurrent",1.,"follow",-1),
      "small":("closed",.36,"follow",-1),"large_step":("closed",1.8,"follow",-1),
      "correction":("closed",.55,"correction",-1),
      "natural":("closed",1.,"follow",0),"pulse":("closed",1.,"follow",2)}
RULES=PRIOR+tuple(ARMS)
YF=XF+GG+("zy_live.py","mx_zytrial.py",DIR/"zxtrial/summary/done.json",DIR/"zygrade/summary/done.json")
def execute(r,i,out):
    p=tag(r,i)
    d=dict(np.load(verify(DIR/"zxtrial"/p)/"legal.npz"))
    y=np.load(verify(DIR/"zxtrial"/("act"+p))/"values.npz")["y"]
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh();model={k:load(k)for k in MODES}
    q=y[:,:,[TAGS.index(k)for k in PRIOR]]
    values=[];actual=checks=0;gap=[];tapes=[]
    for j,w in enumerate(ws):
        use=int(d["tap"][j,TAGS.index("ABC")]);ref=d["move"][j,TAGS.index("ABC")]
        row=[];edits=[]
        for a,(rep,sub)in enumerate(((0,2),(0,4),(1,2),(1,4))):
            cases=[];z=[];memo={}
            for arm,(key,gain,mode,prep)in ARMS.items():
                tap=use if prep<0 else prep
                which=(key,gain,mode,tap)
                if which not in memo:
                    x={k:d[k][j,tap//2]for k in FIELDS}
                    base=ref if mode=="correction"else None
                    v,u,cmd,coeff=run(s,m,w[0],r,i,x,model[key],tap,gain,mode,base,rep,sub)
                    if sub==2:np.testing.assert_array_equal(cmd[:25],d["readings"][j,tap//2])
                    actual+=1
                    # Replay uses only the realized tape to check timing. It is never used for other futures.
                    if j==0 and a==0 and arm in ("rolling","correction"):
                        back=episode(s,m,w[0],r,i,tap,wrap(u),sub=sub,rep=rep);checks+=1
                        gap.append(max(abs(v-back["y"]).max(),abs(cmd-back["cmd"]).max()))
                    memo[which]=(v,coeff)
                v,coeff=memo[which];cases.append(v);z.append(coeff)
            row.append(cases);edits.append(z)
        values.append(row);tapes.append(edits)
    assert np.isfinite(values).all()and max(gap)<1.e-8,gap
    np.savez(out/"trial.npz",y=np.concatenate((q,np.stack(values)),2),knots=tapes)
    result(dict(r=r,i=i,calls=actual,checks=checks,max_gap=float(max(gap))))
def close(out):
    y=[];z=[];calls=checks=0;err=[]
    for r,i in GRID:
        p=dep(tag(r,i));v=np.load(p/"trial.npz")
        y.append(v["y"]);z.append(v["knots"])
        info=json.loads((p/"result.json").read_text())
        calls+=info["calls"];checks+=info["checks"];err.append(info["max_gap"])
    y=np.stack(y);z=np.stack(z)
    pairs=[("rolling",v)for v in ("repeated","fixed","read_only","no_cross","equal","recurrent","ABC","wide","nr")]
    pairs+=[("correction","ABC"),("pulse","natural"),("large_step","small")]
    tables(out,"live",y,RULES,pairs,{"feedback":list(range(len(PRIOR),len(RULES)))})
    evidence(out,y,RULES);adjust(out,"x3")
    rows=[]
    for j,t in enumerate(ARMS):
        v=z[:,:,:,j]
        # The first and third draws share integration density and command history up through k=24.
        delta=np.abs(v[:,:,0]-v[:,:,2]).max((2,3))
        rows.append(dict(method=t,parents=len(v),initializations=len(v)*3,changed=int((delta>1.e-9).sum()),
             mean_mrad=float(delta.mean()*1.e3),max_mrad=float(abs(v).max()*1.e3)))
    export(out/"reaction.csv",rows)
    result(dict(roots=2,parents=len(y),calls=calls,checks=checks,max_gap=max(err),logical=len(y)*12*len(ARMS),rules=RULES))
def plan():
    jobs={tag(r,i):Task("mx_zytrial.py",(r,i),files=YF+(DIR/"zxtrial"/tag(r,i)/"done.json",
              DIR/"zxtrial"/("act"+tag(r,i))/"done.json"))for r,i in GRID}
    jobs["summary"]=Task("mx_zytrial.py",("close",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="close":close(out)
    else:execute(int(sys.argv[1]),int(sys.argv[2]),out)
