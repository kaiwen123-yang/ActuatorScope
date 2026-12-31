"""Unseen held systems for a frozen near-peak and meter ablation."""
from mx_ylbank import S as PRIOR,generate,sw_sample,load_all,loadnets,setup,tag,TOP,DIR,Task,verify,dep,result,np,json,sys,os,Path
ROOTS=(4510031,4510032,4520031,4520032)
POP=tuple((r,i)for r in ROOTS for i in range(72))
S=PRIOR+("mx_yqbank.py","mx_ylbank.py",TOP/"experiments/r39/yq_choices.md",DIR/"ylgrade/summary/done.json")
GROUP=12
def jobs():return list(range(0,len(POP),GROUP))
def key(j):return "b"+str(j)
def asset(r,i):return DIR/"yqbank"/key(POP.index((r,i))//GROUP*GROUP)/"done.json"
def read(r,i):
    with np.load(verify(asset(r,i).parent)/(tag(r,i)+".npz"))as t:return dict(t)
def plan():
    q={key(j):Task("mx_yqbank.py",(j,),files=S)for j in jobs()}
    q["summary"]=Task("mx_yqbank.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(key(j))/"result.json").read_text())for j in jobs()]
        result(dict(n=len(POP),roots=ROOTS,histories=len(POP)*3,taps=sum(x["taps"]for x in a),gap=max(x["gap"]for x in a)))
    else:
        setup(66742);models=load_all();nets=loadnets();data=[];j=int(sys.argv[1])
        for r,i in POP[j:j+GROUP]:
            v,d=generate(r,i,nets,models);data.append(d);np.savez(out/(tag(r,i)+".npz"),**v)
        result(dict(n=len(data),j=j,taps=sum(x["taps"]for x in data),gap=max(x["gap"]for x in data)))
