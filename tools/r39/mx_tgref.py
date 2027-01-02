"""Two matched histories and one controlled cross. The simulator alone chooses the density and disturbances."""
from mx_tgbase import (POP,TOP,DIR,SOURCE,link,plans,tag,Task,verify,dep,result,np,os,sys,Path,json,export)
from mx_ujref import METHODS,load_control,weigh
from mx_ylexec import episode,wrap,sw_sample,plant
from yc_feedback import evaluate
from tc_core import T
from tc_score import evaluate as compare,save
from zk_io import init_world
from tg_input import observe
NAMES=(*METHODS,"tiny","transferred","tiny_transferred")
FILES=SOURCE+("mx_tgref.py","mx_tgbase.py","mx_ylexec.py","mx_ujref.py","mx_yhexec.py",
             "zk_io.py","yc_feedback.py","tc_score.py",DIR/"tgbase/summary/done.json")
def policy(x,a,physical=False):
    mat=x["K"][:,49:]if physical else x["joint_M"]
    return (T@a).reshape(39,6),np.einsum("tca,a->tc",mat.astype(float),a),x["raw"].astype(float)
def view(d,h,den):
    return {k:v[2*h+int(den==4)]for k,v in d.items()}
def run(r,i,d,models,limit=3):
    m,weights=models;s=sw_sample(r,i);records=[];gap=0.;calls=0;states=[];trials=[];wires=[]
    for h,w in enumerate(weights[:limit]):
        w=w[0]
        for den in (2,4):
            agent,pre,x=observe(s,m,w,r,i,den)
            fixed=view(d,h,den)
            np.testing.assert_array_equal(x,fixed["hist"])
            np.testing.assert_array_equal(pre["cmd"],fixed["cmd"])
        for rep in (0,1):
            for den in (2,4):
                x=view(d,h,den);y=[];memo={}
                for a in x["references"]:
                    k=a.tobytes()
                    if k not in memo:
                        q=episode(s,m,w,r,i,0,wrap(a),sub=den,rep=rep)
                        np.testing.assert_array_equal(q["cmd"][:25],x["cmd"])
                        if not memo:
                            hold=q["cmd"];trials.append(q["trace"])
                        np.testing.assert_array_equal(q["cmd"][:30],hold[:30])
                        memo[k]=q["y"];calls+=1
                    y.append(memo[k])
                low=view(d,h,2)
                issued=[]
                for a,j,scale in ((x,0,1.),(x,1,1.),(x,0,.36),(low,0,1.),(low,0,.36)):
                    key=j,scale,(den if a is x else 2)
                    if key not in memo:
                        z,H,M=policy(a,a["alpha"][j]*scale,j==1)
                        q=evaluate(s,m,w,r,i,0,den,rep,z,H,M)
                        np.testing.assert_array_equal(q["cmd"][:30],hold[:30])
                        memo[key]=q;calls+=1
                    q=memo[key];y.append(q["y"]);issued.append(q["cmd"][25:]-hold[25:])
                if den==2:np.testing.assert_array_equal(np.stack(y)[[5,7]],np.stack(y)[[8,9]])
                env=init_world(s,r,i,den,rep)
                try:
                    true=np.vstack([env.advance(j,u)for j,u in enumerate(hold)])
                    v=true[::50,np.r_[50,18:24,32:38]]
                    target=agent.ref["request"][:,3]
                    gap=max(gap,float(abs((np.mean((true[:,50]-target)**2))**.5-y[0][0])))
                    states.append(v)
                finally:env.reset_parameters()
                wires.append(hold);records.append(dict(y=np.stack(y),issued=np.stack(issued)))
    plant.robot.cache_clear()
    scores=np.stack([q["y"]for q in records])
    assert scores.shape==(12*limit//3,len(NAMES),40)and np.isfinite(scores).all()and gap<1.e-8
    return dict(y=scores,issued=np.stack([q["issued"]for q in records]).astype("f"),truth=np.stack(states),
                hold=np.stack(wires),trace=np.stack(trials)),dict(root=r,i=i,gap=gap,calls=calls)
def get(r,i):
    with np.load(verify(DIR/"tgref"/tag(r,i))/"result.npz")as f:return dict(f)
def plan():
    jobs={tag(r,i):Task("mx_tgref.py",(r,i),files=FILES+(link(r,i),))for r,i in POP}
    jobs["summary"]=Task("mx_tgref.py",("summary",),tuple(jobs));return jobs
def grade(out):
    a=[];t=[]
    for r,i in POP:
        p=dep(tag(r,i))
        with np.load(p/"result.npz")as f:a.append(f["y"])
        t.append(json.loads((p/"result.json").read_text()))
    y=np.stack(a)
    tests=(("coarse","transferred"),("tiny","tiny_transferred"),("coarse","tiny"),("coarse","no_model"))
    scores=compare(y,NAMES,POP,tests)
    save(out,scores)
    result(dict(n=len(t),names=NAMES,gap=max(q["gap"]for q in t),calls=sum(q["calls"]for q in t),
         logical=len(t)*12*len(NAMES),den4_diff=float(abs(y[:,1::2,5]-y[:,1::2,8]).max())))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:]);z,h=run(r,i,plans(r,i),(load_control(["fuse"]),weigh()))
        np.savez(out/"result.npz",**z);result(h)
