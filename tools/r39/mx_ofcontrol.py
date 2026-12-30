"""Paired simulation after selection is sealed. No recovered action is injected into the selector."""
from mx_ofpick import *
SCORE_FILES=P_INPUT+("mx_ofpick.py",DIR/"ofpick/summary/done.json")
def decision(r,i):
    p=verify(DIR/"ofpick"/bid(r,6*(i//6)))
    with np.load(p/"choices.npz")as t:return {k:t[k][i%6]for k in t}
def test(r,i,out):
    p=verify(DIR/"ofmenu"/cid(r,i))
    v=dict(np.load(p/"legal.npz"));pick=decision(r,i)
    s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh();calls=0;gap=[];table=[];parity=[]
    for j in range(3):
        checks=[]
        for rep in (0,1):
            for sub in (2,4):
                cache={};scores=[];details=[];edits=[]
                for k,(z,f)in enumerate(zip(v["moves"][j],v["feedback"][j])):
                    key=z.tobytes()+f.tobytes()
                    if key not in cache:
                        q=execute(s,m,w[j][0],r,i,z,f,rep,sub);calls+=1
                        if not k:
                            base=q
                            if sub==2:np.testing.assert_array_equal(base["cmd"][:25],v["cmd"][j])
                        t,e=paired(base,q);gap.append(e)
                        cache[key]=(q["scores"],t,float(abs(q["cmd"]-base["cmd"]).max()))
                    y,t,u=cache[key]
                    if k==1 and rep==0 and sub==2:
                        original=capture(s,m,w[j][0],r,i,z)
                        parity.append(abs(original["scores"]-y).max())
                    scores.append(y);details.append(t);edits.append(u)
                checks.append(dict(y=np.stack(scores),detail=np.stack(details),edit=np.array(edits)))
        table.append(pack(checks))
    scores=pack(table)
    assert np.isfinite(scores["y"]).all()and max(parity)<1.e-7
    save(out/"eval.npz",**scores,picked=pick["picked"])
    result(dict(root=r,i=i,calls=calls,parity=float(max(parity)),gap=np.max(gap,0).tolist()))
def close_control(out):
    byroot={}
    for r in CPARENTS:
        q=[json.loads((dep(cid(r,i))/"result.json").read_text())for i in range(72)]
        byroot[str(r)]=dict(calls=sum(v["calls"]for v in q),logical=72*12*len(OPTIONS),parents=72,
            parity=max(v["parity"]for v in q),gap=np.max([v["gap"]for v in q],0).tolist())
    result(dict(roots=byroot,policies=POLICIES,arms=OPTIONS,repeat=(0,1),sub=(2,4),seeds=(43201,43202,43203)))
def plan():
    verify_graph("ofpick",True)
    jobs={cid(r,i):Task("mx_ofcontrol.py",(r,i),files=SCORE_FILES)for r,i in jobs_c()}
    jobs["summary"]=Task("mx_ofcontrol.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close_control(out)
    else:test(int(sys.argv[1]),int(sys.argv[2]),out)
