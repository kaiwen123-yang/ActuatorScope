"""Independent training panel for ranking physically plausible changes by their measured outcomes."""
from zh_bank import *
from mx_flow import DIR,Task,result,dep
from pathlib import Path
import os,sys,json
GROUPS={"fit":(4170011,432),"tune":(4170012,96)}
N=4
def batches(name):return [name+str(j)for j in range(0,GROUPS[name][1],N)]
def parent(j):return 4*(j//2)+j%2
def recipe(name,j):
    g=np.random.default_rng([GROUPS[name][0],j,57631])
    return int(g.integers(3)),int(g.integers(2)),2*int(g.random()<.25)
def prepare(name,j,out):
    m,ws,n,prior,b,c=setup();r=GROUPS[name][0];data=[]
    for k in range(j,j+N):
        i=parent(k);s=sw_sample(r,i)
        seed,owner,tap=recipe(name,k)
        pair=[system(s,m,ws[seed][0],r,h,tap,n,prior,b,c)for h in keys(i)]
        moves=generate(pair[owner])
        branch=packseq([observable(x,moves)for x in pair])
        np.testing.assert_array_equal(branch["h"][0,:20],branch["h"][1,:20])
        np.testing.assert_array_equal(branch["cmd"][0,:21],branch["cmd"][1,:21])
        data.append(dict(**branch,moves=moves))
        plant.robot.cache_clear()
    d=packseq(data);assert all(np.isfinite(v).all()for v in d.values())
    for h in ("orbit","h","signals","channel"):d[h]=d[h].astype("f")
    np.savez(out/"legal.npz",**d)
    result(dict(first=j,n=N,nonzero=int(d["ok"].sum())))
def run(name,j,out):
    m=load_control(["fuse"]);ws=weigh();r=GROUPS[name][0];binary=[];calls=0
    with np.load(dep("pre"+name+str(j))/"legal.npz")as f:mov=f["moves"];cmd=f["cmd"]
    for h in range(N):
        seed,owner,tap=recipe(name,j+h)
        i=parent(j+h);s=sw_sample(r,i);ys=[]
        for v,g in enumerate(keys(i)):
            reps=[]
            for rep in (0,1):
                cache={};row=[]
                for u in mov[h]:
                    k=u.tobytes()
                    if k not in cache:
                        q=episode(s,m,ws[seed][0],r,g,tap,wrap(u),rep=rep)
                        if not cache:fixed=q["cmd"][:30]
                        np.testing.assert_array_equal(cmd[h,v],q["cmd"][:25])
                        np.testing.assert_array_equal(fixed,q["cmd"][:30])
                        cache[k]=q["y"];calls+=1
                    row.append(cache[k])
                reps.append(row)
            ys.append(reps)
        binary.append(ys);plant.robot.cache_clear()
    assert np.isfinite(binary).all()
    np.savez(out/"outcomes.npz",y=binary)
    result(dict(n=N,first=j,ids=[parent(t)for t in range(j,j+N)],calls=calls))
def close():
    d={}
    for k,(r,n)in GROUPS.items():
        a=[json.loads((dep(t)/"result.json").read_text())for t in batches(k)]
        ids=sum([t["ids"]for t in a],[])
        assert ids==[parent(i)for i in range(n)]
        d[k]=dict(n=n,root=r,calls=sum(v["calls"]for v in a),logical=n*4*len(ACTIONS),
         owners=np.bincount([recipe(k,i)[1]for i in range(n)]).tolist(),drivers=np.bincount(np.array(ids)%4,minlength=4).tolist())
    result(d)
def plan():
    jobs={}
    for k,(_,n)in GROUPS.items():
        for j in range(0,n,N):
            h=k+str(j);jobs["pre"+h]=Task("mx_zhdata.py",("design",k,j),files=HB+("zf_retract.py",))
            jobs[h]=Task("mx_zhdata.py",("measure",k,j),("pre"+h,))
    jobs["summary"]=Task("mx_zhdata.py",("close",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1]
    if op=="close":close()
    else:dict(design=prepare,measure=run)[op](sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]))
