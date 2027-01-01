"""Expand all intermediate rejected steps without copying stored endpoints."""
from mx_ubbranch import *
from ub_roll import proposal,CAP
from mx_ucnet import GRAPHS
def path(geom,W,past,old):
    z=old.copy();best=0.;history=[];origin=None;trial=0
    for it in range(2):
        r=[simulate(w,z,True,True)for w in W]
        if origin is None:origin=np.stack([cost(q,past)[0]for q in r])
        step,_,ok,_=proposal(geom,W[0],z,r,origin,past,True,1. if not it else .47)
        if not ok:break
        dz=W[0]["basis"]@step;move=False
        for f in (1.,.55,.27,.12,.05,.02):
            cand=z+f*dz;trial+=1
            assert abs(cand).max()<CAP+1.e-9 and np.array_equal(cand[:5],old[:5])
            effect=(np.stack([cost(simulate(w,cand),past)[0]for w in W])-origin).max(0)
            code=int(effect[:2].max()>=-1.e-7 or effect[2:6].max()>1.e-7 or effect[30]>1.e-7)+2*int(effect[6:30].max()>1.e-7)
            if code:
                history.append((code,cand));continue
            value=-(.25*effect[0]+.75*effect[1])
            if value>best+1.e-8:
                z=cand;best=value;move=True;history.append((0,cand));break
            history.append((4,cand))
        if not move:break
    return z,history
def missing(phase,i,b):
    r,k=POP[i];m,weights,nets=b;s=sw_sample(r,k);tag0=tag(r,k)
    with np.load(verify(DIR/"vdmain"/tag0)/"live.npz")as f:data=dict(f)
    d,l=pairs(verify(DIR/GRAPHS[phase]/tag0));first=2*phase
    saved=[];gaps=[];counts=np.zeros(5,int)
    for j in np.flatnonzero(d["role"]==0):
        h=int(d["h"][j]);rep=int(d["rep"][j]);w=weights[h][0]
        issued=data["wire"][h,rep*2,first+1,:33];old=d["cmd"][j]
        env=init_world(s,r,k,2,rep)
        try:
            a=controller(s,m,w,geometry=False);packets=[];hist=[];logs=[]
            for tick,u in enumerate(issued):
                y=env.sensed(tick);packets.append(y.copy())
                if not tick:a.start_step(y,s[0]["d"]["m0"],s[3])
                a.ctrl.pi.committed=u.copy();a.step(tick,y)
                hist.append(sense(a,tick,y,u));logs.append(env.advance(tick,u))
            W,past,v=record(a,hist,nets["paired"],old)
            end,steps=path(a.geom,W,past,old)
            gaps.append(float(abs(end-data["z"][h,rep*2,first,33:]).max()))
            st=env.o.state();prefix=np.vstack(logs);goal=a.ref["request"]
            seen={d["cmd"][q].tobytes()for q in np.flatnonzero((l==j)&(d["role"]==2))}
            initial=len(seen);hits=0;extra=0;repeat=0
            for c,z in steps:
                counts[c]+=1
                if c not in (1,2,3):continue
                hits+=1
                if z.tobytes()in seen:
                    repeat+=1;continue
                seen.add(z.tobytes());extra+=1
                make=lambda:observer(s,m,w,packets,issued)
                q=[simulate(mdl,z,trace=True)for mdl in W]
                pred=np.stack([cost(t,past)[0][:30]for t in q])
                usim=np.stack([t["history"][::50,6:12]for t in q])
                uv,p=virtual(make(),v,z);high=compressed(p,goal,past)
                env.o.restore(st)
                u,y=act(make(),z,lambda j:env.sensed(j+33),lambda j,t:env.advance(j+33,t))
                truth=actual(np.vstack((prefix,y)),goal)
                saved.append(dict(reference=j,reason=c,cmd=z,pred=pred,usim=usim,high=high,uv=uv,true=truth))
            assert initial<=repeat and hits==repeat+extra
        finally:env.reset_parameters()
    plant.robot.cache_clear()
    assert max(gaps)<1.e-9
    return saved,counts,max(gaps)
def item(i):return "d"+str(i)
def plan():
    f=BFILES+("mx_ukall.py","mx_ucnet.py","mx_ublate.py",TOP/"experiments/r39/uk_full.md",
      DIR/"ucgrade/summary/done.json",DIR/"uegrade/summary/done.json")
    q={item(i):Task("mx_ukall.py",(i,),files=f+tuple(DIR/g/tag(*POP[j])/"done.json"for j in range(i,i+2)for g in ("vdmain",*GRAPHS)))for i in range(0,len(POP),2)}
    q["summary"]=Task("mx_ukall.py",("summary",),tuple(q));return q
def grade(out):
    rows=[];gaps=[]
    for i in range(0,144,2):
        d=json.loads((dep(item(i))/"result.json").read_text());rows.extend(d["rows"]);gaps.append(d["gap"])
    assert sum(r["attempts"]for r in rows)==8483 and sum(r["denied"]for r in rows)==5138
    export(out/"counts.csv",rows)
    result(dict(extra=sum(r["extra"]for r in rows),denied=sum(r["denied"]for r in rows),gap=max(gaps),rows=len(rows)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        i=int(sys.argv[1]);b=bank();rows=[];gaps=[]
        for j in range(i,i+2):
            for phase,g in enumerate(GRAPHS):
                x,c,e=missing(phase,j,b);gaps.append(e)
                if x:np.savez(out/(g+str(j)+".npz"),**packseq(x))
                rows.append(dict(root=POP[j][0],parent=POP[j][1],graph=g,attempts=int(c.sum()),accepted=int(c[0]),no_better=int(c[4]),
                     denied=int(c[1:4].sum()),task=int(c[1]),motor=int(c[2]),both=int(c[3]),extra=len(x)))
        result(dict(gap=max(gaps),rows=rows))
