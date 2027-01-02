"""Execute physical branches after all 13 selectors are signed. No policy observes this module's labels."""
from mx_tadpick import FILES,DECISIONS,POP,SPEC,ALT,DIR,Task,tag,verify,dep,result,export,Path,os,sys,np,json,bank
from taa_control import material,passage,replay,plant
from tt_columns import statistics
from tm_program import masks
from tc_score import paired
FIXED=("state1","stops","effort","both")
NAMES=("hold",*ALT,*FIXED,*DECISIONS)
TESTS=(("joint","neutral"),("joint","state1"),("joint","physical_warm"),("joint","uncross"),
    ("joint","natural"),("joint","active_mask"),("joint","prices"),("joint","history"),
    ("natural","natural_mask"),("positive","positive_mask"),("negative","negative_mask"),("natural","state1"),
    ("joint","neural_warm"),("joint","physical4"),("joint","partial1"),
    ("state1","physical1"),("state1","physical4"),("state1","partial1"),("state1","plain1"),("state1","uncross1"))
def plan():
    f=FILES+(DIR/"tadpick/summary/done.json",)
    q={tag(r,i):Task("mx_tadexec.py",(r,i),files=f+tuple(DIR/g/tag(r,i)/"done.json"for g in ("tadplan","tadpick")))for r,i in POP}
    q["summary"]=Task("mx_tadexec.py",("summary",),tuple(q));return q
def run(r,i,d,decision,group="dev"):
    ys=[];checks=0.;calls=0
    for j,(h,rep,den)in enumerate(SPEC):
        x={k:d[k][j]for k in ("wire","alt","prefix","raw","update")}
        tr,pr,g=material(r,i,"brake",h,group)
        wire=x["wire"];base=x["raw"]
        commands=np.concatenate((wire.reshape(-1,48,6),x["alt"]))
        y,n,gap=replay(r,i,h,den,dict(delta=commands,cmd=base,prefix=x["prefix"][0,:11]),case=group,rep=rep)
        checks=max(checks,gap);calls+=n
        for p in range(3):
            np.testing.assert_array_equal(wire[p,:,:,:24],np.broadcast_to(wire[p,0,0,:24],wire[p,:,:,:24].shape))
            viewed=passage(tr,pr,g,r,i,den,rep,base+wire[p,0,0],18)["obs"]
            checks=max(checks,float(abs(viewed-x["prefix"][p]).max()))
        for a,b in zip(x["alt"][-2:],x["update"]):
            checks=max(checks,float(abs(passage(tr,pr,g,r,i,den,rep,base+a)["obs"]-b).max()))
        ys.append(y)
    assert checks<1.e-12
    y=np.stack(ys)
    id0=np.ravel_multi_index(tuple(np.moveaxis(decision,2,0)),(3,2,5))
    a=np.concatenate((y[:,:1],y[:,30:],y[:,6:10],y[np.arange(len(SPEC))[:,None],id0]),axis=1)
    assert a.shape==(8,len(NAMES),56)and np.isfinite(a).all()
    plant.robot.cache_clear()
    return a,y,dict(root=r,parent=i,calls=calls,gap=checks)
def effects(y,pop):
    n=len(pop);m=masks(y,y[:,:,:1])
    u=m["full"].astype(float)+.08*m["task"]-.55*m["high"]+.04*np.tanh((y[:,:,:1,1]-y[...,1])/.10)
    def q(k):return u[:,:,NAMES.index(k)]
    rows=[];patterns=[]
    for ref,blind in (("neutral","neutral_mask"),("natural","natural_mask")):
        net=q("joint")-q(ref);direct=q("active_mask")-q(blind)
        gain_a=q("joint")-q("active_mask");gain_b=q(ref)-q(blind)
        assert np.max(abs(net-direct-gain_a+gain_b))<1.e-12
        for label,x in (("net",net),("motion",direct),("read_active",gain_a),("read_reference",gain_b),("additional",gain_a-gain_b)):
            v=x.mean(1)
            rows.append(dict(reference=ref,effect=label,**paired(v,np.arange(n),np.array(pop)[:,0],False)))
    for k in NAMES:
        j=NAMES.index(k)
        patterns.append(dict(method=k,utility=u[:,:,j].mean(),cells=int(m["full"][:,:,j].sum()),
           h0=int(m["full"][:,:4,j].all(1).sum()),h1=int(m["full"][:,4:,j].all(1).sum())))
    return rows,patterns
def grade(out):
    a=[];full=[];checks=[]
    for r,i in POP:
        p=dep(tag(r,i));checks.append(json.loads((p/"result.json").read_text()))
        with np.load(p/"outcomes.npz")as f:a.append(f["deployed"]);full.append(f["all"])
    y=np.stack(a);v=np.stack(full)
    q=statistics(y,NAMES,POP,TESTS,4);q["information"],q["individual"]=effects(y,POP)
    m=masks(v,v[:,:,:1])
    caps=[]
    for k in ("task","full","window"):
        z=m[k];w=z[:,:,:30].reshape(len(v),8,3,2,5)
        for a0,t in enumerate(("off","on")):
            r=w[:,:,:,a0,:]
            caps.append(dict(endpoint=k,reading=t,uniform=int(r.all(1).any((1,2)).sum()),
                 one_probe=int(r.any(-1).all(1).any(1).sum()),any_cell=int(r.any((2,3)).all(1).sum()),
                 no_probe=int(r[:,:,0].any(-1).all(1).sum())))
    q["ceiling"]=caps
    for k,t in q.items():export(out/(k+".csv"),t)
    result(dict(n=len(y),executed=sum(c["calls"]for c in checks),gap=max(c["gap"]for c in checks),
              logical=int(np.prod(v.shape[:-1])),deployed=int(np.prod(y.shape[:-1]))))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:])
        with np.load(bank(r,i))as f:d={k:f[k]for k in ("wire","alt","prefix","raw","update")}
        with np.load(verify(DIR/"tadpick"/tag(r,i))/"choice.npz")as f:decision=f["index"]
        y,v,c=run(r,i,d,decision);np.savez(out/"outcomes.npz",deployed=y,all=v);result(c)
