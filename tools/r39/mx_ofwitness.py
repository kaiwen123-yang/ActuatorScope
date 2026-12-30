"""Never fit to this witness. Replay unseen future draws plus predeclared controller interpolation."""
from mx_ofsummary import *
ACTOR=(4060032,48)
PREFIX=SC_FILES+("mx_ofsummary.py",DIR/"ofsummary/summary/done.json")
RECIPE=("stay","nr_smooth","full","no_feedback","nr25","nr50","nr75","base25","base50","base75","feedback25","feedback50","feedback75")
def mix(d,j):
    vec=np.hstack((d["moves"][j].reshape(len(OPTIONS),-1),d["feedback"][j]))
    subset=[vec[k]for k in (0,1,2,5)]
    for a,b in ((1,2),(5,2),(5,2)):
        for alpha in (.25,.5,.75):
            q=(1-alpha)*vec[a]+alpha*vec[b]
            if len(subset)>=10:q[:-2]=vec[5,:-2]
            subset.append(q)
    return [(x[:-2].reshape(44,6),x[-2:])for x in subset]
def run(rep,out):
    r,i=ACTOR
    d=dict(np.load(verify(DIR/"ofmenu"/cid(r,i))/"legal.npz"))
    s=sw_sample(r,i);m=load_control(["fuse"]);w=weigh();t=[];err=[]
    for j in range(3):
        rows=[]
        for sub in (2,4):
            z=[]
            for k,(mv,f)in enumerate(mix(d,j)):
                a=execute(s,m,w[j][0],r,i,mv,f,rep,sub)
                if not k:base=a
                _,e=paired(base,a);err.append(e);z.append(a["scores"])
            rows.append(z)
        t.append(rows)
    save(out/"actual.npz",y=np.array(t))
    result(dict(rep=rep,gap=np.max(err,0).tolist()))
def finish(out):
    a=np.stack([np.load(dep("r"+str(r))/"actual.npz")["y"]for r in range(34)])
    r,i=ACTOR
    old=np.load(verify(DIR/"ofcontrol"/cid(r,i))/"eval.npz")["y"]
    # Initial two draws must duplicate the signed evaluation for the four original options.
    orig=old.reshape(3,2,2,len(OPTIONS),-1).transpose(1,0,2,3,4)
    np.testing.assert_array_equal(a[:2,:,:,:4],orig[:,:,:,[0,1,2,5]])
    rows=[];issues=[]
    for start,end in ((0,2),(2,18),(18,34),(2,34)):
        z=a[start:end];q=z-z[...,:1,:]
        flag=joint_contact(z[...,:40],z[...,:1,:40])
        for k,name in enumerate(RECIPE):
            gain=-q[...,k,1];ok=flag["joint"][...,k].all((1,2))
            rows.append(dict(start=start,end=end-1,name=name,n=len(z),complete=int(ok.sum()),
                large=int((ok&(gain>.01).all((1,2))).sum()),minimum=gain.min(),mean=gain.mean(),
                task=int(flag["task"][...,k].all((1,2)).sum()),over5=int(flag["over5"][...,k].any((1,2)).sum()),
                j4=int((q[...,k,25]>DRY).sum()),max_j4=q[...,k,25].max()))
            if start==2 and end==34:
                for j in range(24):
                    bad=q[...,k,16+j]>DRY
                    issues.append(dict(name=name,channel=j,n=bad.size,events=int(bad.sum()),draws=int(bad.any((1,2)).sum()),
                                  maximum=q[...,k,16+j].max()))
    export(out/"replays.csv",rows);export(out/"axes.csv",issues)
    result(dict(root=r,parent=i,draws=32,old=2,runs=int(np.prod(a.shape[:-1])),variants=RECIPE))
def plan():
    verify_graph("ofsummary",True)
    jobs={"r"+str(j):Task("mx_ofwitness.py",(j,),files=PREFIX)for j in range(34)}
    jobs["summary"]=Task("mx_ofwitness.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":finish(out)
    else:run(int(sys.argv[1]),out)
