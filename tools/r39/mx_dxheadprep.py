"""Precompute frozen settings, verify the physical teacher against its previous feature stream."""
from dx_balanceheads import *

def part_bh(op,first,out):
    setup(41700)
    models,w=bh_coeff()
    if op=="fit":
        read=[branches_b(k)for k in fa_parts("fit")[first:first+4]]
        data={k:np.concatenate([r[k]for r in read])for k in read[0]}
        gap=0.;count=0
    else:
        read=[];labels=[];tags=[];count=0
        for i in range(first,first+BHC_STEP):
            x,t,y,n=fa_parent(BHC_SEED,i,"check")
            read.append(x);labels.append(t[...,0]);tags.append(y);count+=n
            print(i,flush=True)
        data=pack(read)
        save(out/"truth.npz",force=np.stack(labels).astype("f"),meta=np.stack(tags))
        gap=0.
    q=build_heads_input(data,models,w)
    if op=="fit":
        with np.load(verify(DIR/"dxseparate"/("fit"+str(first)))/"features.npz")as archive:
            gap=max(abs(q["v_frozen"][...,:-2]-archive["X"][...,:-2]).max(),
                    abs(q["f_frozen"]-archive["base"][...,4]).max())
        assert gap<1.e-5,gap
    if first==0:
        # Remove physically derived features without touching the ordinary sensor interface.
        copy={k:v[:2].copy()for k,v in data.items()}
        copy["x"][...,NREAD:]=0.
        for k in ("aux","split","prior","static","forecast"):copy[k].fill(0.)
        r=build_heads_input(copy,models,w)
        for k in ("v_gru","f_gru"):
            np.testing.assert_allclose(q[k][:2],r[k],rtol=0.,atol=1.e-5)
    assert all(np.isfinite(x).all()for x in q.values())
    save(out/"blocks.npz",**q)
    result(dict(first=first,part=op,n=len(q["local"]),overlap=float(gap),forks=count,raw_test=int(first==0)))

def done():
    docs={}
    for part in ("fit","confirm"):
        names=windows_bs(part)if part=="fit"else ["c"+str(i)for i in bh_dev_batches()]
        note=[json.loads((dep(k)/"result.json").read_text())for k in names]
        docs[part]=dict(parents=sum(x["n"]for x in note),max_difference=max(x["overlap"]for x in note),
            forks=sum(x["forks"]for x in note),raw_test=sum(x["raw_test"]for x in note))
    assert docs["fit"]["parents"]==512 and docs["confirm"]["parents"]==BHC_SIZE
    result(dict(summary=docs,source=OCT_SEEDS[0],test_seed=BHC_SEED,centres=BHC_REFS))

def plan():
    verify_graph("dxreadscore",True)
    jobs={k:Task("mx_dxheadprep.py",("fit",int(k[3:])),files=BHC_FILES)for k in windows_bs("fit")}
    for i in bh_dev_batches():jobs["c"+str(i)]=Task("mx_dxheadprep.py",("confirm",i),files=BHC_FILES)
    jobs["summary"]=Task("mx_dxheadprep.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    if sys.argv[1]=="summary":done()
    else:part_bh(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
