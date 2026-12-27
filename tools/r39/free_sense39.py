"""Current-readout sensitivity under fixed motion. No labels and no physical actuation."""
from base39 import *
import free_data39 as data
import free_fit39 as fit
from free_data39 import ROOT,AXES,W,paths
from free_fit39 import t

MEASURE=(1,6,56)
MAG=.05
R=ROOT/"sensitivity"


def files(axis,seed):
    return [R/(f"{axis}_{seed}"+ext)for ext in (".csv",".json")]


def samples(d,test):
    cuts=[]
    for u in np.unique(d["uid"][test]):
        rows=test[(d["uid"][test]==u)&(d["row"][test]>=55)]
        assert len(rows)>8
        cuts.append(rows[np.linspace(0,len(rows)-1,8).round().astype(int)])
    return np.concatenate(cuts)


def condition(d,cuts):
    end=cuts[:,None]+np.arange(-5,1)
    wave=end[:,:,None]+np.arange(-49,1)
    assert (d["uid"][wave]==d["uid"][cuts,None,None]).all()
    assert (d["uid"][wave-1]==d["uid"][cuts,None,None]).all()
    x=d["inputs"][wave]
    np.testing.assert_array_equal(x[...,12:],d["current"][wave-1])
    return x,end,wave


def injection(x,end,wave,cuts,axis,n,delta):
    perturb=(wave-1>=cuts[:,None,None]+1-n)
    raw=(end>=cuts[:,None]+1-n)
    z=x.copy()
    z[...,12+axis]+=delta*perturb
    assert not np.any(z[...,:12]!=x[...,:12])
    return z,raw


@t.inference_mode()
def check(d,cuts,ix,model_path,calculated,detail=False):
    ck=t.load(model_path,map_location="cpu",weights_only=True)
    assert ck["recipe"]["method"]=="past50"
    center=ck["center"].numpy()
    unit=ck["unit"].numpy()
    scale=ck["scale"]
    net=fit.Readout(16)
    net.load_state_dict(ck["model"])
    net.eval()
    raw,end,wave=condition(d,cuts)
    def infer(z):
        fields=((z-center)/unit).astype("f").reshape(-1,50,16)
        pool=[net(t.from_numpy(fields[k:k+256])).numpy().astype("d")for k in range(0,len(fields),256)]
        return np.concatenate(pool).reshape(len(cuts),6,4)*scale
    baseline=infer(raw)
    if calculated is not None:
        location=np.searchsorted(ix,end)
        np.testing.assert_array_equal(ix[location],end)
        err=abs(calculated[location]-baseline)
        gap=float(err.max())
        assert gap<2.e-6,gap
    else:
        gap=None
    results=[]
    for n in MEASURE:
        for j in range(4):
            for sign in (-1,1):
                delta=MAG*sign
                z,raw_mask=injection(raw,end,wave,cuts,j,n,delta)
                out=infer(z)
                shift=-(out-baseline)/delta
                shift[:,:,j]+=raw_mask
                response=np.einsum("k,bka->ba",W,shift)
                target=W[-1] if n==1 else 1.
                if n==1:
                    assert np.array_equal(raw,z)
                    np.testing.assert_allclose(response[:,j],target,rtol=0.,atol=1.e-12)
                if detail:
                    k=int(cuts[0])
                    patch=d["current"].copy()
                    patch[k+1-n:k+1,j]+=delta
                    np.testing.assert_array_equal(z[0,...,12:],patch[wave[0]-1])
                    diff=patch[end[0]]-d["current"][end[0]]
                    direct=W@((diff-out[0]+baseline[0])/delta)
                    np.testing.assert_allclose(direct,response[0],rtol=1.e-12,atol=1.e-12)
                for r,idx in enumerate(cuts):
                    results.append(dict(part=int(d["part"][idx]),ref=int(d["ref"][idx]),record=int(d["record"][idx]),
                          position=int(d["row"][idx]),rows=n,channel=j+1,polarity=sign,
                          target=target,retained=response[r,j],other=np.linalg.norm(np.delete(response[r],j))))
    return results,gap


def trial(axis,seed):
    fit.fixed()
    d=data.get()
    pred,meta,model=paths(axis,"past50",seed,4)
    lock=read(fit.LOCK)
    assert lock["subjects"][meta.name]==sha(meta)and read(meta)["weight"]==sha(model)
    assert read(meta)["output"]==sha(pred)
    fit0,held=data.split(d,axis,4)
    values=load(pred)
    np.testing.assert_array_equal(values["rows"],held)
    ix=samples(d,held)
    baseline=data.baseline(d,fit0,"mean")
    out,gap=check(d,ix,held,model,values["estimate"]-baseline[held],True)
    assert len(out)==36*8*3*4*2
    f,r=files(axis,seed)
    export(f,out)
    write(r,dict(axis=axis,seed=seed,entries=len(out),files=36,positions=len(ix),gap_A=gap,
          model=sha(model),data=sha(f),source=signed(__file__,data.__file__,fit.__file__)))
    print(axis,seed,len(out),gap,flush=True)


def aggregate():
    summary=[]
    checks=[]
    records=[]
    for axis in AXES:
      for seed in SEEDS:
        f,r=files(axis,seed)
        item=read(r)
        assert item["data"]==sha(f)
        rows=table(f)
        checks.append(item["gap_A"])
        for ref in ("0","1"):
          for part in ("0","1"):
            selected=[v for v in rows if v["ref"]==ref and v["part"]==part]
            ids=sorted(set(int(z["record"])for z in selected))
            for n in MEASURE:
              for k in range(1,5):
                z=[v for v in selected if int(v["rows"])==n and int(v["channel"])==k]
                for j in ids:
                    a=[v for v in z if int(v["record"])==j]
                    assert len(a)==16
                    gain=np.array([float(v["retained"])for v in a])
                    records.append(dict(axis=axis,seed=seed,ref=int(ref),panel=data.PANELS[int(part)],
                         record=j,length=n,channel=k,gain=float(gain.mean()),minimum=float(gain.min()),
                         maximum=float(gain.max()),cross=np.mean([float(v["other"])for v in a])))
    for ref in (0,1):
      for part in data.PANELS:
        for axis in (*AXES,"all"):
          for n in MEASURE:
            for k in (1,2,3,4,0):
                rows=[r for r in records if r["ref"]==ref and r["panel"]==part and axis in (r["axis"],"all")
                      and r["length"]==n and k in (r["channel"],0)]
                summary.append(dict(reference=ref,panel=part,axis=axis,length=n,channel=k,
                    files=len(set(r["record"]for r in rows)),estimates=len(rows)*16,
                    no_current=W[-1]if n==1 else 1.,retained=np.mean([r["gain"]for r in rows]),
                    minimum=min(r["minimum"]for r in rows),maximum=max(r["maximum"]for r in rows),
                    other=np.mean([r["cross"]for r in rows])))
    export(ROOT/"report/free_response.csv",summary)
    export(ROOT/"report/free_responses.csv",records)
    write(ROOT/"report/free_sensitivity.json",dict(files=108,rows=len(records),samples=len(records)*16,
             magnitude_A=MAG,baseline_error=max(checks),source=signed(__file__,data.__file__,fit.__file__)))
    print(len(records),len(summary),max(checks),flush=True)


def pilot():
    fit.fixed()
    d=data.get()
    tr,ix=data.split(d,"x",0)
    cuts=samples(d,ix)[::16]
    old=ROOT/"pilot/past50_a.pt"
    rows,_=check(d,cuts,ix,old,None,True)
    print(len(rows),"software interventions on a pilot",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="summary":
        aggregate()
    else:
        trial(sys.argv[1],int(sys.argv[2]))
