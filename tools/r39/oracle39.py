"""Reveal M benchmark teacher states only after all models have locked their predictions."""
from base39 import *
from choices39 import P, METHODS, KINDS, CELLS, path, files, ctrl, sample
import program_replay38 as replay
import closed38 as sim
import control_audit38 as audit

T = P/"true"
T.mkdir(exist_ok=True)


def result(tag,k):
    return T/f"{tag}_{k}.npz"


def read_locked(tag,kind):
    lock=read(P/"locked.json")
    assert len(lock["methods"])==len(METHODS)
    for m in METHODS:
        seal=files(m)[-1]
        assert sha(seal)==lock["methods"][m]
        f=path(m,tag,kind)
        assert sha(f)==read(seal)["records"][f.name]
        yield load(f)


def cell(tag,kind,limit=None):
    sets=list(read_locked(tag,kind))
    common=sets[0]["plans"][:limit,0]
    batch=[common]
    for r in sets:
        np.testing.assert_array_equal(common,r["plans"][:limit,0])
        np.testing.assert_array_equal(common[:,:10],r["plans"][:limit,1,:10])
        np.testing.assert_array_equal(r["delta"][:limit,0,:10],r["delta"][:limit,1,:10])
        batch.append(r["plans"][:limit,1,10:])
    bank=np.concatenate(batch,1)
    assert bank.shape==(len(common),87,20)and not bank[:,:,0].any()
    np.testing.assert_array_equal(bank[:,0],bank[:,1])
    i=KINDS.index(kind)
    v,h=[ctrl.subset(ctrl.pred.profile(sample.data(tag,truth),i),slice(0,limit))for truth in (False,True)]
    ref=v["ref"][:,:20].astype("d")
    base,origin=replay.baseline(kind,v,h)
    parts=[]
    n=len(ref)
    for j in range(0,bank.shape[1],10):
        y=replay.replay(kind,v,h,bank[:,j:j+10])
        np.testing.assert_array_equal(y[:,:,0],np.broadcast_to(base[:,None,0],y[:,:,0].shape))
        if j==0:
            np.testing.assert_array_equal(y[:,0],base)
            np.testing.assert_array_equal(y[:,1],base)
        c=sim.costs(y,ref,h["past"])
        for a in range(y.shape[1]):
            np.testing.assert_allclose(c[:,a],audit.recompute(y[:,a],h["past"],ref),rtol=0,atol=1e-9)
        parts.append(c)
    cost=np.concatenate(parts,1)
    np.testing.assert_allclose(cost[:,0],origin,rtol=0,atol=1.e-9)
    d=sim.effects(cost)
    assert np.all((d[:,:,5:9]<=sim.EPS)|(d[:,:,1:5]>sim.EPS))
    assert np.isfinite(d).all()
    print(tag,kind,n,len(bank[0]),"plans",flush=True)
    f=result(tag,kind) if limit is None else T/"probe.npz"
    save(f,delta=d,baseline=cost[:,0],commands_hash=np.frombuffer(bytes.fromhex(digest(bank)),dtype="u1"))
    assert load(f,"commands_hash")["commands_hash"].tobytes().hex()==digest(bank)
    if limit is not None:
        f.unlink()


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        for tag,k in CELLS[::5]:
            cell(tag,k,8)
    elif sys.argv[1]=="queue":
        from jobs39 import run,job
        jobs=[job(f"truth_{j:02d}",["oracle39.py",tag,k],[result(tag,k)],
            sources=[SRC/"choices39.py"],inputs=[P/"locked.json"]) for j,(tag,k)in enumerate(CELLS)]
        run("reveal2",jobs,dict(cpu=12,gpu=1),check="--check" in sys.argv)
    else:
        cell(*sys.argv[1:])
