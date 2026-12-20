"""Non-privileged gates. Decide on the entire policy once, before any action."""
import argparse
import json
from time import monotonic
import numpy as np
from p17_drive import OUT, WORK, build, sample, hash_file, config, Path
from p17_readout import TEST


def features(e, rx, plan, gain, ref, pre):
    from p16_shadow import rt
    result = []
    for method in (0,4):
        packet = rt.packets(rx[200:],40)
        with rt.Observer(e,rx[:200],plan,gain,ref,pre,cut=200,signed=False,events=False) as m:
            cut = e.lib.drive17_init(m.ptr,packet.ctypes.data,method)
            assert cut==(200 if method==0 else 240)
            a,b,c = np.empty((49,200)),np.empty((4,16)),np.empty(4)
            pick = e.lib.drive17_next(m.ptr,0,0,packet.ctypes.data,method,
                                      a.ctypes.data,b.ctypes.data,c.ctypes.data)
            assert 0 <= pick < 49
            # The native call above completes both plan and update in one step.
            m.ready = True
            f = m.features()
            # Same last 120 slots in both fits. Held packets contribute zero in both.
            robust = (np.sqrt(1.+(f["innovation"]/3.)**2)-1.).mean((1,2))
            loss = f["weight"]@robust
            score = sum(f["weight"][j]*f["raw_cost"][j] for j in range(4))
            assert score.argmin()==pick
            result.extend((loss,pick))
    return [*result,rx[-1,7],rx[-1,6]]


def run(worker,jobs):
    e = build()
    folder = WORK/"gates"
    folder.mkdir(exist_ok=True,parents=True)
    cfg = dict(source=hash_file(Path(__file__)),drive=config())
    for panel,offset in [(p,i) for i in range(0,256,8) for p in TEST][worker::jobs]:
        path = folder/f"{panel}_{offset}.npz"
        meta = path.with_suffix(".json")
        if not meta.exists():
            start = monotonic()
            d,pre,_,_,digest = sample(panel,offset)
            x = np.array([features(e,*(d[k][i] for k in ("rx","plan","gain","ref")),pre[i])
                          for i in range(len(pre))])
            assert x.shape==(64,6) and np.isfinite(x).all()
            np.savez(path,x=x,digest=np.array([digest]))
            meta.write_text(json.dumps(dict(cfg,panel=panel,offset=offset,sha=hash_file(path))))
            print(panel,offset,"PASS",round(monotonic()-start,2),flush=True)
        assert json.loads(meta.read_text())==dict(cfg,panel=panel,offset=offset,sha=hash_file(path))


def collect():
    out = {}
    for panel in TEST:
        values, digests = [], []
        for i in range(0,256,8):
            path = WORK/"gates"/f"{panel}_{i}.npz"
            assert json.loads(path.with_suffix(".json").read_text())==dict(
                source=hash_file(Path(__file__)),drive=config(),panel=panel,offset=i,sha=hash_file(path))
            with np.load(path,allow_pickle=False) as z:
                values.append(z["x"])
                digests.append(z["digest"])
        x = np.concatenate(values)
        with np.load(OUT/f"p17_{panel}.npz",allow_pickle=False) as f:
            np.testing.assert_array_equal(f["inputs"],np.concatenate(digests))
            np.testing.assert_array_equal(f["pairs"][:,[0,4],0],x[:,[1,3]])
        out[panel] = x
    np.savez_compressed(OUT/"p17_gate.npz",**out)
    print("PASS same decisions, same exogenous streams")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--worker",type=int,default=0)
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--collect",action="store_true")
    args=cli.parse_args()
    assert 0 <= args.worker < args.jobs
    collect() if args.collect else run(args.worker,args.jobs)
