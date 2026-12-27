"""Verify the original locked predictions and independently rebuild cross-day metrics."""
from base39 import OUT, SRC, read, write, export, sha, signed, table, load, digest
import numpy as np
import contact_source38 as archive
import contact_score38 as old
import contact_fit38 as m

D = m.ROOT
T = OUT / "contact"
T.mkdir(exist_ok=True)
MODES = ("fast","grid50")


def verify():
    m.setup()
    raw = read(D/"verified.json")
    receipt = read(D/"contact_result.json")
    seal = read(m.SEAL)
    assert receipt["source"] == old.provenance()
    assert receipt["after"] == sha(m.SEAL) and seal["source"] == m.source()
    assert seal["input"] == sha(D/"contact_checked.json")
    assert len(raw["data"]) == 57
    total = 0
    for k,r in raw["data"].items():
        buf = archive.unpack(k,r["source"])
        total += len(buf)
        assert digest(np.frombuffer(buf,dtype=np.uint8)) == r["sha256"]
        del buf
    assert not old.check() and not receipt["full_repeats"]
    for k,v in receipt["tables"].items():
        assert sha(D/k) == v
    assert all(not int(a["equal_fast"]) and not int(a["equal_grid50"]) for a in table(D/"contact_overlap.csv"))
    print("verified members", total, flush=True)
    count = 0
    for mode in MODES:
        assert sha(m.C/(mode+"_fit.json")) == seal["weights"][mode]
        net = m.networks(mode)
        for k in m.DEV:
            path = m.predfile(k,mode)
            assert seal["predictions"][path.name] == sha(path)
            a = load(path)
            measured = m.measured(k)
            x = m.view(measured,mode)
            for name,p in m.infer(mode,net,x).items():
                np.testing.assert_array_equal(p,a[name])
                count += 1
            # Change measurements strictly after a fixed cutoff. Keep all timestamps.
            j = len(x["at"])//2
            b = measured["joint"].copy()
            b[measured["joint_time"]>x["at"][j]] += 7.5
            xx = m.view(dict(measured,joint=b),mode)
            for name in xx:
                np.testing.assert_array_equal(xx[name][:j+1],x[name][:j+1])
    assert count == 912
    return dict(sha256_original=sha(D/"contact_result.json"),locked_arrays=count,source_bytes=total,
                members=len(raw["data"]),prefix_checks=76,source=signed(__file__,SRC/"base39.py"))


def sensor(k):
    # Rebuild the clock and target without calling contact_fit38.external.
    b = load(m.bag.file(k))
    a = b["external_time"]
    f = b["external"][:,:3]
    t = np.arange(b["joint_time"][0]+200000000,b["joint_time"][-1]+1,2000000)
    ii = np.searchsorted(a,t+1)-1
    full = (ii>=0)&(t>=a[0]+250000000)&(t-a[ii]<=40000000)
    base = np.quantile(f[a<a[0]+250000000],.5,axis=0)
    y = np.sqrt(np.square(f[ii]-base).sum(1))
    run = np.lib.stride_tricks.sliding_window_view((y>=20)&full,6)
    idx = np.flatnonzero(run.all(1)&(ii[:-5]!=ii[5:]))[0]
    return t,y,full,idx


def analyze():
    rows, samples, detail = [], [], []
    errors = []
    phases = {(a["mode"],a["record"],a["method"]+"_"+a["seed"],a["phase"]):a
              for a in table(D/"contact_phases.csv")}
    scores = {(a["mode"],a["record"],a["method"]+"_"+a["seed"]):a for a in table(D/"contact_scores.csv")}
    coverage = {a["record"]:a for a in table(D/"contact_coverage.csv")}
    for k in m.DEV:
        t,y,ok,e = sensor(k)
        assert int(coverage[k]["valid_ticks"]) == ok.sum()
        both = {mode:load(m.predfile(k,mode)) for mode in MODES}
        common = ok & both["fast"]["valid"] & np.repeat(both["grid50"]["valid"],10)[:len(t)]
        assert common.sum()==int(coverage[k]["common_ticks"])
        tick = np.arange(len(t))
        early = ok&(tick>=e)&(tick<e+100)
        samples.append(dict(record=k,common_fraction=common.sum()/ok.sum(),
           early_fraction=(common&early).sum()/early.sum(),first_zero_ms=coverage[k]["first_zero_ms"],
           uncovered_energy_fraction=float(y[ok&~common]@y[ok&~common]/(y[ok]@y[ok])),
           unavailable_floor_N=float(np.sqrt((y[ok&~common]@y[ok&~common])/ok.sum()))))
        for mode,d in both.items():
            step = 1 if mode=="fast" else 10
            assert np.array_equal(t[::step],d["at"])
            for name,p in d.items():
                if name in ("at","motion","valid"):
                    continue
                pred = np.repeat(p.astype(float),step)[:len(t)]
                alarm = (p>=20)&ok[::step]
                right = step*(np.flatnonzero(alarm[:-1]&alarm[1:])+1)
                false = bool((right<e).any())
                hit = bool(((right>=e+step)&(right<e+100)).any())
                stored = scores[mode,k,name]
                assert int(stored["false_before"])==false and int(stored["early_hit"])==hit
                info = dict(record=k,mode=mode,method=name.split('_')[0],seed=name.split('_')[1],
                            pre=int(false),detected=int(hit),clean_hit=int(hit and not false))
                for label,mask in [("whole",ok),("common",common),("early",early),("first40",early&(tick<e+20))]:
                    err = np.sqrt(np.average(np.square(pred[mask]-y[mask])))
                    expected = phases[mode,k,name,label]
                    assert mask.sum()==int(expected["ticks"])
                    errors.append(abs(err-float(expected["rmse_N"])))
                    info[label+"_N"] = float(err)
                detail.append(info)
    assert len(errors)==3648 and max(errors)<1.e-8
    export(T/"cross_coverage.csv",samples)
    export(T/"cross_trials.csv",detail)
    for mode in MODES:
        for method in m.METHODS:
            group = [r for r in detail if r["mode"]==mode and r["method"]==method]
            row = dict(mode=mode,method=method,n_records=len(m.DEV),n_seed_trials=len(group))
            for col in ["whole_N","common_N","early_N","first40_N"]:
                values = [np.mean([r[col] for r in group if r["record"]==k]) for k in m.DEV]
                row[col] = float(np.mean(values))
                base = [r[col]for r in detail if r["mode"]==mode and r["method"]=="zero"]
                row["better_zero_"+col[:-2]] = int((np.array(values)<base).sum())
            for key in ("pre","detected","clean_hit"):
                row[key] = sum(r[key] for r in group)
            rows.append(row)
    export(T/"cross_summary.csv",rows)
    changes = table(D/"contact_changes.csv")
    interval = {}
    for dy in ["03","04"]:
        for signal in ("effort","position"):
            g = [r for r in changes if r["record"].startswith(dy)and r["view"]==signal]
            interval[dy+"_"+signal]=dict(n=len(g),median_unchanged=float(np.median([float(r["fraction_identical"])for r in g])),
                median_change_ms=float(np.median([float(r["median_change_ms"])for r in g if r["median_change_ms"]])))
    return dict(interval=interval,rmse_checks=len(errors),max_gap_N=float(max(errors)),
                means={k:float(np.mean([r[k]for r in samples]))for k in samples[0] if k not in ("record","first_zero_ms")})


if __name__ == "__main__":
    meta = verify()
    meta.update(analyze())
    write(T/"cross_check.json",meta)
    print(meta)
