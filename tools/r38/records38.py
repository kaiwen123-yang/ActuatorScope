"""Read only previously authorized development recordings. No device or network functions."""
import csv
import hashlib
from pathlib import Path
import sys
from collections import Counter

import numpy as np

from core38 import D, DOC, ROOT, sha, read, load, write, save, signed

sys.path[:0] = [str(ROOT), str(ROOT/"tools"), str(ROOT/"tools/r36")]
from tools.bench import p24_wave as wave
from tools.bench.p22_events import records
from tools.public11.records import pace
from tools.p09_external import motor_check
import common as original

STORE = D/"records"
STORE.mkdir(exist_ok=True,mode=0o700)
SOURCE = D.parent.parent
AK = SOURCE/"p28/ak"
PUBLIC = SOURCE/"p26/public"
DATA = D.parent/"data"


def export_csv(name,rows):
    p = STORE/name
    with p.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check_public():
    manifest = PUBLIC/"SHA256SUMS"
    assert sha(manifest) == "03aaa307714d0519789d986817a8ea0eb3d9ceb33e9803d3c2e65c71ec0f5afb"
    items = [r.split(maxsplit=1)for r in manifest.read_text().splitlines()]
    assert len(items)==622
    found = {}
    for h,name in items:
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        p = PUBLIC/name
        if not p.is_file():
            continue
        assert "test" not in p.parts and sha(p)==h
        found[name] = h
    assert len(found)==562 and len(found)==len(set(found))
    return found


def verify(tag, blocks):
    cache = DATA/(tag+".npz")
    stored = load(cache)
    for k,name in enumerate(["x","u","y"]):
        actual = np.concatenate([row[k]for row in blocks])
        np.testing.assert_array_equal(stored[name],actual)
    rec = np.repeat(np.arange(len(blocks)),[len(b[0])for b in blocks])
    np.testing.assert_array_equal(stored["rec"],rec)
    return dict(sha256=sha(cache),records=len(blocks),windows=len(rec),axes=stored["y"].shape[1])


def single():
    rule = read(ROOT/"results/p29_ak.json")
    files = {}
    for k,h in rule["inputs"].items():
        p = AK/"P22"/k if k.endswith(".csv") else AK/k/"raw.log"
        assert sha(p)==h
        files[k] = h
    for tag,h in rule["derived"].items():
        assert sha(AK/tag/"events.csv")==h
        files[tag] = h
    ev = wave.read(AK/"band/events.csv")
    assert len(ev)==27610
    pieces,rows,clock = {},[],[]
    for kind in wave.WAVES:
        for rep in (1,2,3):
            group = [x for x in ev if x["kind"]==kind and int(x["repetition"])==rep]
            tx = [x for x in group if x["phase"]=="target_request"]
            rx = [x for x in group if x["phase"]=="response"]
            get = lambda rows,ch:np.array([float(row[ch])for row in rows])
            ts,t = get(tx,"mono_ns")*1e-9,get(rx,"mono_ns")*1e-9
            q = np.deg2rad(get(rx,"raw_deg"))
            i = get(rx,"iq_A")
            u = np.deg2rad(get(tx,"target_deg"))
            assert (ts<t).all() and (t[:-1]<ts[1:]).all()
            rows.append(original.windows(t,q[:,None],i[:,None],u[:,None],np.ones(len(q),bool),np.zeros(len(q)),
                                         .030,ts,.020))
            val = wave.build(ev,kind,rep)
            pieces[kind,rep] = val
            clock.append(dict(kind=kind,repeat=rep,requests=len(tx),windows=len(val["y"]),
                              elapsed_ms=float(val["elapsed"].mean()),
                              dt_ms=float(np.median(np.diff(t))*1000.)))
    m = verify("K",rows)
    return pieces,dict(source=files,cache=m,timing=clock)


def arm():
    folder = DATA/"h/dev108"
    metadata = DATA/"h/metrics.tsv"
    assert sha(folder/"SHA256SUMS")=="a470742b3e67e587d5ee6bbf9c51a4bc34c742e296ba96b84747a61ae49b5198"
    assert sha(metadata)=="83ba641493fb2fffc31f2fdc9440bf7c92d3dfdcf5dcfd180b5e3a1e807fcf4a"
    checks = {line.split()[1]:line.split()[0]for line in (folder/"SHA256SUMS").read_text().splitlines()}
    assert len(checks)==len(set(checks.values()))==108
    table = {r["id"]:r for r in csv.DictReader(metadata.open(),delimiter="\t")}
    unique = set()
    output = {}
    for group,n in [("train",96),("validation",12)]:
        blocks,families = [],[]
        for p in sorted((folder/group).glob("*/command.npz")):
            assert sha(p)==checks[p.relative_to(folder).as_posix()]
            m = table[p.parent.name]
            assert group==m["split"]
            families.append(m["family"])
            x = load(p)
            t,cmd,ok = x["t_ns"],x["submitted_ns"],x["valid"]
            q,i,u = x["q_rad"],x["current_A_sdk"],x["goal_rad"]
            assert not x["force_valid"].any()
            assert (x["source_ns"][ok]<=t[ok,None]).all() and (cmd[ok]<=t[ok]).all()
            assert np.allclose(x["current_i16"]*.001,i)
            identity = hashlib.sha256(u.tobytes()+x["goal_width_m"].tobytes()).digest()
            assert identity not in unique
            unique.add(identity)
            blocks.append(original.windows(t*1e-9,q,i,u,ok,x["segment"],.075,cmd*1e-9,.05))
        assert len(blocks)==n and len(set(families))==12
        output[group] = verify("H_"+group,blocks)
    return output


def public_single():
    rows,groups = [],[]
    for r in pace(PUBLIC/"P11"):
        t = r.t.ravel()
        ix = np.arange(0,len(t),max(1,round(.02/float(np.median(np.diff(t))))))
        q,i,u = r.q[ix],r.aux[ix,1:2],r.u[ix]
        v = t[ix]
        rows.append(original.windows(v[1:],q[1:],i[1:],u[:-1],np.ones(len(ix)-1,bool),
                                     np.zeros(len(ix)-1),.03,v[:-1],.02))
        groups.append(r.group)
    assert len(rows)==15 and len(set(groups))==5
    hold = sorted(set(groups))[-1]
    return {name:verify(name,[b for b,g in zip(rows,groups) if (g==hold)==test])
            for name,test in [("P",False),("PX",True)]}


def force_sensor(index):
    entries = []
    cuts = set()
    for part in ("train","validation"):
        for p in sorted((PUBLIC/"NAD/data/force_sensor").glob("*/"+part+"/*.csv")):
            digest = sha(p)
            assert digest==index[p.relative_to(PUBLIC).as_posix()] and digest not in cuts
            cuts.add(digest)
            axis = p.parent.parent.name
            isref = axis.endswith("_ref")
            with p.open(encoding="utf-8-sig") as f:
                rows = csv.reader(f)
                head = [x.strip() for x in next(rows)]
                x = np.array(list(rows),dtype=float)
            select = lambda a:x[:,[head.index(k) for k in a]]
            cols = lambda key:select([key+str(i) for i in range(1,5)])
            stamp = select(["timestamp"])[:,0]
            q,u,v,current = cols("pos"),cols("goal_pos"),cols("vel"),cols("current")*.001
            F = select(["force_x","force_y","force_z"])
            assert (np.diff(stamp)>0).all() and np.isfinite(x).all()
            assert (F==-999).all() if isref else (F!=-999).all()
            # Do not turn missing force sentinels into observed targets.
            entries.append(dict(part=part,axis=axis[6],direction=axis.removesuffix("_ref"),ref=isref,
                                stamp=stamp,q=q,u=u,v=v,current=current,force=None if isref else F))
    assert len(entries)==108
    return entries


def verify_all():
    original.verify()
    manifest = check_public()
    _,k = single()
    print("K",k["cache"],flush=True)
    h = arm()
    print("H",h,flush=True)
    p = public_single()
    print("P",p,flush=True)
    tm = motor_check.read(PUBLIC/"P11/tmotor")
    omx = force_sensor(manifest)
    g = {}
    for split in ("train","validation"):
        for flag in (False,True):
            entries = [r for r in omx if r["part"]==split and r["ref"]==flag]
            times = np.concatenate([np.diff(r["stamp"])for r in entries])
            g[split+("_reference" if flag else "_sensor")] = dict(
                records=len(entries),rows=sum(len(r["q"])for r in entries),
                dt_p50_ms=float(np.median(times)*1e3),max_gap_ms=float(times.max()*1e3))
    print("OMX",g,flush=True)
    write(STORE/"integrity.json",dict(ak=k,arm=h,pace=p,omx=g,source_manifest_size=622,
                                      raw_verified=len(manifest),tmotor_files=len(tm),
                                      tmotor_rows=sum(len(v)for v in tm.values()),
                                      code=signed(__file__,original.__file__,wave.__file__,
                                                  motor_check.__file__,ROOT/"tools/public11/records.py")))


if __name__=="__main__":
    verify_all()
