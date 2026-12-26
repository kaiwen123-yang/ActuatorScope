"""R36 historical synthetic summaries: verify and restore exact JSON without storing duplicate tables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re

HERE = Path(__file__).resolve().parents[2]
OLD = HERE/"experiments/r36"
OUT = HERE/"experiments/r38"
CODE = HERE/"tools/r36"
TAGS = ["cal","dev"]
BASE = ["b2_guard_dev","b2_decisions_dev","b2_accept_dev"]


def read(p):
    return json.loads(Path(p).read_text())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def canonical(v):
    return (json.dumps(v,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()


def public_check(x):
    """Only the reviewed schema names, scalar aggregates and code hashes."""
    if isinstance(x,dict):
        for k,v in x.items():
            assert re.fullmatch(r"[a-zA-Z0-9_.+ -]{1,64}",k)
            public_check(v)
    elif isinstance(x,list):
        assert len(x)<=50
        for y in x:
            public_check(y)
    elif isinstance(x,str):
        assert re.fullmatch("[a-f0-9]{64}|[a-zA-Z0-9_.+ -]{1,40}",x)
    else:
        assert x is None or isinstance(x,(int,float,bool))


def dump(name,v):
    target = OUT/name
    data = canonical(v)
    assert not target.exists() or target.read_bytes()==data
    target.write_bytes(data)


def build(src):
    index = {}
    def item(key,kind):
        p = src/(key+".json")
        raw = p.read_bytes()
        q = json.loads(raw)
        assert q["design"]=="AS-R36B" and q["scope"]=="development_only"
        assert q["hardware"] is q["sealed"] is False and canonical(q)==raw
        if key!="d3pilot":
            assert q.get("parents",q.get("n"))==2048
        public_check(q)
        assert key not in index
        index[key] = dict(bytes=len(raw),sha256=digest(raw),basis=kind)
        return q

    # These are preliminary versions, including the obsolete single-precision diagnostic.
    for k in BASE:
        v = item(k,"historical")
        assert v["source"]==digest((CODE/(k[:-4]+".py")).read_bytes())
        dump("legacy_"+k+".json",v)
    pilot = item("d3pilot","d3")
    d3 = read(OLD/"d3.json")
    assert all(v==d3["groups"][k] for k,v in pilot["groups"].items())
    index["d3pilot"].update(groups=sorted(pilot["groups"]),new_models=pilot["new_models"])
    for part in TAGS:
        for rule in ("avg","interval","point"):
            prefix = f"b4_compare_{part}_{rule}_physical"
            key = prefix+"_joint_matched"
            doc = read(OLD/(key+".json"))
            for name in (prefix,prefix+"_joint"):
                v = item(name,key)
                for section in ["methods","pairs"]:
                    assert all(x==doc[section][k]for k,x in v[section].items())
                    index[name][section] = sorted(v[section])
                index[name]["models"] = v["models"]
        grid = read(OLD/f"b2_grid_{part}.json")["results"]
        ids = read(OLD/f"b2_choice_{part}.json")["signature"]
        suffix = {"extras":{}}
        for mode in sorted(grid):
            value = item(f"b2_value_{part}_{mode}","b2_grid_"+part)
            gate = item(f"b2_gate_{part}_{mode}","b2_grid_"+part)
            assert value["code"]==gate["signature"]==ids[:24]
            assert gate["source"]==ids[24]==digest((CODE/"b2_veto.py").read_bytes())
            assert value["source"]==ids[25]==digest((CODE/"b2_value_score.py").read_bytes())
            assert value["summary"].pop(mode)==grid[mode]["value"]
            if "controls" not in suffix:
                suffix["controls"] = value["summary"]
            else:
                assert suffix["controls"]==value["summary"]
            old = grid[mode]["gate"]
            assert set(old)==set(gate["methods"])
            extra = {}
            for k,g in gate["methods"].items():
                assert all(g.pop(a)==b for a,b in old[k].items())
                extra[k] = g
            suffix["extras"][mode] = extra
        dump("legacy_extra_"+part+".json",suffix)
    dump("legacy_index.json",index)


def restore(target=None):
    index = read(OUT/"legacy_index.json")
    assert len(index)==48
    count = 0
    for key,row in index.items():
        assert re.fullmatch("[a-z0-9_]+",key)
        if key in BASE:
            v = read(OUT/("legacy_"+key+".json"))
        elif key=="d3pilot":
            v = read(OLD/"d3.json")
            v["groups"] = {k:v["groups"][k]for k in row["groups"]}
            v["new_models"] = row["new_models"]
        elif key.startswith("b4_compare"):
            v = read(OLD/(row["basis"]+".json"))
            v["models"] = row["models"]
            for k in ["methods","pairs"]:
                v[k] = {a:v[k][a]for a in row[k]}
        else:
            _,kind,part,mode = key.split("_")
            grid = read(OLD/f"b2_grid_{part}.json")
            ids = read(OLD/f"b2_choice_{part}.json")["signature"]
            extra = read(OUT/f"legacy_extra_{part}.json")
            v = dict(design="AS-R36B",scope="development_only",sealed=False,hardware=False,
                     parents=grid["n"],root=grid["root"])
            x = grid["results"][mode]
            if kind=="value":
                v.update(code=ids[:24],source=ids[25],summary={mode:x["value"],**extra["controls"]})
            else:
                assert kind=="gate"
                v.update(signature=ids[:24],source=ids[24],mode=mode,
                    methods={k:{**g,**extra["extras"][mode][k]}for k,g in x["gate"].items()})
        raw = canonical(v)
        assert len(raw)==row["bytes"] and digest(raw)==row["sha256"],key
        if target is not None:
            target.mkdir(exist_ok=True,parents=True)
            out = target/(key+".json")
            if out.exists():
                assert out.read_bytes()==raw
            else:
                with out.open("xb") as f:
                    f.write(raw)
        count += len(raw)
    print("restored in memory",len(index),count)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true",help="rebuild from original controlled exports")
    parser.add_argument("--restore",type=Path,help="optional output location, never overwrite changed files")
    a = parser.parse_args()
    if a.build:
        build(Path(os.environ["RUN"])/"exports")
    restore(a.restore)
