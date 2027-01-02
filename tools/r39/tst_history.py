"""Verify a fixed Release inventory, with optional current metadata comparison. Never fetch binary assets by default."""
from pathlib import Path
import csv,json,hashlib,subprocess as sp,collections,re,sys,io,gzip
REP=Path(__file__).resolve().parents[2]/"experiments/r39"
REPO="kaiwen123-yang/ActuatorScope"
READS={"COMPLETE.json":(30190,12,"top_level_keys"),"fetch_history.py":(5279,97,"lines"),
       "history.csv.gz":(360492,6961,"lines_including_header"),"restore_history.py":(3062,60,"lines"),
       "r38-registered-outputs.csv.gz":(261914,5644,"lines_including_header"),
       "r36-p1s-score-receipts.zip":(1356852,21,"zip_members"),
       "r39-registered-outputs.csv.gz":(1919815,20243,"lines_including_header"),
       "ActuatorScope-d54-20261224.zip":(2456778,193,"zip_members"),
       "r36-p1t-score-receipts.zip":(2657465,21,"zip_members"),
       "p15-simulation-dev.zip":(45218637,138,"zip_members"),
       "p15-simulation-repeat.zip":(94292197,244,"zip_members"),
       "p15-simulation-shift.zip":(47023627,244,"zip_members"),
       "arrival-000.tar.zst":(79181522,10,"regular_members")}
def remote():
    u=json.loads(sp.check_output(["gh","api","repos/"+REPO+"/releases?per_page=100"]))
    return {(r["tag_name"],a["name"]):a for r in u if not r["draft"]for a in r["assets"]}
def digest(p):
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()
def metadata(a):
    assert a["state"]=="uploaded" and a["size"]>0 and re.fullmatch("sha256:[a-f0-9]{64}",a["digest"])
    return str(a["id"]),str(a["size"]),a["digest"][7:]
def check(path=REP/"tst_releases.csv",live=False):
    with path.open(encoding="utf8",newline="")as f:rows=list(csv.DictReader(f))
    assert len(rows)==len({r["id"]for r in rows})==348
    assert len({r["tag"]for r in rows})==7
    assert sum(int(r["bytes"])for r in rows)==58293214408
    seen={};api=remote()if live else {}
    for r in rows:
        assert re.fullmatch("[0-9a-f]{64}",r["sha256"])
        if r["sample_check"]:
            assert r["name"]not in seen
            seen[r["name"]]=(int(r["bytes"]),int(r["sample_count"]),r["sample_check"])
        if live:
            assert metadata(api[r["tag"],r["name"]])==(r["id"],r["bytes"],r["sha256"])
    assert seen==READS and sum(s[0]for s in seen.values())==274767830
    return dict(attachments=len(rows),readback=len(seen),read_bytes=sum(s[0]for s in seen.values()),metadata_compared=bool(live))
def index_evidence(folder,receipt,live):
    p=folder/"COMPLETE.json"
    manifest=json.loads(p.read_text());tag=manifest["tag"]
    assert manifest["repo"]=="ActuatorScope"and tag=="d57-history-20261228"
    volume={v["name"]:v for v in manifest["volumes"]}
    assert len(volume)==165
    rec={};lines=collections.Counter()
    for name,v in volume.items():
        a=live[tag,name]
        assert metadata(a)==(str(v["id"]),str(v["bytes"]),v["sha256"])
        rec[tag,name]=("archive_index",v["files"])
    for name in ("COMPLETE.json","history.csv.gz","restore_history.py","fetch_history.py"):
        assert digest(folder/name)==metadata(live[tag,name])[2]
    with gzip.open(folder/"history.csv.gz","rt",encoding="utf8",newline="")as f:
        for r in csv.DictReader(f):
            a=volume[r["asset_name"]]
            assert (r["asset_id"],r["asset_bytes"],r["asset_sha256"])==(str(a["id"]),str(a["bytes"]),a["sha256"])
            lines[r["asset_name"]]+=1
    assert sum(lines.values())==6960
    assert all(lines[k]==v["files"]for k,v in volume.items())
    tag="d57-history-20270101"
    for (lab,name),a in live.items():
        if lab!=tag:continue
        assert re.fullmatch(r"arrival-\d+\.tar\.zst",name)
        q=json.loads((receipt/(name+".sent")).read_text())
        assert name==q["name"]and metadata(a)==(str(q["id"]),str(q["size"]),q["sha256"])
        d=json.loads((receipt/(name+".listing")).read_text())
        rec[tag,name]=("transfer_receipt",len(d["rows"]))
    assert sum(v[1]for (t,k),v in rec.items()if t==tag)==960
    assert len(rec)==336
    return rec
if __name__=="__main__":
    assert set(sys.argv[1:])<={"--live"}
    print(json.dumps(check(live="--live"in sys.argv)))
