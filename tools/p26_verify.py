"""Rebuild the published checks or audit a complete P26 working set. No device access."""
from pathlib import Path
import argparse,json,subprocess,sys
from p26_score import sha,ROOT,RES,validate
import p26_score,p26_public_score,p26_repeat_score,p26_id_score,p26_risk
from p26_score import table
import p26_alias


def original_receipt(work):
    # For independent retrains (--assemble only in a new worktree).
    import p26_train as tr
    entries=[]
    for path in sorted((work/"private/fits").glob("*/done.json")):
        obj=json.loads(path.read_text())
        cfg=obj.pop("cfg")
        if cfg["steps"]!=256:continue
        assert obj["sha"]==sha(path.with_name("final.pt"))
        entries.append(dict(**obj,mode=cfg["mode"],seed=cfg["seed"],order=cfg["order"],inputs=cfg["inputs"]))
    assert len(entries)==18
    return dict(code={**tr.CODE,"p26_robust.py":sha(ROOT/"tools/p26_robust.py")},models=entries,
                steps=256,train=19122001,eval_root=26122001,parents=1024,physical_device=False)


def check_files(work):
    train=validate()
    assert original_receipt(work)==train
    checkpoints={}
    for group,model_path in (("models","fits"),("id","id")):
        for path in sorted((work/"private"/model_path).glob("*/done.json")):
            r=json.loads(path.read_text())
            assert r["sha"]==sha(path.with_name("final.pt"))
            assert path.with_name("resume.pt").is_file()
            checkpoints[r["sha"]]=path
    assert len(checkpoints)==33
    for f in ("p26_training.json","p26_repeat.json","p26_id.json"):
        for rec in json.loads((RES/f).read_text())["models"]:assert rec["sha"] in checkpoints
    public=json.loads((RES/"p26_public_data.json").read_text())["fits"]
    for key,expected in public:
        paths=[work/"private"/d/"fits"/(key+".pt") for d in ("external","external_long")]
        match=[p for p in paths if p.is_file()]
        assert len(match)==1 and sha(match[0])==expected
    print("PASS 33 simulator checkpoints and optimizer files,",len(public),"external terminal fits")
    for tool,args in [("p26_core.py",[work,"--test"]),("p26_predict.py",[work,"--check"]),
                      ("p26_thermal.py",[work/"public"])]:
        subprocess.run([sys.executable,"-B",str(ROOT/"tools"/tool),*args],check=True)


def main():
    import csv
    cli=argparse.ArgumentParser()
    cli.add_argument("--source",type=Path,default=RES,help="P11 public summary folder")
    cli.add_argument("--work",type=Path)
    cli.add_argument("--assemble",type=Path,help="write the receipt for your own retraining, then stop")
    a=cli.parse_args()
    if a.assemble:
        path=RES/"p26_training.json"
        with path.open("x") as f:json.dump(original_receipt(a.assemble),f,sort_keys=True,indent=2)
        return
    p26_score.main(False)
    p26_repeat_score.main(False)
    p26_id_score.main(False)
    p26_risk.main(False)
    p26_public_score.score(a.source,False)
    with (RES/"p26_alias_rows.csv").open(encoding="utf8") as f:
        table("alias",p26_alias.aggregate(list(csv.DictReader(f))),False)
    if a.work:
        check_files(a.work)
        table("alias_rows",p26_alias.collect(a.work),False)
    print("PASS P26 verification")


if __name__=="__main__":
    main()
