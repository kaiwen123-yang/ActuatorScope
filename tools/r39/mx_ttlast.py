"""Generate corrected descriptor columns without replacing original receipts."""
from mx_ttcols import inputs,Task,Path,os,DIR,result
from tt_columns import rebuild
from qx_stats import export
from mx_flow import verify
import csv
def plan():
    return {"summary":Task("mx_ttlast.py",files=("tt_columns.py","mx_ttcols.py","tm_program.py","mx_tnexec.py",
       "qx_stats.py",DIR/"ttplan/summary/done.json",*inputs("tt")))}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    v=rebuild("tt",out)
    with (verify(DIR/"ttplan/summary")/"times.csv").open()as f:rows=list(csv.DictReader(f))
    for r in rows:
        q=r.pop("steps")
        r["extra_accepted_steps"]=0 if r["stage"]=="stale"else q
        r["first_accepted_steps"]=q if r["stage"]=="stale"else ""
    export(out/"times.csv",rows)
    result(v)
