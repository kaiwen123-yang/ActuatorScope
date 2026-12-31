"""Entry-point repair. Original graph failed before its first experiment. Preserve its record."""
import dataclasses,os,sys,json
from pathlib import Path
import mx_wbaxis as study
study.json=json
def plan():
    return {k:dataclasses.replace(v,script="mx_wbaxis2.py",files=v.files+("mx_wbaxis.py",))
            for k,v in study.plan().items()}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":study.collect_all(out)
    else:study.run(int(sys.argv[1]),int(sys.argv[2]),out)
