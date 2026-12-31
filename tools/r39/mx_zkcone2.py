"""Re-run original cone jobs with an explicit command line import; keep original crash for audit."""
from pathlib import Path
import os,sys,dataclasses
import mx_zkcone as cone
def plan():
    return {k:dataclasses.replace(job,script="mx_zkcone2.py",files=job.files+("mx_zkcone.py",))
            for k,job in cone.plan().items()}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":cone.grade(out)
    else:dict(pre=cone.build,act=cone.execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
