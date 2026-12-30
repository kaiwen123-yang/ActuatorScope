"""Restore the Student-t import for summarizing the immutable KV matched runs."""
from pathlib import Path
from scipy.stats import t as student
from mx_flow import summary,Task,verify,DIR
import mx_kvmatch as original
import os

def plan():
    source=DIR/"kvmatch"
    state=summary(source)
    assert state["failed"]==["summary"]and state["done"]==144 and state["state"]=="failed"
    files=original.LIVE_FILES+("mx_kvmatch.py","mx_kvcauses.py","mx_kvcounter.py",source/"state.json",source/"manifest.json")
    return dict(summary=Task("mx_kvmatched.py",("summary",),files=files+tuple(source/f"t{i}"/"done.json"for i in range(72))))
if __name__=="__main__":
    original.student=student
    original.dep=lambda key:verify(DIR/"kvmatch"/key)
    original.score_match(Path(os.environ["MX_OUT"]))
