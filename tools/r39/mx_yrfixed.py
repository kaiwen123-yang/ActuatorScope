"""The old 443 short arm was made from robust (0.95), not from coarse (3). Other arms are unchanged."""
from mx_yadirect import bound
import yr_signal as s
KEYS=("old443","old446")
def names(k):return ("robust",)if k=="old443"else s.dimension(k)
def plan():
    from dataclasses import replace
    q=s.prepare(KEYS,"mx_yrfixed.py")
    return {k:replace(v,files=(*v.files,"mx_yadirect.py"))for k,v in q.items()}
if __name__=="__main__":
    one=bound(s.plan_one,dimension=names)
    bound(s.entry,dimension=names,plan_one=one)(KEYS)
