"""Aggregate the immutable KV causal, blinded-bank and density-exception receipts together."""
from mx_kvpairfix import *
import mx_kvpairfix as reducer
def archived(key):
    assert key in inventory()
    return verify(inventory()[key])
def inventory():
    return {"add5":DIR/"kvpairfix/add5",**{k+str(i):ORIG/(k+str(i))for k in ("d","t")for i in range(0,C_N,2)}}
def plan():
    states=[summary(DIR/k)for k in ("kvcauses","kvpaired","kvpairfix")]
    assert [(q["state"],q["done"])for q in states]==[("failed",72),("failed",71),("failed",1)]
    sources=LIVE_FILES+("mx_kvcauses.py","mx_kvpaired.py","mx_kvpairfix.py")
    logs=tuple(DIR/k/"state.json"for k in ("kvcauses","kvpaired","kvpairfix"))
    receipts=tuple(v/"done.json"for v in inventory().values())
    other=tuple(DIR/"kvpaired"/f"add{i}"/"done.json"for i in range(C_N)if i!=5)
    return {"summary":Task("mx_kvcounter.py",("summary",),files=sources+logs+receipts+other)}
if __name__=="__main__":
    reducer.dep=archived
    reducer.close(Path(os.environ["MX_OUT"]))
