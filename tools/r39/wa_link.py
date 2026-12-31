"""Allow a completion dependency on another registered join, including its future jobs."""
import wa_follow as base
from types import FunctionType
import os,sys,json
from pathlib import Path
def marker(key):
    if key.startswith("joined_"):
        name=key[len("joined_"):]
        assert name.isalnum()
        return base.DIR/("wajoin_"+name)/"exit","as39-wajoin_"+name
    return base.marker(key)
def bind(method,**scope):
    return FunctionType(method.__code__,dict(method.__globals__,**scope),argdefs=method.__defaults__)
def register(doc):
    pins=base.register(doc)
    p=Path(__file__).resolve()
    pins[p.name]=base.digest(p)
    return pins
wait=bind(base.wait,marker=marker)
start=bind(base.start,marker=marker,register=register,__file__=str(Path(__file__).resolve()))
work=bind(base.work,register=register,wait=wait)
if __name__=="__main__":
    op,key=sys.argv[1:3]
    assert __debug__ and op in ("start","run") and key.isalnum()and os.environ["CODEX_HOOK"]=="0"
    home=base.DIR/("wajoin_"+key)
    if op=="start":start(home,json.loads(sys.argv[3]))
    else:work(home)
