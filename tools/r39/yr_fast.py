"""Reuse the Cholesky prefix of the active set with the same 240-wide dot products.
When an active row leaves, only rows strictly preceding its prior position may be reused."""
from mx_yadirect import bound
import wa_solver,yh_policy,yl_policy,ym_runtime,mx_ymcheck
from functools import lru_cache
import hashlib,subprocess as sp,ctypes as ct,os,fcntl
from mx_flow import DIR,SRC
def source():
    x=(SRC/"dx_activeqp.cpp").read_text()
    def edit(a,b):
        nonlocal x
        assert x.count(a)==1,(a,x.count(a))
        x=x.replace(a,b)
    edit("W=48,K=72","W=240,K=240")
    edit("int ids[K],size=0,steps=0,rem=0;","int ids[K],size=0,steps=0,rem=0,keep=0;")
    edit("for(int j=0;j<size;++j){\n                for(int k=0;k<j;++k)G","for(int j=keep;j<size;++j){\n                for(int k=0;k<j;++k)G")
    edit("for(int j=0;j<size;++j){\n                for(int k=0;k<=j;++k){","for(int j=keep;j<size;++j){\n                for(int k=0;k<=j;++k){")
    edit("double alpha=1.;int gone=-1;","keep=size;double alpha=1.;int gone=-1;")
    edit("active[ids[gone]]=0;","keep=gone;active[ids[gone]]=0;")
    return x
@lru_cache(None)
def kernel():
    x=source()
    flags=["-O3","-std=c++17","-march=native","-fopenmp-simd","-mprefer-vector-width=512","-fPIC","-shared"]
    key=hashlib.sha256((x+str(flags)).encode()).hexdigest()[:24]
    folder=DIR.parent/"kernel";dest=folder/("yfact"+key+".so")
    with (folder/"yfact.lock").open("a")as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if not dest.exists():
            temp=dest.with_suffix(".build"+str(os.getpid()))
            sp.run(["g++",*flags,"-x","c++","-","-o",str(temp)],input=x,text=True,check=True)
            temp.replace(dest)
    fn=ct.CDLL(str(dest)).active_direction
    fn.restype=ct.c_int;fn.argtypes=wa_solver.all_steps().argtypes
    return fn
raw=bound(wa_solver.raw,all_steps=kernel)
action=bound(wa_solver.action,raw=raw)
direct=bound(yh_policy.direct,action=action)
fields=bound(yl_policy.fields,direct=direct,action=action)
planning=bound(ym_runtime.planning,direct=direct,candidates_for=fields)
trial=bound(ym_runtime.trial,planning=planning)
identity=bound(mx_ymcheck.identity,trial=trial)
