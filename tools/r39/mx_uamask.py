"""Use the same boundary test as the signed 442/444 pilots, with independent parent keys."""
from mx_uaprep import *
from mx_yimask import MF,admissible,setup,export
FROM=tuple(dict.fromkeys(MF+S+("mx_yimask.py","mx_uamask.py",DIR/"uaprep/summary/done.json")))
def run(r,j,out):
    setup(67300);count=0;g=[];old=0;new=0;choice=0
    for h in range(j,j+4*STEP,STEP):
        m,v,c,e,p=admissible(source(r,j,h))
        np.savez(out/(which(r,h)+".npz"),mask=m)
        count+=c;g.append(e);old+=int(p.sum());new+=int(m.sum());choice+=int((m.sum((1,2))>p).sum())
    result(dict(root=r,j=j,n=4*STEP,calls=count,gap=max(g),old=old,new=new,choice=choice))
def plan():
    q={which(r,j):Task("mx_uamask.py",(r,j),files=FROM+(DIR/"uaprep"/which(r,j)/"done.json",),gpu=7400)for r,j in pieces()}
    q["summary"]=Task("mx_uamask.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(which(r,j))/"result.json").read_text())for r,j in pieces()]
        export(out/"bounds.csv",a)
        result(dict(gap=max(v["gap"]for v in a),**{k:sum(v[k]for v in a)for k in ("n","calls","old","new","choice")}))
    else:run(int(sys.argv[1]),int(sys.argv[2]),out)
