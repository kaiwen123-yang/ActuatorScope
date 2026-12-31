"""Rebuild ALL plans with symmetric linear algebra in double precision. Keep the former threshold unchanged."""
from mx_yoplan import *
import mx_yoplan
from mx_yadirect import bound
def accurate(d,net):
    q=matrices(d,net)
    # Only the constant training mean was stored in float32. Lift it before eigendecomposition, not afterwards.
    return {k:z.astype(np.float64,copy=False)for k,z in q.items()}
solve_one=bound(mx_yoplan.single,matrices=accurate)
def entry(r,i):return DIR/"yofixed"/key0(POP.index((r,i))//BATCH*BATCH)
FF=F+("mx_yofixed.py","mx_yoplan.py","mx_yadirect.py")
def plan():
    q={key0(j):Task("mx_yofixed.py",(j,),files=FF+tuple(asset(r,i)for r,i in POP[j:j+BATCH]))for j in groups()}
    q["summary"]=Task("mx_yofixed.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:
        setup(67440);m=initialize();n=nets();j=int(sys.argv[1])
        for r,i in POP[j:j+BATCH]:
            z=solve_one(r,i,m,n)
            assert z["proof"][:,:,1].max()<1.e-7
            np.savez(out/(tag(r,i)+".npz"),**z)
        result(dict(j=j,n=BATCH))
