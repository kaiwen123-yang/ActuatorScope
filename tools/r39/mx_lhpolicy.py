"""Policy-conditioned twin training. The data split and code are shared across all heads."""
from mx_lhfit import *
from lh_space import SPACE_FILES
PFILES=tuple(dict.fromkeys(FILES+SPACE_FILES+("mx_lhfit.py","mx_lhpool.py",DIR/"lhpool/summary/done.json")))
def plan():
    verify_graph("lhpool",True)
    return graph("mx_lhpolicy.py",PFILES)
if __name__=="__main__":
    if sys.argv[1]=="summary":close()
    else:fit(sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]),pool)
