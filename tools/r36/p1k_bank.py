"""Fixed-fit controls and calibration for learning. No labels read by physics."""
import fcntl,sys
import p1o_physics as ph
from p1m import D,co
def main(kind):
    co.verify()
    with (D/'state'/('trainphysics_'+kind+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ph.init(kind)
        tags=[f't{i:02}'for i in range(64)]
        for tag in tags:ph.fit(kind,tag)
        co.write(D/'state'/('trainphysics_'+kind+'.json'),dict(sig=ph.signature(kind),files=[co.sha(ph.file(kind,a))for a in tags]))
if __name__=='__main__':main(sys.argv[1])
