"""Post-hoc decomposition of three R36 comparators. Equal is not an R37 trained model."""
import numpy as np
from scipy.stats import t
from table37 import D, P2, datasets, csvfile

def main():
    rows=[]
    for tag in P2:
        for field in ['q50','track_mrad','controller_regret']:
            a=datasets('equal',tag)[field]
            for method in ['joint','gru','cloud']:
                delta=datasets(method,tag)[field]-a
                d=delta.mean(0)
                gain=d.mean()
                crit=t.isf(.025/36,len(d)-1)
                rows.append(dict(tag=tag,metric=field,comparator=method,parents=len(d),
                                 gain_mrad=gain,lower_mrad=gain-crit*d.std(ddof=1)/np.sqrt(len(d)),
                                 improved=int((d>0).sum()),worse=int((d<0).sum()),
                                 tied=int((d==0).sum()),seed_means='|'.join(map(str,delta.mean(1)))))
    csvfile(D/'results'/'baseline_check.csv',rows)

if __name__=='__main__':
    main()
