from vd_run import PRE,entry,tasks
def plan():return tasks("mx_vdmain.py",PRE)
if __name__=="__main__":entry(PRE)
