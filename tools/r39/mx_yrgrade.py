from yr_score import input_files,report,Task
KEYS=("held",)
def plan():return {"summary":Task("mx_yrgrade.py",files=input_files(KEYS))}
if __name__=="__main__":report(KEYS)
