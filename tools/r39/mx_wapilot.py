from wa_train import cli,runplan
PILOT=(62600,)
def plan():return runplan("mx_wapilot.py",PILOT,False)
if __name__=="__main__":cli(PILOT,False)
