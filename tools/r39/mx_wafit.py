from wa_train import cli,runplan,SEEDS
def plan():return runplan("mx_wafit.py",SEEDS,True)
if __name__=="__main__":cli(SEEDS)
