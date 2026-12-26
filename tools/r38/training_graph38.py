"""Predeclare model and pilot dependencies, one owner per artifact."""
from core38 import DOC, SEEDS, write
from queue38 import add, test
from model38 import METHODS


def graph():
    g = {}
    shared = ("model38.py","train38.py")
    add(g,"verify_revision",["check38.py"],["results/structural.json"],["separation"],
        gpu=3800,ram=3300,sources=shared)
    for method in METHODS:
        add(g,f"pilot_{method}",["train38.py","pilot",method],[f"results/pilot_{method}.json"],
            ["verify_revision"],gpu=9500,ram=4800,sources=shared)
    for seed in SEEDS:
        for i,method in enumerate(METHODS):
            token = f"{method}_{seed}"
            add(g,f"train_{seed}_{i}_{method}",["train38.py",method,str(seed)],
                ["models/"+token+ext for ext in (".pt",".resume",".json")],
                [f"pilot_{method}"],gpu=11200,ram=9600,disk=135,sources=shared)
    return g


if __name__=="__main__":
    g = graph()
    print("training",len(g),test(g))
    write(DOC/"training.json",g)
