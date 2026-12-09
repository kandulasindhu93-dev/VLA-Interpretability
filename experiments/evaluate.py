import argparse, torch
from .config import load_config
from model import InterpretableVLA
from evaluation.faithfulness import evaluate_faithfulness
def run():
    p=argparse.ArgumentParser();p.add_argument("--config",default="configs/synthetic.json");a=p.parse_args();c=load_config(a.config);m=InterpretableVLA();m.load_state_dict(torch.load(c.get("checkpoint","checkpoints/ilrm_vla.pt"),map_location="cpu"));m.eval();print(evaluate_faithfulness(m,**c.get("faithfulness",{})))
if __name__=="__main__":run()
