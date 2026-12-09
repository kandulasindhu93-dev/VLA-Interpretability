import argparse, torch
from .config import load_config
from model import InterpretableVLA
from synthetic_data import SyntheticDrivingDataset
from evaluation.control_performance import evaluate_control_performance
from evaluation.faithfulness import evaluate_faithfulness
def run():
 p=argparse.ArgumentParser();p.add_argument("--config",default="configs/synthetic.json");a=p.parse_args();c=load_config(a.config)
 if c["dataset"]["name"]!="synthetic": print("Not evaluated: dataset unavailable or action mapping not configured.");return
 m=InterpretableVLA();m.load_state_dict(torch.load(c.get("checkpoint","checkpoints/ilrm_vla.pt"),map_location="cpu"));m.eval();d=SyntheticDrivingDataset(c.get("benchmark_examples",200),1); control=evaluate_control_performance(m,torch.utils.data.DataLoader(d,batch_size=32)); faith=evaluate_faithfulness(m,n_examples=c.get("benchmark_examples",200));print({"control":control,"faithfulness":faith["actions"]})
if __name__=="__main__":run()
