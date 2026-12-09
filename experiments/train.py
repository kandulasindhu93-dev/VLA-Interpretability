import argparse
from .config import load_config
from train import main
def run():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/synthetic.json"); args=p.parse_args(); c=load_config(args.config)
    if c.get("dataset",{}).get("name") != "synthetic": raise RuntimeError("Real-data training requires a prepared adapter and explicit action mapping; it is not run by this prototype.")
    main(**c.get("training",{}))
if __name__=="__main__": run()
