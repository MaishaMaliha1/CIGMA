import argparse, json
from .config import ExperimentConfig
from .pipeline import run_and_save

def main():
    p=argparse.ArgumentParser(description='Run CIGMA from a paper-aligned YAML config')
    p.add_argument('--config',required=True);p.add_argument('--seed',type=int)
    a=p.parse_args();cfg=ExperimentConfig.from_yaml(a.config)
    if a.seed is not None: cfg.run.seed=a.seed
    print(json.dumps(run_and_save(cfg),indent=2))
if __name__=='__main__':main()
