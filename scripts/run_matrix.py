#!/usr/bin/env python3
from pathlib import Path
import argparse, subprocess, sys
p=argparse.ArgumentParser();p.add_argument('--config-dir',default='configs/table1');p.add_argument('--seeds',nargs='*',type=int,default=[42,43,44]);a=p.parse_args()
for cfg in sorted(Path(a.config_dir).glob('*.yaml')):
    for seed in a.seeds:
        print(f'=== {cfg} seed={seed} ===',flush=True)
        subprocess.run([sys.executable,'-m','cigma.cli','--config',str(cfg),'--seed',str(seed)],check=True)
