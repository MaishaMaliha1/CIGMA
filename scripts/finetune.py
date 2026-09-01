#!/usr/bin/env python3
"""Supervised fine-tuning entry point for the VLM backbones evaluated in CIGMA.

The selected model is fine-tuned for dataset classification using the same
class-name interface consumed by the CIGMA evaluation pipeline.
"""
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from cigma.config import ExperimentConfig
from cigma.data import build_dataset
from cigma.adapters import build_model
from cigma.pipeline import set_seed

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--epochs',type=int,default=1)
    ap.add_argument('--lr',type=float,default=2e-5);ap.add_argument('--weight-decay',type=float,default=0.0)
    ap.add_argument('--grad-accum',type=int,default=1);ap.add_argument('--output',required=True);a=ap.parse_args()
    cfg=ExperimentConfig.from_yaml(a.config);set_seed(cfg.run.seed)
    ds=build_dataset(cfg.dataset.name,cfg.dataset.root,'train',cfg.dataset.metadata)
    classes=ds.class_names if hasattr(ds,'class_names') else ds.classes
    model=build_model(cfg.model,classes);model.train()
    # Full-parameter fine-tuning by default.
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=a.weight_decay)
    loader=DataLoader(ds,batch_size=1,shuffle=True,num_workers=cfg.dataset.num_workers)
    step=0;opt.zero_grad(set_to_none=True)
    for epoch in range(a.epochs):
        for x,y,_ in loader:
            loss=model.target_loss(x,y)/a.grad_accum;loss.backward();step+=1
            if step%a.grad_accum==0: opt.step();opt.zero_grad(set_to_none=True)
            if step%10==0: print(json.dumps({'epoch':epoch,'step':step,'loss':float(loss.item()*a.grad_accum)}),flush=True)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    # Save through HF when possible, otherwise regular state_dict.
    raw=getattr(model,'model',None)
    if hasattr(raw,'save_pretrained'):
        raw.save_pretrained(out,safe_serialization=True)
        proc=getattr(model,'processor',None)
        if proc is not None and hasattr(proc,'save_pretrained'): proc.save_pretrained(out)
        tok=getattr(model,'tokenizer',None)
        if tok is not None and hasattr(tok,'save_pretrained'): tok.save_pretrained(out)
    else: torch.save(model.state_dict(),out/'model.pt')
if __name__=='__main__':main()
