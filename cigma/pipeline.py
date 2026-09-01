from __future__ import annotations
from pathlib import Path
import json, random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from .data import build_dataset
from .adapters import build_model
from .masking import optimize_mask, fig_big
from .metrics import classification_metrics,bir_from_fig_big

def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def evaluate(model, ds):
    logits=[]; ys=[]
    for i in tqdm(range(len(ds)),desc='evaluate'):
        x,y,_=ds[i]; logits.append(model(x.unsqueeze(0)).detach().cpu()); ys.append(y)
    return classification_metrics(torch.cat(logits),torch.tensor(ys)),torch.cat(logits)

def collect_D(model, ds, fraction, seed):
    correct=[]
    for i in tqdm(range(len(ds)),desc='true positives'):
        x,y,idx=ds[i]
        with torch.no_grad(): pred=int(model(x.unsqueeze(0)).argmax(-1).item())
        if pred==y: correct.append(idx)
    rng=np.random.default_rng(seed); n=max(1,int(len(correct)*fraction))
    chosen=rng.choice(correct,size=n,replace=False).tolist() if n<len(correct) else correct
    return chosen

def run_once(cfg):
    set_seed(cfg.run.seed)
    # D is constructed from training examples per supplementary setup.
    train=build_dataset(cfg.dataset.name,cfg.dataset.root,'train',cfg.dataset.metadata)
    test=build_dataset(cfg.dataset.name,cfg.dataset.root,cfg.dataset.split,cfg.dataset.metadata)
    classes=test.class_names if hasattr(test,'class_names') else test.classes
    model=build_model(cfg.model,classes); model.eval()
    before,_=evaluate(model,test)
    D_idx=collect_D(model,train,cfg.dataset.tp_fraction,cfg.run.seed)
    if cfg.cigma.max_scoring_images is not None and len(D_idx)>cfg.cigma.max_scoring_images:
        rng=np.random.default_rng(cfg.run.seed);D_idx=rng.choice(D_idx,cfg.cigma.max_scoring_images,replace=False).tolist()
    images=[];masks=[];figs=[];bigs=[]
    for idx in tqdm(D_idx,desc='masks/FIG/BIG'):
        x,_,_=train[idx]; m=optimize_mask(model,x,cfg.mask); f,b=fig_big(model,x,m,cfg.mask.temperature)
        images.append(x);masks.append(m);figs.append(f);bigs.append(b)
    bir_before=bir_from_fig_big(figs,bigs)
    baseline=np.asarray(bigs)
    scores={}
    for h in tqdm(model.heads(),desc='CIGMA head scan'):
        vals=[]
        model.set_disabled_heads([h])
        for x,m in zip(images,masks): vals.append(fig_big(model,x,m,cfg.mask.temperature)[1])
        model.set_disabled_heads([])
        scores[h]=float((baseline-np.asarray(vals)).mean())
    ranked=sorted(scores.items(),key=lambda kv:kv[1],reverse=True); selected=[h for h,_ in ranked[:cfg.cigma.top_k]]
    model.set_disabled_heads(selected)
    after,_=evaluate(model,test)
    # Evaluate post-pruning BIR. When requested, rediscover the model-defined
    # foreground under the edited model before FIG/BIG evaluation.
    figs2=[];bigs2=[]
    post_masks=[]
    for x,m in tqdm(zip(images,masks),total=len(images),desc='post-prune FIG/BIG'):
        m2 = optimize_mask(model,x,cfg.mask) if cfg.run.recompute_masks_after_pruning else m
        f,b=fig_big(model,x,m2,cfg.mask.temperature);post_masks.append(m2);figs2.append(f);bigs2.append(b)
    bir_after=bir_from_fig_big(figs2,bigs2)
    return {"seed":cfg.run.seed,"dataset":cfg.dataset.name,"model":cfg.model.model_id,"before":before,"after":after,
            "BIR_before":bir_before,"BIR_after":bir_after,"D_size":len(D_idx),
            "selected_heads":[{"layer":l,"head":h,"score":scores[(l,h)]} for l,h in selected]}

def run_and_save(cfg):
    out=Path(cfg.run.output_dir);out.mkdir(parents=True,exist_ok=True)
    result=run_once(cfg)
    stem=f"{cfg.dataset.name}_{cfg.model.family}_seed{cfg.run.seed}"
    (out/f"{stem}.json").write_text(json.dumps(result,indent=2))
    return result
