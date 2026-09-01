# CIGMA

Official research code for **CIGMA: Causal Information-Gain Mechanistic Attribution of Attention Heads in Vision Transformers** (CVPR 2026).

CIGMA identifies attention heads that causally route background information and removes the top-ranked spurious heads. The code implements the four stages described in the paper: self-optimized foreground masks, FIG/BIG computation with Jensen-Shannon divergence, per-head causal scoring, and top-K head pruning.

## Models

| Paper model | Adapter | Default checkpoint |
|---|---|---|
| InternVL2-26B | `internvl2` | `OpenGVLab/InternVL2-26B` |
| LLaVA-1.6 / LLaVA-NeXT | `llava16` | `llava-hf/llava-v1.6-mistral-7b-hf` |
| LLaVA-1.5-13B | `llava15` | `llava-hf/llava-1.5-13b-hf` |
| ViT-B/16 | `vit` | `vit_base_patch16_224` + task checkpoint |

The LLaVA-NeXT adapter uses its any-resolution image-grid layout, and the InternVL2 adapter uses dynamic visual tiling with the optional thumbnail view. CIGMA scores dataset classes with class-name sequence likelihoods so that every model exposes a complete class distribution for JS, FIG, BIG, BIR, NLL, and ECE.

## Datasets

The repository includes loaders and experiment configurations for:

- CIFAR-10
- CIFAR-100
- Tiny-ImageNet
- Waterbirds
- CelebA (`BlondHair`)
- Brain MRI Images for Brain Tumor Detection

Tiny-ImageNet validation labels are read from `val_annotations.txt`. Waterbirds uses the standard `metadata.csv` split metadata. CelebA uses the torchvision attribute annotations. Brain MRI supports `ImageFolder` class directories, either directly under the dataset root or under train/test split directories.

## Installation

Python 3.10+ is supported.

```bash
python3 -m venv cigma_env
source cigma_env/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

Optional reduced-memory loading:

```bash
pip install bitsandbytes
```

Check the environment:

```bash
python scripts/check_environment.py
```

## Run CIGMA

Use the root `main.py` with a YAML configuration:

```bash
python main.py --config configs/table1/llava15_13b_cifar10.yaml
```

The default CIGMA settings in the experiment YAMLs are:

- mask resolution: `32 x 32`
- mask optimization: `250` Adam steps
- mask learning rate: `0.05`
- `lambda_JS = 1.0`
- `lambda_1 = 0.01`
- `lambda_TV = 0.1`
- foreground fraction `rho = 0.35`
- temperature `tau = 1.0`
- true-positive scoring fraction: `40%`
- top-K heads: `16`
- ECE bins: `15`

### Table 1 model/dataset matrix

All nine backbone/dataset combinations are under `configs/table1/`.

```bash
python main.py --config configs/table1/internvl2_26b_cifar10.yaml
python main.py --config configs/table1/llava16_cifar100.yaml
python main.py --config configs/table1/llava15_13b_tinyimagenet.yaml
```

Each run writes a JSON result containing Acc, NLL, ECE, BIR, the size of the CIGMA scoring set, and the selected attention heads with their CIGMA scores.

### Table 2 model/dataset matrix

The nine fine-tuned configurations are under `configs/table2/`. Fine-tuned checkpoints can be created with `scripts/finetune.py` or supplied through the YAML `model.checkpoint` field.

```bash
python scripts/finetune.py \
  --config configs/table2/llava15_13b_cifar10.yaml \
  --epochs 3 \
  --lr 2e-5 \
  --output checkpoints/llava15_13b_cifar10_ft
```

Then set the checkpoint path in the corresponding YAML and run:

```bash
python main.py --config configs/table2/llava15_13b_cifar10.yaml
```

### Additional evaluations

```bash
python main.py --config configs/extras/internvl2_waterbirds.yaml
python main.py --config configs/extras/internvl2_celeba.yaml
python main.py --config configs/extras/vitb16_brain_mri.yaml
```

## Baseline integrations

A baseline registry is included under `baselines/registry.yaml` for the open-source comparison methods used in the paper. Fetch registered implementations into `third_party/` with:

```bash
python scripts/setup_baselines.py
```

The external projects retain their own environments, commands, checkpoints, and licenses.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q
```

## Citation

```bibtex
@inproceedings{maliha2026cigma,
  title={CIGMA: Causal Information-Gain Mechanistic Attribution of Attention Heads in Vision Transformers},
  author={Maliha, Maisha and Hougen, Dean F.},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

## License

MIT License. See `LICENSE`.
