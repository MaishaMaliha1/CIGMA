from pathlib import Path
import yaml


def _pairs(directory):
    pairs = set()
    for path in Path(directory).glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text())
        pairs.add((cfg["model"]["family"], cfg["dataset"]["name"]))
    return pairs


def test_table1_contains_all_paper_backbone_dataset_pairs():
    expected = {
        (family, dataset)
        for family in ("internvl2", "llava16", "llava15")
        for dataset in ("cifar10", "cifar100", "tinyimagenet")
    }
    assert _pairs("configs/table1") == expected


def test_table2_contains_all_paper_backbone_dataset_pairs():
    expected = {
        (family, dataset)
        for family in ("internvl2", "llava16", "llava15")
        for dataset in ("cifar10", "cifar100", "tinyimagenet")
    }
    assert _pairs("configs/table2") == expected


def test_supplementary_and_case_study_configs_present():
    names = {
        yaml.safe_load(path.read_text())["dataset"]["name"]
        for path in Path("configs/extras").glob("*.yaml")
    }
    assert {"waterbirds", "celeba_blondhair", "brain_mri"}.issubset(names)
