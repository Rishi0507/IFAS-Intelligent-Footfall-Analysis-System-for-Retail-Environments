"""Tests for the RQ2 runner (src/research/rq2.py) without downloading a ViT."""
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
from PIL import Image  # noqa: E402

from src.research.rq2 import (  # noqa: E402
    LabelledImages, aggregate, cell_name, cells, degraded_diff_ci, predict, run_name, score,
)


def to_tensor(img):
    return torch.tensor(np.asarray(img.resize((8, 16)), dtype=np.float32) / 255).permute(2, 0, 1)


class Brightness(torch.nn.Module):
    """Stand-in classifier: 'male' when the image is bright."""
    def forward(self, x):
        m = x.mean(dim=(1, 2, 3))
        return torch.stack([0.5 - m, m - 0.5], dim=1) * 20


@pytest.fixture
def images(tmp_path):
    items = []
    for i in range(12):
        level = 200 if i % 2 else 40
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.full((64, 32, 3), level, np.uint8)).save(p)
        items.append((str(p), i % 2))
    return items


def test_cells_start_clean_and_cover_the_suite():
    cs = cells()
    assert cs[0] == ("clean", None) and len(cs) == 1 + 17
    assert cell_name("gaussian", 2.0) == "gaussian:2.0" and cell_name("clean", None) == "clean"


def test_degraded_items_are_reproducible(images):
    ds = LabelledImages(images, to_tensor, degrade=("occlusion", 0.5))
    a, la = ds[3]
    b, lb = ds[3]
    assert torch.equal(a, b) and la == lb == 1


def test_predict_and_score_with_a_stand_in_model(images):
    p = predict(Brightness(), LabelledImages(images, to_tensor), "cpu", batch_size=5, num_workers=0)
    assert p.shape == (12,)
    s = score([lab for _, lab in images], p)
    assert s == {"accuracy": 1.0, "balanced_accuracy": 1.0, "n": 12}


def _fake_run(d, cond, seed, clean_correct):
    labels = [0, 1] * 10
    p = [float(l) if i < clean_correct else 1.0 - l for i, l in enumerate(labels)]
    bal = score(labels, p)
    (d / f"{run_name(cond, seed)}.json").write_text(json.dumps({
        "condition": cond, "seed": seed, "test": {"clean": bal, "gaussian:2.0": bal},
        "packs": {}}), encoding="utf-8")
    with gzip.open(d / f"{run_name(cond, seed)}.preds.gz", "wt", encoding="utf-8") as f:
        json.dump({"test_images": [f"img{i}.bmp" for i in range(len(labels))], "test_labels": labels,
                   "test": {"clean": p, "gaussian:2.0": p}}, f)


def test_aggregate_means_over_seeds_and_pairs_with_baseline(tmp_path):
    _fake_run(tmp_path, "baseline", 0, 14)
    _fake_run(tmp_path, "baseline", 1, 16)
    _fake_run(tmp_path, "fda+degrade", 0, 18)
    _fake_run(tmp_path, "fda+degrade", 1, 20)
    out = aggregate(tmp_path)
    rows = {r["condition"]: r for r in out["rows"]}
    assert out["meta"]["runs"] == 4
    assert rows["baseline"]["test"]["clean"]["balanced_accuracy_mean"] == pytest.approx(0.75)
    assert rows["fda+degrade"]["test"]["clean"]["balanced_accuracy_mean"] == pytest.approx(0.95)
    vs = rows["fda+degrade"]["vs_baseline"]
    assert [v["seed"] for v in vs] == [0, 1]
    assert vs[0]["clean_diff"] == pytest.approx(0.2) and vs[0]["mcnemar"]["c"] == 0
    assert vs[0]["degraded_diff"]["value"] == pytest.approx(0.2)
    assert vs[0]["degraded_diff"]["resampled"] == "images"
    assert "vs_baseline" not in rows["baseline"]


def test_degraded_bootstrap_brackets_the_difference_and_resamples_people():
    labels = [0, 1] * 50
    good = [float(l) for l in labels]                                 # always right
    bad = [float(l) if i % 5 else 1.0 - l for i, l in enumerate(labels)]   # wrong on every fifth
    run = lambda p: {"test_images": [f"i{i}" for i in range(100)], "test_labels": labels,
                     "test": {"blur": p, "jpeg": p}}
    d, lo, hi = degraded_diff_ci(run(good), run(bad), ["blur", "jpeg"], n_boot=500)
    assert d == pytest.approx(0.2) and 0 < lo <= d <= hi
    d0, lo0, hi0 = degraded_diff_ci(run(bad), run(bad), ["blur", "jpeg"], n_boot=200)
    assert d0 == lo0 == hi0 == 0
    # Two images per person: fewer independent units, so a wider interval.
    _, plo, phi = degraded_diff_ci(run(good), run(bad), ["blur", "jpeg"],
                                   groups=[i // 2 for i in range(100)], n_boot=500)
    assert phi - plo >= (hi - lo) * 0.9
    with pytest.raises(ValueError):
        other = run(bad)
        other["test_images"] = other["test_images"][::-1]
        degraded_diff_ci(run(good), other, ["blur"])


# ------------------------------------------------- scoring a kept checkpoint
def _subset_csv(tmp_path, images):
    """A CSV in make_peta_split's columns: the first eight images are CUHK."""
    import csv
    path = tmp_path / "all.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "gender", "age", "subset", "pid", "split"])
        for i, (p, lab) in enumerate(images):
            w.writerow([Path(p).name, "male" if lab else "female", "", "CUHK" if i < 8 else "VIPeR", i, "test"])
    return path


def test_evaluate_scores_one_subset_in_every_cell_and_aggregates(tmp_path, images):
    from src.research.rq2 import evaluate_run
    csv_path, out = _subset_csv(tmp_path, images), tmp_path / "cuhk"
    kw = dict(model=Brightness(), transform=to_tensor, device="cpu", num_workers=0)
    for cond in ("baseline", "released"):
        s = evaluate_run("unused", cond, 0, csv_path, tmp_path, out, **kw)
    assert s["subsets"] == ["CUHK"] and s["test"]["clean"]["n"] == 8
    assert list(s["test"]) == [cell_name(k, lvl) for k, lvl in cells()]
    assert s["test"]["clean"]["balanced_accuracy"] == 1.0
    with gzip.open(out / "released_seed0.preds.gz", "rt", encoding="utf-8") as f:
        preds = json.load(f)
    assert preds["test_images"] == [f"{i}.png" for i in range(8)]
    agg = aggregate(out)
    rows = {r["condition"]: r for r in agg["rows"]}
    assert set(rows) == {"baseline", "released"}
    assert rows["released"]["vs_baseline"][0]["clean_diff"] == 0
    assert agg["meta"]["metric"] == "balanced accuracy on whole PETA subsets CUHK"
    # a finished run is read back, not scored again
    assert evaluate_run("unused", "released", 0, csv_path, tmp_path, out, model=None) == s


def test_evaluate_can_score_a_split_s_test_images_in_train_run_order(tmp_path, images):
    from src.research.rq2 import evaluate_run, peta_items
    csv_path = _subset_csv(tmp_path, images)
    s = evaluate_run("unused", "fda+degrade", 1, csv_path, tmp_path, tmp_path / "o", test_split="split",
                     model=Brightness(), transform=to_tensor, device="cpu", num_workers=0)
    assert s["subsets"] == ["split test"] and s["test"]["clean"]["n"] == 12
    with gzip.open(tmp_path / "o" / "fda_degrade_seed1.preds.gz", "rt", encoding="utf-8") as f:
        preds = json.load(f)
    assert preds["test_images"] == peta_items(csv_path, tmp_path, "test", "split")[1]


def test_evaluate_refuses_a_subset_the_csv_does_not_list(tmp_path, images):
    from src.research.rq2 import evaluate_run
    with pytest.raises(ValueError, match="no labelled images"):
        evaluate_run("unused", "baseline", 0, _subset_csv(tmp_path, images), tmp_path, tmp_path / "o",
                     subsets=("MIT",), model=Brightness(), transform=to_tensor, device="cpu", num_workers=0)


def test_train_run_skips_a_finished_run(tmp_path):
    pytest.importorskip("transformers")
    from src.research.rq2 import train_run
    (tmp_path / "degrade_seed3.json").write_text('{"condition": "degrade", "seed": 3}', encoding="utf-8")
    assert train_run("degrade", 3, "unused.csv", "unused", tmp_path) == {"condition": "degrade", "seed": 3}


# ------------------------------------------------- gradient accumulation
class Tiny(torch.nn.Module):
    """Stand-in for GenderClassifier with the methods train_phase calls."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.backbone = torch.nn.Linear(6, 6)
        self.head = torch.nn.Linear(6, 2)

    def forward(self, x):
        return self.head(torch.relu(self.backbone(x)))

    def freeze_backbone(self):
        self.backbone.requires_grad_(False)

    def unfreeze_backbone(self):
        self.backbone.requires_grad_(True)

    def param_groups(self, head_lr, backbone_lr):
        return [{"params": self.head.parameters(), "lr": head_lr},
                {"params": self.backbone.parameters(), "lr": backbone_lr}]

    def save(self, path):
        pass


def trained(n, batch, accum, tmp_path):
    from torch.utils.data import DataLoader, TensorDataset
    from src.training.trainer import train_phase
    g = torch.Generator().manual_seed(1)
    x, y = torch.randn(36, 6, generator=g), torch.randint(0, 2, (36,), generator=g)
    loader = DataLoader(TensorDataset(x[:n], y[:n]), batch_size=batch, shuffle=False)
    model = Tiny()
    train_phase(model, loader, loader, "cpu", "t", 2, 1e-2, 1e-2, freeze=False, fp16=False,
                warmup_ratio=0.25, output_dir=str(tmp_path), log_every=10**6, grad_accum=accum)
    return model.state_dict()


def test_accumulating_small_batches_trains_like_one_big_batch(tmp_path):
    big = trained(32, 8, 1, tmp_path)
    small = trained(32, 4, 2, tmp_path)
    assert all(torch.allclose(big[k], small[k], atol=1e-6) for k in big)
    # A partial group at the end of an epoch takes no step: 36 images in
    # batches of 4 with 2 per step train like the first 32.
    tail = trained(36, 4, 2, tmp_path)
    assert all(torch.allclose(big[k], tail[k], atol=1e-6) for k in big)


def test_train_run_needs_a_batch_that_splits_evenly(tmp_path):
    pytest.importorskip("transformers")
    from src.research.rq2 import train_run
    with pytest.raises(ValueError, match="multiple of grad_accum"):
        train_run("baseline", 0, "unused.csv", "unused", tmp_path, batch_size=64, grad_accum=3)


def test_the_paper_reads_what_aggregate_writes(tmp_path):
    """make_figures.py must draw and quote the rows aggregate() really writes;
    a format drift would otherwise leave the figure empty and the text at ??."""
    pytest.importorskip("matplotlib")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_figures", Path(__file__).resolve().parents[1] / "paper" / "figures" / "make_figures.py")
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    runs = tmp_path / "runs"
    runs.mkdir()
    for cond, correct in (("baseline", (14, 16)), ("fda", (18, 20))):
        for seed, c in enumerate(correct):
            _fake_run(runs, cond, seed, c)
    (tmp_path / "rq2_adaptation.json").write_text(json.dumps(aggregate(runs)), encoding="utf-8")
    out = tmp_path / "figs"
    out.mkdir()
    assert mf.rq2(tmp_path, out) == 4                      # 2 conditions x (clean, degraded)
    mf.rq2_numbers(tmp_path, out)
    tex = (out / "rq2_numbers.tex").read_text(encoding="utf-8")
    assert r"\csname rq2/baseline/clean-value\endcsname{0.750}" in tex
    assert r"\csname rq2/fda/degraded-value\endcsname{0.950}" in tex
    assert r"\csname rq2/fda/diff\endcsname{$+0.200$}" in tex
    assert r"\csname rq2/fda/sig\endcsname{" in tex
