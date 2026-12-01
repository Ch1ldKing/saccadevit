import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from saccadevit.engine.fixations import average_precision, collect, coverage, summarize
from saccadevit.models import build_model


def test_coverage_and_tied_binary_scores():
    crop = torch.tensor([[0, 0, 0.5, 0.5]])
    targets = torch.tensor([[[0, 0, 1, 1], [0, 0, 0, 0], [0.4, 0.4, 0.5, 0.5]]])
    assert torch.allclose(coverage(crop, targets), torch.tensor([[0.25, 0, 1]]))
    assert average_precision(np.array([1, 0, 1]), np.array([1., 1., 0.])) == pytest.approx((0.5 + 2/3) / 2)


def test_oracle_and_ordinary_predictor_populations(cfg):
    cfg = cfg("b5_ours", "model.num_classes=2")
    model = build_model(cfg.model).eval()
    image = torch.zeros(3, 96, 160, dtype=torch.uint8)
    items = [{"image": image, "label": label, "parts": torch.zeros(1, 3), "box": box}
             for label, box in [(1, torch.tensor([.1, .2, .2, .3])), (0, torch.zeros(4))]]
    rows = collect(model, DataLoader(items, batch_size=2), cfg, torch.device("cpu"), 0, 0.15)
    result = summarize(rows)
    assert result["learned"]["n"] == result["grid_center"]["n"] == 2
    assert result["gt"]["n"] == result["gt_exact"]["n"] == 1
    assert "ap" not in result["gt_exact"]
    assert result["learned"]["ap"] in (0.5, 1.)
    assert result["gt_exact"]["hit"] == 1.


def test_dota_letterbox_keeps_target_geometry(tmp_path):
    import json

    from PIL import Image
    from saccadevit.data.dota import DOTA

    images = tmp_path / "images" / "val"
    images.mkdir(parents=True)
    Image.new("RGB", (80, 80), (255, 255, 255)).save(images / "3.jpg")
    rows = [{"id": 3, "width": 80, "height": 80, "boxes": [[0, 0, 40, 80]]}]
    (tmp_path / "val.json").write_text(json.dumps(rows))
    row = DOTA(tmp_path, "val", 40, None, None, image_width=100)[0]
    assert row["image"].shape == (3, 40, 100)
    assert row["label"] == 1
    assert torch.allclose(row["box"], torch.tensor([.3, 0., .5, 1.]))
