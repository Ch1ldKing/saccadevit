import json

import pytest
import torch
from PIL import Image

from saccadevit.data.seadronessee import SeaDronesSee


def test_seadronessee_native_image_and_teacher(tmp_path):
    ann = tmp_path / "annotations"
    ann.mkdir()
    images = tmp_path / "images" / "val"
    images.mkdir(parents=True)
    rows = []
    for i, size in enumerate([(120, 80), (120, 80), (60, 40)]):
        fname = f"{i}.jpg"
        Image.new("RGB", size).save(images / fname)
        rows.append({"id": i, "file_name": fname, "width": size[0], "height": size[1]})
    a = [{"image_id": 0, "category_id": 9, "bbox": [0, 0, 12, 8]},
         {"image_id": 0, "category_id": 9, "bbox": [30, 20, 60, 40]},
         {"image_id": 1, "category_id": 3, "bbox": [10, 20, 30, 40]}]
    data = {"categories": [{"id": 9, "name": "swimmer"}, {"id": 3, "name": "boat"}], "images": rows,
            "annotations": a}
    (ann / "instances_val.json").write_text(json.dumps(data))
    ds = SeaDronesSee(tmp_path, "val", 80, None, None, image_width=120)
    assert len(ds) == 2
    pos, neg = ds[0], ds[1]
    assert pos["image"].shape == (3, 80, 120) and pos["image"].dtype == torch.uint8
    assert pos["label"] == 1 and pos["all_boxes"].shape == (2, 4)
    torch.testing.assert_close(pos["box"], torch.tensor([0.25, 0.25, 0.75, 0.75]))
    assert neg["label"] == 0 and not neg["all_boxes"].any()
    with pytest.raises(ValueError, match="labels for train and val only"):
        SeaDronesSee(tmp_path, "test", 80, None, None)
