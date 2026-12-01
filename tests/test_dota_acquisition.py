import importlib.util
import subprocess
from pathlib import Path

from PIL import Image

script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_dota4k.py"
spec = importlib.util.spec_from_file_location("prepare_dota4k", script)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def test_expired_link_and_corrupt_image(tmp_path, monkeypatch):
    row = {"id": 5, "height": 8, "width": 32, "url": "https://example.test/old?Expires=1"}
    path = tmp_path / "5.jpg"
    path.write_bytes(b"broken")
    refreshed, fetched = [], []

    def refresh(split, i, count, refresh):
        refreshed.append((split, i, count, refresh))
        return [{"row": {"image": {"src": "https://example.test/new"}}}]

    def request(cmd, **kwargs):
        fetched.append(cmd[-3])
        Image.new("RGB", (32, 8)).save(cmd[-1], format="JPEG")
        return subprocess.CompletedProcess(cmd, 0, stderr=b"")

    monkeypatch.setattr(prepare, "get_rows", refresh)
    monkeypatch.setattr(prepare.subprocess, "run", request)
    prepare.fetch_rgb(row, tmp_path, "train")
    assert refreshed == [("train", 5, 1, True)]
    assert fetched == ["https://example.test/new"]
    prepare.fetch_rgb(row, tmp_path, "train")
    assert len(fetched) == 1
    assert prepare.valid_rgb(path, row)
