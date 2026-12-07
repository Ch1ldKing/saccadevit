"""CIFAR-100 test parquet -> uint8 array (10000, 32, 32, 3) + fine labels."""
import io, sys
import numpy as np, pyarrow.parquet as pq
from PIL import Image
t = pq.read_table(sys.argv[1]).to_pydict()
print({k: type(v[0]).__name__ for k, v in t.items()})
imgs = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t["img"]])
labels = np.array(t["fine_label"], dtype=np.int64)
print(imgs.shape, imgs.dtype, labels[:10])
np.savez_compressed(sys.argv[2], images=imgs, labels=labels)
