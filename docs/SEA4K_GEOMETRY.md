# Native UHD first-look geometry on SeaDronesSee

On the public OD-v2 validation split, a 128 px square centred on the largest annotated swimmer covers at least half its area in **809 of 893 positive UHD frames (90.6%)**. Snapping the same centre to the standard 14×14 policy grid reduces that count to **267 (29.9%)**. A 28×28 grid recovers **757 (84.8%)**. These paired measurements use the published coordinates and require no trained weights. They isolate the geometric effect of choosing the correct cell at each resolution.

| Crop side (px) | Exact centre | 14×14 grid | 28×28 grid |
|---:|---:|---:|---:|
| 64 | 668 (74.8%) | 35 (3.9%) | 184 (20.6%) |
| 128 | 809 (90.6%) | 267 (29.9%) | 757 (84.8%) |
| 256 | 848 (95.0%) | 795 (89.0%) | 847 (94.8%) |
| 512 | 888 (99.4%) | 888 (99.4%) | 888 (99.4%) |

The training split contains 5,800 native UHD frames with 4,686 positives and 1,114 negatives. In the validation split, the exact 3840×2160 filter retains 1,030 frames with 893 swimmer positives and 137 negatives. By the source video field, the 30 videos comprise 24 entirely positive clips, four entirely negative clips and two mixed clips in this subset. The values above are frame-weighted. The positive prevalence is 86.7%, which also gives the accuracy and average precision of a constant positive predictor. Adjacent frames share scene content.

In each positive frame the designated swimmer has the largest visible bounding-box area. Its median longest side is 70 px. The median displacement to the corresponding 14×14 cell centre is 82.9 px. The computation keeps the entire crop within the image, measures intersection as a fraction of the designated target area and includes equality at 50%. Larger crops improve coverage but also spread a fixed local token budget over more background. Classifier performance and runtime require image-based experiments.

The model evaluation computes coverage from saved float32 normalized crop coordinates. Three oracle crops at the 128 px setting cover exactly half the target in native pixel geometry. In the 14×14 grid, frames 8653 and 9812 yield float32 coverages of 0.49999622 and 0.49999570. In the 28×28 grid, frame 12011 yields 0.49999693. These values correspond to ROI edge shifts under 0.00030 px. The recorded model results therefore count 265/893 (29.68%) and 756/893 (84.66%); both use the same inclusive 0.5 threshold as the census. Frame 6045 has two equally large swimmers (29×46 px); pixel-area and normalized-area sorting choose different swimmers there but give the same hit outcomes in the 128 px oracle comparisons. The image predictions and learned-policy hit contrast are unaffected by the three threshold cases.

Run from the repository root after placing the pinned public annotation at the path below. The check needs only the JSON file and NumPy.

```sh
uv run python scripts/sea4k_geometry.py input/datasets/seadronessee/annotations/instances_val.json
```

The source is the [authors’ validation COCO JSON](https://github.com/Ben93kie/SeaDronesSee/blob/8062b5df484bfeab7ebb8c039ca535dee05b6d8e/OD/evaluation%20of%20OD%20V2/required%20files/instances_val.json). Its SHA-256 is `9e965c832263e6b9b9dd299637833e5b93924ecf9a1780b16fbd7c53e4a63f5e`.
