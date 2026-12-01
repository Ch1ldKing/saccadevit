"""M1 - coarse look (after Choi 2022): where to look, not what it is.

The 448^2 image is downsampled to 224^2 and passed through the *pretrained* patch-16
embedding and the first `depth` blocks: 196 tokens over a 4x field of view, no new weights
(DESIGN.md fix #3).
"""

import torch.nn as nn

from .backbone import VIT_RES, Backbone


class CoarseLook(nn.Module):
    def __init__(self, dim: int, depth: int, num_classes: int):
        super().__init__()
        self.depth = depth
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def features(self, preview, bb):
        return bb.encode(bb.patchify(preview) + bb.pos_patch, 0, self.depth)[:, 1:]

    def forward(self, img, bb: Backbone, tiles: int = 1):
        C = self.features(bb.preview(img), bb)

        g = self.norm(C.mean(1))
        if tiles > 1:
            # Each local tile shares the original embeddings and the same two blocks.
            B, ch = img.shape[:2]
            S, G = VIT_RES, bb.grid
            preview = bb.preview(img, tiles * S)
            views = preview.reshape(B, ch, tiles, S, tiles, S).permute(0, 2, 4, 1, 3, 5)
            local = self.features(views.reshape(-1, ch, S, S), bb)
            C = local.reshape(B, tiles, tiles, G, G, -1).permute(0, 1, 3, 2, 4, 5)
            C = C.reshape(B, (tiles * G) ** 2, bb.dim)
        return C, g, self.head(g)
