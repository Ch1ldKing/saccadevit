"""Rectangular image and source-coordinate regressions, using a small frame for speed."""
import pytest
import torch
from torchvision.ops import roi_align

from saccadevit.models import build_model
from saccadevit.models.glimpse import compact_roi_align
from saccadevit.models.policy import Action


def test_compact_roi_sampling_matches_roi_align_at_edges():
    image = torch.randint(256, (2, 3, 67, 113), dtype=torch.uint8)
    boxes = torch.tensor([[0., 0., .25, .2], [.71, .49, 1., 1.], [0., 0., 1., 1.]])
    ids = torch.tensor([0, 1, 0])
    rois = torch.cat([ids[:, None], boxes * torch.tensor([113, 67, 113, 67])], 1)
    ref = roi_align(image.float(), rois, 16, aligned=True, sampling_ratio=2)
    torch.testing.assert_close(compact_roi_align(image, boxes, ids, 16), ref, atol=0.002, rtol=0)


def test_pixel_scales_and_boundary_clamp(cfg):
    model = build_model(cfg("b5_ours", "model.scales=[128]").model)
    action = Action(torch.tensor([0, 195, 0]), torch.tensor([0, 0, 1]))
    dims = torch.tensor([3840, 2160, 3840, 2160])
    boxes = model.aim_box(action, (2160, 3840)) * dims
    torch.testing.assert_close(boxes[0], torch.tensor([73.14286, 13.14286, 201.14286, 141.14286]))
    torch.testing.assert_close(boxes[1, 2:] - boxes[1, :2], torch.tensor([128., 128.]), atol=0.001, rtol=0)
    torch.testing.assert_close(boxes[2], torch.tensor([0., 0., 3840., 2160.]))


@pytest.mark.parametrize("parallel", [False, True])
@torch.no_grad()
def test_fixed_budget_fixations_in_source_coordinates(cfg, parallel):
    model = build_model(cfg("b5_ours", "model.scales=[16,32]", f"model.parallel={parallel}").model).eval()
    frame = torch.randn(1, 3, 128, 224)
    box = torch.tensor([[.205, .430, .255, .480]])
    scale = torch.tensor([224., 128.])
    centers = {}
    for policy in ("gt_exact", "gt", "learned", "grid_center"):
        result = model(frame, k=1, scale_index=0, return_boxes=True, policy=policy,
                       box=box if policy.startswith("gt") else None)
        assert result.boxes.shape == (1, 1, 4)
        lo, hi = result.boxes[0, 0].chunk(2)
        torch.testing.assert_close((hi - lo) * scale, torch.full((2,), 16.))
        centers[policy] = (lo + hi) / 2
    target = (box[0, :2] + box[0, 2:]) / 2
    torch.testing.assert_close(centers["gt_exact"], target)
    torch.testing.assert_close(centers["gt"], ((target * 14).floor() + .5) / 14)
    torch.testing.assert_close(centers["grid_center"], torch.full((2,), 7.5/14))


@torch.no_grad()
def test_compact_tiled_forward_and_global_logits(cfg):
    model = build_model(cfg("b5_ours", "model.compact_input=true", "model.coarse_tiles=2").model).eval()
    image = torch.randint(256, (2, 3, 258, 448), dtype=torch.uint8)
    ref_input = model.backbone.prep(image)
    compact = model.begin(image)
    assert compact.C.shape[1] == 28 ** 2 and model.grid == 28
    full = model.coarse(ref_input, model.backbone, 1)
    torch.testing.assert_close(compact.p0, full[2], rtol=1e-4, atol=2e-5)
    assert torch.equal(model.act(compact, 0, "learned", True, image).cell,
                       model.act(model.begin(ref_input), 0, "learned", True, ref_input).cell)
    ref = model(ref_input, k=1, policy="grid_center", scale_index=1).logits
    actual = model(image, k=1, policy="grid_center", scale_index=1).logits
    torch.testing.assert_close(actual, ref, rtol=1e-4, atol=3e-5)


def test_missing_box_uses_full_view_with_gt_only_teacher(cfg):
    model = build_model(cfg("stage_a", "model.mix_probs=[1,0,0]").model)
    img = torch.randn(2, 3, 128, 224)
    box = torch.tensor([[.3, .4, .4, .5], [0., 0., 0., 0.]])
    st = model.begin(img)
    action = model.act(st, 0, "mix", True, img, box)
    assert action.scale[0] != model.num_scales and action.scale[1] == model.num_scales


def test_position_conditioned_scale_starts_at_baseline_and_trains():
    from saccadevit.models.policy import LearnedPolicy

    base = LearnedPolicy(2, 2)
    local = LearnedPolicy(2, 2, position_scale=True)
    missing, unexpected = local.load_state_dict(base.state_dict(), strict=False)
    assert missing == ["local_scale"] and not unexpected
    C = torch.tensor([[[1., 0.], [0., 1.]]] * 2)
    ctx = torch.zeros(2, 6)
    # Two identical contexts, forced to visit different cells.
    mask = torch.tensor([[False, True], [True, False]])
    a, b = base.eval()(C, ctx, mask, True), local.eval()(C, ctx, mask, True)
    assert torch.equal(a.cell, b.cell) and torch.equal(a.scale, b.scale)
    with torch.no_grad():
        local.local_scale.copy_(torch.eye(2) * 5.)
    assert local(C, ctx, mask, True).scale.tolist() == [0, 1]
    local.train()(C, ctx, mask, False).logp.sum().backward()
    assert local.local_scale.grad.abs().sum() > 0
    assert local.scale[-1].weight.grad.abs().sum() > 0
