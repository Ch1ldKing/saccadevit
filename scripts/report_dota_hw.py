"""Render the Chinese DOTA validation table from one synchronized hardware run."""

import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def gpu(info, hardware, label):
    require(info.get("device", "").split(":")[0] == "cuda" and info.get("hardware") == hardware,
            f"{label}: expected CUDA on {hardware}")


def cohort(info, label):
    require((info["n"], info.get("positive", info.get("positives"))) == (109, 19),
            f"{label}: expected 109 scenes and 19 positives")


def difference(stats):
    lo, hi = stats["ci95_pp"]
    return f"{stats['estimate_pp']:+.2f} pp（95% CI {lo:+.2f} 至 {hi:+.2f}）"


def render(root):
    runs = sorted((root / "logs/dota_validation").glob("*/suite.log"), reverse=True)
    require(runs, "Sync the suite.log and exit_code for the completed validation run")
    run = runs[0].parent
    require((run / "exit_code").is_file() and (run / "exit_code").read_text().strip() == "0",
            f"The latest suite has no successful exit status: {run}")

    timing_runs = sorted((root / "logs/dota_timing").glob("*/suite.log"))
    if timing_runs:
        status = timing_runs[-1].parent / "exit_code"
        require(status.is_file() and status.read_text().strip() == "0", "Supplementary timing is incomplete")

    def result(exp, file):
        return read(root / f"dota4k-{exp}/seed0" / file)

    methods = {s: result("policy_budget" + suffix, "policy_budget.json")
               for s, suffix in [("UHD", ""), ("tiled", "_tiled"), ("960", "_960")]}
    hardware = methods["UHD"]["hardware"]
    require(hardware and hardware.lower() != "cpu", "GPU identity missing")
    for name, info in methods.items():
        gpu(info, hardware, name)
        cohort(info, name)
        width, height, grid, crop = {"UHD": (3840, 2160, 14, 128), "tiled": (3840, 2160, 28, 128),
                                      "960": (960, 540, 14, 32)}[name]
        require((info["width"], info["height"], info["grid"], info["crop_px"], info["keep_ratio"], info["precision"])
                == (width, height, grid, crop, .5, "fp32"), f"{name}: unexpected policy protocol")
    paired = read(root / "policy_comparisons/dota4k_paired.json")
    tiled = read(root / "policy_comparisons/dota4k_tiled_seed0.json")
    cohort(paired, "paired")
    cohort(tiled, "tiled paired")
    gpu(tiled, hardware, "tiled paired")
    for name, policy in [("uhd", methods["UHD"]), ("960", methods["960"])]:
        gpu(paired[name], hardware, name)
        require(len(set(paired[name]["random_seeds"])) == 5 and policy["checkpoint"] == paired[name]["checkpoint"],
                f"{name}: paired results differ from policy evaluation")
    uhd = paired["uhd"]
    contrasts = {(r["first"], r["second"]): r["ap"] for r in uhd["contrasts"]}
    times = [result(exp, "runtime_cuda.json") for exp in ("runtime", "runtime_b4")]
    for batch, info in zip([1, 4], times):
        gpu(info, hardware, f"runtime b{batch}")
        require(info["batch"] == batch and info["dtype"] == "fp32" and not info["graph"] and
                info["size_hw"] == [2160, 3840] and len(set(info["image_ids"])) == 4 and
                (info["crop_px"], info["local_tokens_per_look"]) == (128, 100), f"runtime b{batch}: protocol mismatch")
    require(times[0]["image_ids"] == times[1]["image_ids"] and times[0]["checkpoint_sha256"] == times[1]["checkpoint_sha256"],
            "Runtime inputs or model weights differ between batch sizes")
    for info in methods.values():
        require(times[0]["checkpoint_sha256"]["B5"] == info["checkpoint_sha256"], "B5 checkpoint mismatch")
    measured = {}

    def metrics(name, ap, hit=None):
        s = f"AP **{ap:.2f}**"
        if hit is not None:
            s += f"；命中 {hit:.2f}%"
        if name:
            ms = times[0]["metrics"][name]["p50_ms"]
            speed = times[1]["metrics"][name]["images_per_second"]
            measured[name] = (ap, -ms, speed)
            s += f"；{ms:.2f} ms；{speed:.1f} 图/s"
        return s

    lines = ["# DOTA 4K 同机验证", "",
             f"{hardware}，CUDA FP32，seed 0。验证集共 109 张，19 张含小型车辆。"
             "AP 为图级正类平均精度（%）；命中率为正图中至少一次裁剪覆盖任一车辆框面积一半的比例。", "",
             "耗时列依次给出 batch 1 的 p50 和 batch 4 按中位批耗时计算的吞吐。"
             f"所有方法共用四张已驻留显存的 UHD 画布，预热 {times[0]['warmup']} 次、测量 {times[0]['iters']} 次。"
             "模型预处理和 CUDA 同步计入耗时，图像解码与主机传输在计时前完成。", "",
             "| 方法名 | 实验设置 | Metrics | Claim |", "|---|---|---|---|"]

    if timing_runs:
        timing_dir = timing_runs[-1].parent
        load_log = timing_dir / "gpu_after.log"
        if load_log.is_file():
            processes = [line.split(", ") for line in load_log.read_text().splitlines()]
            if any(len(fields) == 3 and fields[0].isdigit() for fields in processes):
                first = read(timing_dir / "prior_runtime.json")["metrics"]["B0-224"]["p50_ms"]
                first_speed = read(timing_dir / "prior_runtime_b4.json")["metrics"]["B0-224"]["images_per_second"]
                note = ("补测前显卡已有负载，结束后仍有另一 CUDA 进程在运行。下表是共享负载下各方法轮流运行的结果。"
                        f"首轮 B0-224 为 {first:.2f} ms、{first_speed:.1f} 图/s，可与表中的复测值对照。")
                lines[-2:-2] = [note, ""]

    def row(name, setting, m, claim):
        lines.append(f"| {name} | {setting} | {m} | {claim} |")

    for res in (224, 448):
        exp = f"tome_{res}"
        info = result(exp, "paired_val.json")
        gpu(info, hardware, exp)
        cohort(info, exp)
        require(info["resolution"] == res and info["dtype"] == "float32" and info["tome_commit"] == times[0]["tome_revision"]
                and times[0]["checkpoint_sha256"][f"B0-{res}"] == info["checkpoint_sha256"], f"{exp}: weights/protocol mismatch")
        dense, merge = (100*info["metrics"][x]["ap"] for x in ("dense", "tome"))
        row(f"B0-{res}", f"整图缩至 {res}²，12 层稠密 ViT", metrics(f"B0-{res}", dense),
            f"稠密分类器在此预览尺寸下正确分类 {round(109*info['metrics']['dense']['accuracy'])}/109 张。")
        name = f"ToMe-{res}"
        delta_ms = times[0]["metrics"][name]["p50_ms"] - times[0]["metrics"][f"B0-{res}"]["p50_ms"]
        row(name, f"同一 B0 权重，每层合并 {info['r']} 个 token", metrics(name, merge),
            f"合并后 AP 变化 {merge-dense:+.2f} pp，单图中位耗时变化 {delta_ms:+.2f} ms。")

    def trajectory(policy, k):
        key = f"{policy}_K{k}"
        return uhd["ap_pct"][key], uhd["any_hit_pct"][key]

    for k in (1, 3):
        comp = contrasts[("learned_K3", "learned_K1")] if k == 3 else contrasts[("learned_K1", "dense_B0_224")]
        desc = "三眼相对一眼" if k == 3 else "相对 B0-224 "
        row(f"B5 学习选点 K={k}", f"14×14 网格，{k} 次 128 px 裁剪，每眼 100 token",
            metrics(f"learned-K{k}", *trajectory("learned", k)), f"{desc}的 AP 差为 {difference(comp)}。")
    row("B5 显著性 K=2", "同一识别器，按频谱残差选两眼", metrics("saliency-K2", *trajectory("saliency", 2)),
        f"同为两眼时，显著性相对学习选点的 AP 差为 {difference(contrasts[('saliency_K2','learned_K2')])}。")
    row("B5 随机 K=3", "相同裁剪预算，取五条随机轨迹的指标均值", metrics(None, *trajectory("random", 3)),
        f"三眼学习选点相对随机的 AP 差为 {difference(contrasts[('learned_K3','random_K3')])}。")
    for k in (1, 3):
        tr, = [r for r in tiled["results"] if r["k"] == k]
        claim = f"相对同预算 14×14 的 AP 差为 {difference(tr['ap']['tiled_minus_original'])}。"
        if k == 3:
            comparison = tiled["tiled_k3_vs_full_image"]["B0-224"]["tiled_minus_baseline"]
            claim = claim.rstrip("。") + f"，相对 B0-224 为 {difference(comparison)}。"
        row(f"B5 分块 K={k}", f"28×28 候选网格，{k} 次 128 px 裁剪，复用 14×14 模型权重",
            metrics(f"tiled-learned-K{k}", tr["ap"]["tiled_pct"], tr["cumulative_any_hit"]["tiled_pct"]),
            claim)
    tiled_rows = methods["tiled"]["results"]
    saliency, = [r for r in tiled_rows if r["policy"] == "saliency" and r["k"] == 3]
    learned, = [r for r in tiled_rows if r["policy"] == "learned" and r["k"] == 3]
    positives = methods["tiled"]["positives"]
    highest = max(r["any_hit"] for m in ("UHD", "tiled") for r in methods[m]["results"])
    rank = "，达到本次 UHD 选点对照的最高观测命中率" if saliency["any_hit"] == highest else ""
    row("B5 分块显著性 K=3", "28×28 网格按频谱残差选三眼，裁剪和识别器与分块学习策略相同",
        metrics("tiled-saliency-K3", 100*saliency["ap"], 100*saliency["any_hit"]),
        f"显著性命中 {round(positives*saliency['any_hit'])}/{positives} 张正图{rank}，"
        f"同预算分块学习选点命中 {round(positives*learned['any_hit'])}/{positives} 张。")
    low = paired["960"]
    low_ref = result("tome_224_960", "paired_val.json")
    gpu(low_ref, hardware, "ToMe-224, 960 input")
    cohort(low_ref, "ToMe-224, 960 input")
    require(low_ref["checkpoint_sha256"] == times[0]["checkpoint_sha256"]["B0-224"] and low_ref["resolution"] == 224,
            "960 full-image controls use different B0 weights or ViT input size")
    low_base = 100 * low_ref["metrics"]["dense"]["ap"]
    low_tome = 100 * low_ref["metrics"]["tome"]["ap"]
    row("B5 分辨率对照", "同一场景缩至 960×540，三眼、32 px 裁剪，保持相对视野", metrics(None, low["ap_pct"]["learned_K3"],
        low["any_hit_pct"]["learned_K3"]) + f"；同输入 B0-224 / ToMe-224 AP {low_base:.2f} / {low_tome:.2f}", f"三眼下 UHD 相对 960 输入的 AP 差为 {difference(paired['uhd_minus_960']['learned_K3']['ap'])}。")
    masking = result("b0_full", "vehicle_masking_val_cuda.json")
    gpu(masking, hardware, "masking")
    s = masking["summary"]
    cohort(s, "masking")
    require(masking["sha256"] == times[0]["checkpoint_sha256"]["B0-224"], "Masking checkpoint mismatch")
    est, lo, hi = (100*v for v in s["ap_effect_ci"]["sham_minus_target"])
    sham = sum(s["ap"][f"sham{i}"] for i in range(s["matched_shams"])) / s["matched_shams"]
    row("B0-224 遮挡对照", "正图遮全部车辆框或等面积背景；负图保持原样",
        f"AP 原图 {100*s['ap']['original']:.2f}；遮车 {100*s['ap']['target']:.2f}；遮背景 {100*sham:.2f}",
        f"遮背景相对遮车辆的 AP 差为 {est:+.2f} pp（95% CI {lo:+.2f} 至 {hi:+.2f}）。")
    front = [a for a, v in measured.items() if not any(all(b >= x for b, x in zip(w, v)) and
             any(b > x for b, x in zip(w, v)) for w in measured.values())]
    best_ap = max(measured, key=lambda name: measured[name][0])
    fastest = max(measured, key=lambda name: measured[name][1])
    lines += ["", f"在 {len(measured)} 个计时配置中，{best_ap} 的 AP 最高（{measured[best_ap][0]:.2f}%），"
              f"{fastest} 的单图延迟最低（{-measured[fastest][1]:.2f} ms）。按 AP、单图延迟和批吞吐的实测点估计，三项联合的 Pareto 前沿为 "
              + "、".join(front) + "。前沿只覆盖表中同时测得三项指标的配置。配对区间按场景在正负类内重采样。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Local copy of the remote output directory")
    p.add_argument("--dest", type=Path, required=True)
    args = p.parse_args()
    try:
        rendered = render(args.root)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        p.exit(1, f"Report incomplete: {exc}\n")
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(rendered)
