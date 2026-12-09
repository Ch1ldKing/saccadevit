"""Speaking script, one entry per main slide (about ten minutes)."""

NOTES = {
    1: "Good afternoon, we are Group 3. Our project asks whether a small vision transformer can work the way the eye does: one "
       "cheap look at the whole scene, then a few sharp looks where it matters. The frame on the right is a 4K drone image. "
       "The swimmer covers about 0.05 percent of its pixels. Images like this are the reason for the project.",
    2: "A vision transformer cuts the image into 16-pixel patches and pays for every one of them, and attention grows with the "
       "square of the token count. A 224 image is 196 tokens, a 768 image about 2,300, a 4K frame more than 32,000. So in "
       "practice everyone resizes to 224. The figure shows the cost: a 49-pixel target becomes about 14 pixels and can no "
       "longer be recognised. Our idea is to keep the backbone and read native pixels only where they matter.",
    3: "Existing work falls into three groups. Token pruning and merging, such as DynamicViT, ToMe and CAIT, reduce tokens "
       "inside the network, but those tokens come from the resized image, so lost detail stays lost. One-look selection, such "
       "as FocusViT, keeps the top-K patches once and cannot revise that choice. Coarse-to-fine glimpse models are closest to "
       "us, but they were shown with larger backbones. The open question is whether a 5.7-million-parameter ViT can learn "
       "where to look from the class label alone, and whether that pays off in measured time.",
    4: "This is the model. There is one ViT-Tiny, drawn in blue, and it is called twice. First, the image is resized to 224 "
       "and passed through the first two blocks only. That gives a 14 by 14 context map and a first guess. Second, the policy "
       "picks one of 196 cells and one of four crop sizes. Third, that crop is taken from the native-resolution image, the red "
       "line at the top, resized to five by five patches, and passed through all twelve blocks. Finally a GRU adds the new "
       "evidence to its state and predicts the class. In sequential mode the state returns to the policy and aims the next "
       "look.",
    5: "We train in three stages, and the only label we ever use is the class label.\n\nStage 0 is the normal ViT on the"
       " resized image. This is our baseline.\n\nIn Stage A the model learns to read a look. A teacher tells it where to"
       " look, sometimes the right place, sometimes a random one.\n\nIn Stage B the model learns where to look by "
       "itself. Its reward is simple: how much a look makes it more confident in the correct class.\n\nThe chart shows "
       "what each stage adds. Look at CUB on the left. After Stage A, if we let the model look at random places, it "
       "gets only 40 percent. If we show it the right places, the dashed bar, it gets 69. So it can read, but it does "
       "not know where to look. After Stage B it reaches 66, close to that ceiling, without ever seeing a location "
       "label.\n\nOn the Canvas benchmark on the right, the target is small. Random looks almost always miss it, so "
       "accuracy is 6 percent. After Stage B the model reaches 48, well above the 35 of the full-image baseline.",
    6: "Before the details, the main results. Learned fixations beat a saliency baseline by 17.7 points. On small targets, one "
       "25-token look is 5 points more accurate than resizing and 1.2 times faster. At 768 resolution we run at 6.2 times the "
       "throughput of the native-resolution ViT and lose 5.7 points. A single checkpoint covers a range of budgets. The limit "
       "is also clear: at 4K the fixation grid is too coarse, and on DOTA the resized baseline remains best.",
    7: "We use three controlled benchmarks. CUB has 200 bird species at 448 pixels, with boxes and part labels that let us "
       "build an oracle. Canvas is our own synthetic benchmark: a CIFAR-100 image of 32 to 56 pixels is placed on a 512 or 768 "
       "canvas with eight distractors, so the answer depends on one small region. CIFAR-100 upsampled to 224 is the control: "
       "the object fills the frame, and there is nothing local to find.",
    8: "All baselines use the same backbone. B0 is the full image, resized to 224 or at native resolution. B1 and B2 use our "
       "glimpse but look at random positions or at saliency peaks. B3 is one look with learned top-K selection, B4 is token "
       "merging, and the oracle looks at ground-truth boxes. They all share one action space and one Stage-A checkpoint, so "
       "only the fixations differ. Time is reported as batch-1 latency and batch-64 throughput.",
    9: "First, does it matter where the model looks? Yes. On CUB, with the same weights and the same glimpse, random looks "
       "reach 40 percent after three looks, saliency 51, and the learned policy 66. That is 2.4 points below an oracle that "
       "uses the ground-truth boxes. On Canvas the gap is larger, 48 percent against 15, because saliency is attracted by the "
       "distractors. So the class label alone teaches the model where to look.",
    10: "Second, small targets. Each point is one setting of tokens per look and number of looks. At 512, a single 25-token "
        "look is more accurate than resizing and also faster. At 768 the native ViT has to process 2,304 tokens and drops below "
        "a thousand images per second. We are 6.2 times faster and lose 5.7 points. Token merging does not help, because it "
        "starts from the resized image.",
    11: "Third, on CUB one checkpoint gives the whole curve. With two parallel looks of 100 tokens we reach 79.1 percent, 2.8 "
        "points above the 224 baseline, on the Pareto front between the two full-image models. The right panel splits the gain "
        "by bird size: small birds gain almost 8 points, large birds lose 2. The CIFAR control confirms it: when the object "
        "fills the frame, looking closer does not help.",
    12: "The ablations show which parts matter. The glimpse type matters most: resizing the whole crop gives 40 percent with "
        "random looks, a learned top-K selection of patches gives 25. Two components did not help. Removing the offset code "
        "costs less than a point, and removing the task signal q changes nothing, so we dropped the claim of task conditioning. "
        "Early stopping and parallel looks keep the accuracy, and parallel looks cut latency from 2.2 to 1.3 milliseconds.",
    13: "A caution about cost. In FLOPs our model is 45 percent cheaper than the baseline. In milliseconds at batch size 1 it "
        "is slower. A tiny ViT on a GPU is limited by the overhead of each call, not by the token count, and we make several "
        "calls. With CUDA graphs and parallel looks the gap shrinks to 1.8 times. So the gain is against native-resolution "
        "processing, as on the previous slides, and we do not claim a speed-up at batch size 1.",
    14: "For larger inputs we built three 4K benchmarks. Canvas-4K places the same small targets on a 3840 by 2160 canvas and "
        "is evaluated zero-shot with the 768 checkpoints. SeaDronesSee is drone footage over open water; the task is whether a "
        "swimmer is present. DOTA is aerial imagery; the task is whether a small vehicle is present. The real datasets were run "
        "with one seed, so we treat those results as indicative.",
    15: "At 4K the model fails for a geometric reason. The policy chooses among 14 by 14 cells, and at 4K one cell is 274 by "
        "154 pixels. A 128-pixel crop centred on the nearest cell can miss a 70-pixel swimmer completely, as in the left "
        "figure. Even an oracle restricted to the 14 by 14 grid covers the target in only 9 percent of the Canvas scenes. A "
        "tiled 28 by 28 grid raises this to 33 percent, and accuracy follows: from 2.9 to 10.9 percent, while the exact centre "
        "would give 60.9. So recognition works. Localisation is the bottleneck.",
    16: "DOTA is our negative result. The resized baseline has the best average precision, 92, and the lowest latency. Our best "
        "configuration reaches 90.9 at 16 milliseconds. With only 19 positive scenes the difference is not significant. The "
        "masking test explains why resizing wins. If we paint over every one of the 19,062 vehicle boxes, the baseline still "
        "scores 91.8. The label can be read from the scene context, so this benchmark does not test what our method is built "
        "for.",
    17: "To conclude. A light-weight ViT can learn where to look from the class label alone, and its fixations come close to an "
        "oracle. When targets are small, a few native-resolution looks are more accurate and faster than the alternatives. One "
        "checkpoint serves many budgets, and parallel looks reduce latency without losing accuracy. We could not show a "
        "speed-up at batch size 1, a benefit from the task signal, or a win on real 4K tasks. The next steps are finer fixation "
        "proposals for 4K, and benchmarks in which the target pixels decide the label. Thank you.",
}
