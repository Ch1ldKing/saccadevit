<!-- Slide number: 1 -->
![](图片 13)
COMPUTATIONAL NEUROSCIENCE · PROJECT 3
Saccade-style sampling
![](图片 7)
for a light-weight ViT
A reading of ViT, FocusViT and CAIT and the project plan
Group 3:  
Jiayi Yu (Speaker)
Linhan Li (Speaker)
Xiaodong Liu
Xinyi Liao
Haoyan Yang
Fig. 1 — The Where / What saccade loop. Choi et al., NeurIPS 2022.
22 October 2026

### Notes:
Good morning. In the next ten minutes, I will do two things: first, review three papers on how vision transformers spend computation; then, introduce a project that builds on their ideas and asks what they leave unresolved.

<!-- Slide number: 2 -->
![](图片 2)
OUTLINE
Three papers, one gap, one project
Background
Why a saccade is a computational idea at all
1:20
01
Three papers
ViT, FocusViT, CAIT — what each one buys and what it costs
5:00
02
What they leave
One empty cell — and the 2021 work that already fills part of it
1:20
03
Our project
Questions, method, experiment design, expected numbers
1:20
04
Roadmap
Eight weeks, three gates, one thing we would cut first
0:40
05
2

### Notes:
I will move through five parts: the motivation, the three papers, the gap in existing work, our proposed method, and an eight-week plan. The main talk covers slides one to seventeen. The final six slides are backup material for questions.

<!-- Slide number: 3 -->
![](图片 2)
01 · BACKGROUND
The eye samples. A ViT encodes.
BIOLOGICAL VISION
A VISION TRANSFORMER
![](图片 468)
A 1–2° fovea, blur elsewhere
196 patches, all at full cost
3–4 saccades a second
one pass, no second look
What you look at depends on the task
there is no task input at all
P1
Bottom-up saliency is not a top-down task signal.
Fig. 1 — A wide look proposes a fixation, a second pathway recognises inside it, and the evidence accumulates. Choi et al., NeurIPS 2022.
P2
Between accuracy and compute there is no dial to turn.
3

### Notes:
Human vision does not process every location equally. The fovea provides high-resolution detail over a small area, and eye movements let us shift attention as a task requires. We first gather broad context, look at a relevant region, and accumulate evidence until we can make a decision.
A standard Vision Transformer works differently. It divides an image into patches and processes them in a single pass, usually without an explicit task signal telling it where to look next. This creates two problems: salient regions are not always the regions most useful for the task, and computation is not easily adjusted to the difficulty of each image. I use eye movements here as a design inspiration, not as a claim that a transformer should copy the brain.

<!-- Slide number: 4 -->
![](图片 2)
02 · THREE PAPERS — VIT
Every patch is worth the same
196
![](图片 493)
tokens per image, all equal
A 16×16 patch becomes one token, and every token then costs the same.
Attention is O(N²): the bill is set by the count, not by what matters in the picture.
Position lives in one place only — the embedding. Move a token and that code lies.
Fig. 1 — patchify, linear projection, position embedding, twelve encoder blocks.
Shown for ViT-B; our backbone is ViT-S/16.
So we leave the architecture alone and change which tokens go in.
4

### Notes:
Let us begin with the original Vision Transformer. For a 224-by-224 image with 16-by-16 patches, the model creates 196 image tokens, then adds positional information and processes them with Transformer layers. The key point is that the standard architecture does not explicitly mark which patches matter more.
Self-attention cost grows roughly with the square of the token count. So the computational bill depends heavily on how many tokens we keep. Position is also important: the model receives positional embeddings at the input, which becomes a concern if a later method moves patches around. We will see that FocusViT needs to address exactly this issue.

<!-- Slide number: 5 -->
![](图片 2)
02 · THREE PAPERS — VIT
Data decides the winner. N decides the price.
88.55%
2.5k
2–4×
ImageNet top-1, ViT-H/14, JFT-300M
TPUv3-core-days to train it
less compute than ResNet at equal transfer, five datasets
![](图片 519)
With enough data the convolutional prior stops mattering. That part is settled.
Patch size is the master switch: halve it and N becomes 4×, while attention becomes 16×.
The throughput in the paper is large-batch and TPU-peak. We measure ours at batch 1.
Fig. 3 — accuracy against pre-training size. The crossing point is JFT-300M, not ImageNet-21k.
5

### Notes:
The original ViT paper shows that large-scale pretraining can make Vision Transformers highly competitive. But higher resolution and smaller patches also increase the token count quickly. Halving the patch width makes the number of tokens four times larger, and the attention cost can rise by roughly sixteen times.
That gives us an important design lesson: we should not simply shrink patches everywhere to capture more detail. Instead, we need to decide where high-resolution computation is worth paying for. This leads naturally to methods that select or compress tokens.

<!-- Slide number: 6 -->
![](图片 2)
02 · THREE PAPERS — FOCUSVIT
Move the patch first, then drop the rest
![](图片 533)
Fig. 1 — translation module, offset-aware embedding, perturbed top-K selector, then a standard ViT.
01 · Patch translation
02 · Offset-aware embedding
03 · Perturbed top-K
Each patch first sees a 32×32 window; two ResNet-18 layers predict (dx, dy) and bilinear resampling moves it onto the eye.
A moved token carries a stale position code, so the offset is added back: pe = pe + MLP(dx, dy).
Gaussian noise σ = 0.05, hard top-K, averaged over T draws; at inference σ → 0, one scoring pass.
6

### Notes:
FocusViT addresses token selection in a more spatially aware way. First, it predicts an offset for each patch and translates the patch toward a more useful region. Because the patch has moved, its original positional embedding may no longer describe its location correctly, so the method adds an offset-aware correction. Only after alignment and positional correction does it select the top-scoring tokens.
The order matters: align first, correct the position, and then select. Otherwise, the model may discard useful information before the patches have been properly focused.

<!-- Slide number: 7 -->
![](图片 2)
02 · THREE PAPERS — FOCUSVIT
Reorder the steps and 25% of tokens wins
CONFIGURATION
MAE
![](图片 571)
ViT-S/16 baseline, all tokens
4.98
translation only, no offset term
4.71
top-K only, 51%
5.22
top-K only, 25%
5.69
Fig. 4 — the 25% of patches that survive, drawn back on the face.
translation + 51% + offset
5.22
Reordering is the whole trick: align, then select. Select first and the gain disappears.
4.61
translation + 25% + offset
MPIIFaceGaze disagrees: 5.37 at 100%, 6.25 at 51%, 5.84 at 25% — against a 5.72 baseline.
7

### Notes:
On ETH-XGaze, the reported mean angular error is 4.98 degrees for the ViT-S/16 baseline using all tokens. Keeping only 25 percent of tokens without the full alignment recipe increases the error to 5.69 degrees. With translation and offset-aware correction, the 25-percent setting reaches 4.61 degrees, which is better than the baseline on this dataset.
However, the result is not universal. On MPIIFaceGaze, the sparse settings perform worse than the dense baseline. So the correct conclusion is not that fewer tokens always improve performance. It is that the selection procedure and the evaluation dataset both matter. The paper reports error results here, not measured latency improvements.

<!-- Slide number: 8 -->
![](图片 2)
02 · THREE PAPERS — CAIT
Pruning leaves holes. Merging does not.
![](图片 583)
Fig. 2 — unstructured token pruning, prune-then-finetune, and the two failure routes the paper isolates.
ATME · asymmetric token merging
CDCP · consistent dynamic channel pruning
Two neighbours are concatenated, passed through LayerNorm and a Linear back to C. The grid halves but stays a grid: 196 → 98 → 49. Layers 5 and 8 on DeiT-Small, −43.3% FLOPs; parameters 22.1 → 22.9 M.
A learnable compactor per weight group, with a group-lasso that pushes its norm to zero during training — so a pruned channel can recover instead of staying dead. Alone: 13.9 M, −38.1% FLOPs.
8

### Notes:
CAIT asks a different question: instead of deciding where to look, how can we make the model's computation cheaper? One component, asymmetric token merging, combines neighboring tokens while preserving a grid-like structure. In the reported setup, the token count can shrink from 196 to 98 and then to 49.
Another component uses learnable channel compression and group sparsity to remove redundant channels. The broader lesson is that compression has several forms. Removing scattered tokens, merging tokens, and pruning channels are not identical operations, and each has different effects on downstream processing.

<!-- Slide number: 9 -->
![](图片 2)
02 · THREE PAPERS — CAIT
The trunk speeds up. The head dilutes it.
DECODER
OVERALL
mIoU
vs DEIT-SMALL
vs VTC-LFC
Semantic FPN
1.31×
44.5
+0.2
+1.0
UperNet
1.26×
45.6
+0.7
+1.4
Mask2Former
1.21×
47.2
0.0
+0.9
Accuracy holds. But the heavier the decoder, the smaller the share of the runtime the backbone owns.
And the +0.4 over the original is training time, not compression: trained for the same 600 epochs and never compressed, DeiT-Small reaches 81.0 — CAIT reads 80.2, eight tenths below.
9

### Notes:
On ADE20K, CAIT reports overall speed-ups of 1.31 times with Semantic FPN, 1.26 times with UperNet, and 1.21 times with Mask2Former. The differences show why we need to measure the whole system. Even if the backbone becomes faster, the decoder and other components still take time, so the end-to-end gain may be smaller.
We should also be careful when interpreting accuracy gains. A result that looks better than one compressed baseline may not be better than the uncompressed model. My takeaway is that real latency and fair baselines matter just as much as theoretical FLOPs.

<!-- Slide number: 10 -->
![](图片 2)
03 · WHAT THEY LEAVE
One cell of the spectrum is empty
![](图片 18)
Redrawn on the brief's two axes; grey points are the original figure's positions. ViT and CAIT sit off this plane.
The top right already belongs to V* and DeepEye — reasoning-driven and expensive. We do not fight there.
The empty cell is the same column at the cheap end: task-conditioned aim, a budget chosen per image, a latency that actually materialises.
10

### Notes:
These papers point to different parts of the problem. ViT provides the backbone, FocusViT selects spatially focused patches, and CAIT reduces computation through compression. But these ideas do not, by themselves, give us the complete process we want: task-conditioned selection, repeated observation, a per-image budget, and a confidence-based stopping rule, all evaluated with real latency.
This is the space our project will investigate. I am describing a research direction, not claiming that every component is completely new.

<!-- Slide number: 11 -->
![](图片 2)
03 · WHAT WE TAKE
Inspiration from Papers
ViT
FocusViT
CAIT
ICLR 2021
Adv. Robotics 2026
IEEE TPAMI 2026
WHAT WE TAKE
WHAT WE TAKE
WHAT WE TAKE
Every piece costs the same, and total cost grows with the count squared

So cost follows the count, not the content
Throw most away and still do better, if each piece knows where it came from
Change the dataset and the gain disappears
43% fewer FLOPs, only 1.2× end-to-end
The heavier the decoder, the smaller the gain
Saving computation is not saving time
WHAT IT LICENSES
WHAT IT LICENSES
WHAT IT LICENSES
→ A budget is simply a number of patch
→ Any piece we move must carry its coordinates
→ Align first, then select — the order is the method
→ Verdict is latency, not FLOPs
OUR PROPOSAL
One shared ~5M ViT-S/16.
Look · keep · stop — decided at inference, modulated by the task.
Measurement in p50 / p95 milliseconds, not in FLOPs.
11

### Notes:
Now let's move to our project. What insparation do we get from these project?

In the basic VIT, the cost is not determined by the image content, but the number of patches, and every patch is equal, nothing inside the model says which piece matters. So it lacks the ability to focus on specific part of the image. This limitation need to be addressed. 

From FocusViT: you can throw most pieces away and still do better, if each piece knows where it came from. Therefore, we gain the inspiration that the positional encoding is essential, the model can self-learn a kind of attention on position.  

From CAIT: cutting forty-three percent of the computation bought only 1.2 times end-to-end. So FLOPs and milliseconds are two different quantities, the significant reduction of computation doesn’t mean significant reduction of time.

So:We aim to design the structrue of five-million-parameter ViT teach it where to look, how much to keep, and when to stop — decided at inference under the task.

<!-- Slide number: 12 -->
![](图片 2)
04 · OUR PROJECT
Research Questions
QUESTION
CLAIM TO BE TESTED
HOW IT IS TESTED
How much is a task signal worth in a small model?
H1:  task-conditioned beats saliency, which beats random, at equal budget
Q1
Paired bootstrap, three seeds, stratified by whether the coarse look was right
Should the budget be per sample, or one fixed K?
H2:  stopping when confident beats a fixed number of looks
Q2
fix accuracy, then compare average fixations and p95 latency
Do saved FLOPs become saved milliseconds?
H3:  one model can move the accuracy–latency curve at inference
Q3
sweep K_max and the keep-ratio without retraining; report p50, p95 and peak memory
12

### Notes:
We define three research questions. First, does task-guided token selection outperform saliency-based and random selection at the same budget? 
Second, is confidence-based stopping better than a fixed number of looks?
Third, does reducing computation actually improve inference latency?

These become three hypotheses: task guidance should help selection, adaptive stopping should improve the accuracy-cost trade-off, and the benefit should be visible in not just in FLOPs but also in quality reflection metrices.

<!-- Slide number: 13 -->
![](图片 2)
04 · OUR PROJECT
Methodology
01
02
03
04
Coarse look
Aim — where
Look — what
Accumulate, stop
448², patch 32 → 196 tokens
two layers → context g
where to look, not what it is
π(a | g, e, q) → (x, y), s
q = the task embedding
small policy head, not a CNN
crop s × s at (x, y)
translate, then re-embed
soft top-K, keep 25%
e_t = GRU(e_t−1, z_t)
stop if H(p) < τ, or t = K
one model, many budgets
after Choi 2022
OUR ADDITION 1
after FocusViT
OUR ADDITION 2
t ← t + 1 · look again, carrying the evidence
Four modules, one shared backbone; a red edge marks what is ours.
A · single-look pre-training, supervised
B · policy fine-tuning, REINFORCE with a self-reward
A random or ground-truth box stands in for the fixation; only module 3 is trained.
Reward is the change in log p(y) minus the attention cost, so no fixation labels are needed.
13

### Notes:
Our proposed pipeline begins with a coarse view of the full image. The model then uses task and global context to choose a region for a fine look, updates its prediction, and checks its confidence. If confidence is sufficient, it stops; otherwise, it takes another look, up to a cost limit.

We thought about two method to help model learn where to focus: one is pretraining guidance and one is reinforcement learning.

<!-- Slide number: 14 -->
![](图片 2)
04 · OUR PROJECT
Baseline and Ablations
ID
BASELINE
WHAT IT ANSWERS
full image, all 196 tokens
the upper bound
B0
random patches, same budget
chance level
B1
ABLATIONS
A1
offset term removed
saliency top-K
the brief's own baseline, in one line
B2
A2
stopping removed, K_max fixed
FocusViT, one look, fixed K
static selection — the closest published point
B3
keep-ratio swept 100% → 10%
A3
CAIT-style merging
is merging better than gathering?
B4
A4
coarse pass only, no aim
A5
No task embedding
ours, adaptive look-and-stop
the claim itself
B5
![](图片 172)
Dataset: CUB-200-2011 and CIFAR-100 as a control.
A5 is the one that tests H1 directly: same model, same budget, only the task signal switched off.
![](图片 171)
14

### Notes:
We will compare six baselines, from the full-token model and random selection to saliency selection, FocusViT-style selection, token merging, and our proposed method. We will also run five ablations to isolate the role of position correction, dynamic stopping, the coarse pass, the token budget, and task information.

The main dataset we is CUB-200-2011. CIFAR-100 will be used only as a control, because its small images do not provide enough spatial structure for our main claim.

<!-- Slide number: 15 -->
![](图片 2)
04 · OUR PROJECT
Expections
Left is what we report and the target we set. Right is what would make us give up on a branch.
STOP CRITERIUM
METRIC
TARGET
WHY THIS TARGET
K1
Look at a quarter of the image: five points lost, and more looks do not help.
.
≤ 1.0 pt
Accuracy drop
FocusViT lost 0.37° at 25%
≤ 30%
Image kept
25% was its best setting
K2
Cut FLOPs by forty percent: the time barely drop..
≥ 1.8×
Time per image
CAIT already reached 2.0×
2 – 3
Looks per image
typical for this class
K3
Picking a random part does as well as ours.

Gain from the task
+1.5 – 3 pt
our own claim (H1)
15

### Notes:
Here are our expectations：
Accuracy: within one point — FocusViT lost 0.37 degrees at a quarter of the tiles. How much we look at: at most thirty percent, which was its best setting.
Speed: 1.8 times in the median; CAIT already got two. Looks: two or three. And the task must buy 1.5 to 3 points over saliency.

Three ways to stop. K1: a quarter already costs five points, and more looks cannot save it — that budget is out, but the curve still counts. K2: the clock does not move. K3: a random crop beats our aim, and the choosing is worth nothing.

<!-- Slide number: 16 -->
![](图片 5)
05 · ROADMAP
Project Plan
Algorithm
W1
W2–7, Part1
W2–7, Part2
W2–7, Part3
W8
Reproduction
Look once
Choose where
When to stop
Take it apart
Fix the train and test lists once. Run the plain baseline three times, so we know how much the numbers wobble on their own.
Looking at the partial image, and see what that costs in accuracy.
The model picks the crop itself, against “look where it is bright”.
Stop when it is confident, then put a stopwatch on it.
Remove one part at a time, and write down what each part was worth.
M1 · the baseline reproduces
M2 · one look is worth it
M3 · H1 answered
K2 · the milliseconds moved
the report
WHO DOES WHAT
Xiaodong Liu
Xinyi Liao
Haoyan Yang
Linhan Li 
Jiayi Yu
Baselines and Benchmarks
Look- once mechanism
Area selection mechanism
Stop policy
Experiments and ablation studies
16

### Notes:
Here is our plan. First we should focus on reproducing the paper results.
Then we test: by focusing on the partial image, how doethe cost and accuracy change?
Next, we aim to find a method so that the model picks the crop itself, against “look where it is bright”.
Afterthat, it decides when to stop, then a stopwatch. 

Finally, we conduct experiments and ablation studies and write down which part is most influential to the result.

<!-- Slide number: 17 -->
![](图片 2)
Summary and Takeaways
Spend the budget where it is worth paying, not everywhere.
01
The papers differ in where the selection happens and how computation is reduced. 

02
Ours: the model should decide where to look, how much to compute, and when to stop
03

### Notes:
To conclude, all three papers agree that computation should be spent where it is useful, not everywhere. They differ in where the selection happens and how computation is reduced. 
Our project moves the decision to inference: for each image and each task, the model should decide where to look, how much to compute, and when to stop. Thats's all, thank you.

<!-- Slide number: 18 -->
![](图片 2)
APPENDIX · B1
Widen the input, do not shrink the patch
TOKEN BUDGET — SAME ViT, FOUR SETTINGS
WHAT A SMALLER PATCH BUYS — ViT TABLE 6
INPUT
PATCH
TOKENS
ATTENTION
FIELD OF VIEW
MODEL, 224²
TOKENS
TOP-1
224²
16
196
1×
1× — the standard ViT
ViT-B/16
196
77.91
224²
32
49
0.06×
ViT-B/32
49
73.38
1× — cheaper, blinder
Four times fewer tokens, four and a half points lost.
448²
32
196
1×
4× — our coarse pass
448²
16
784
16×
4× — and sixteen times the bill
So the two passes are costed differently on purpose.
Coarse — spend pixels, not tokens: 448² at patch 32.
Rows one and three cost the same. The coarse pass simply points the same ViT at a four-times wider field of view.
Fine — spend tokens, not pixels: crop 224² at patch 16.
B1

### Notes:
Rows one and three both use 196 tokens, so their attention cost is similar, but the 448-by-448 coarse pass covers a wider field of view. Using patch size 16 at 448 resolution creates 784 tokens and roughly sixteen times the attention cost. We widen the view and coarsen the patch for the first pass, then use finer patches locally.

<!-- Slide number: 19 -->
APPENDIX · B2
FocusViT: the full numbers
MEAN ANGULAR ERROR, DEGREES — LOWER IS BETTER
![](图片 305)
TOKENS KEPT
ETH-XGAZE
MPIIFACEGAZE
100% · translation + offset
4.72
5.37
51%
5.22
6.25
25%
4.61
5.84
ETH-XGaze here is a custom 50/30 split of the official 80-subject training set, not the official test set. On ETH-XGaze 25% is the best row; on MPIIFaceGaze both sparse settings lose to the dense 5.72. The 4.72° row is the offset predictor alone — it only pays once selection is switched on. The ablation without the offset term reads 6.02°.
PARAMETERS
Fig. 3 — which patches the selector keeps at each budget.
GazeTR
GazeSymCAT
UniGaze
FocusViT
11.4M
92.3M
632.0M
5.6M
B2

### Notes:
Not across all datasets. On ETH-XGaze, keeping 25 percent of tokens gives the best reported result in the alignment setup. On MPIIFaceGaze, both sparse settings are worse than the dense baseline. The dataset split and backbone configuration also need to be stated clearly, so I would not generalise the best number to every setting.

<!-- Slide number: 20 -->
APPENDIX · B3
Downstream: accuracy holds, speed transfers
Three domains, all at 1.52× — and the headline gains belong to the compressed baseline
TASK
METRIC
SPEED-UP
vs DEIT-SMALL
vs VTC-LFC
AP-box / AP-mask
COCO
1.52×
+0.4 / +0.4
+1.3 / +1.2
Mask-RCNN, 1333 × 800
DICE
Medical
1.52×
−0.1 / −0.2 / 0.0
+2.3 / +0.8 / +13.0
Synapse / ACDC / Polyp
OA / mF1 / mIoU
Aerial
1.52×
−0.1 / 0.0 / +0.3
+0.3 / +0.3 / +2.4
Potsdam / iSAID
Against the uncompressed model the accuracy is flat, sometimes a tenth of a point down. Against the compressed baseline the gains look large — in DICE mostly because that baseline collapses on Polyp, 65.9 against 78.9.
B3

### Notes:
The reported overall speed-up is 1.52 times across the listed downstream tasks. Accuracy is broadly preserved, but the apparent gains depend on which baseline is used. Against the uncompressed model, the results are mostly flat rather than dramatically improved. The defensible claim is that speed-up transfers while accuracy is largely maintained.

<!-- Slide number: 21 -->
APPENDIX · B4
CIFAR cannot carry the main claim
THE ARITHMETIC
SETTING
TOKENS
CAN IT CHOOSE?
WHAT WE RUN INSTEAD
32² at patch 16
4
no 'where' exists
MAIN
CUB-200-2011 at 448². Discriminative parts are concentrated, so a task-conditioned fixation means something.
upsampled to 224²
49
barely
448² at patch 16
784
yes
SECOND
A synthetic 1024² canvas with small targets. If you do not look, you genuinely cannot find it.
Four tokens cannot support a decision about where to look. At 49, a quarter of them means twelve patches.
CONTROL
CIFAR-100 at 224², for alignment with the literature. Reported as a control, never as the claim.
Two ways out, and we take the first.
1 · change the task to one with spatial structure — CUB-200 at 448², a synthetic 1024² canvas.
CUB-200 is small — 11.8k images — so the error bars will be wide: three seeds, paired bootstrap, strata by object size.
2 · keep CIFAR and use patch 4 — but then every token is a 4×4 colour patch and the pre-trained backbone no longer applies.
B4

### Notes:
At 32-by-32 resolution with patch size 16, an image produces only four tokens. That is too few to meaningfully choose where to look. We therefore use CUB-200 as the main fine-grained task and a synthetic high-resolution search canvas as a second task. CIFAR-100 remains a control for the pipeline, not the main evidence.

<!-- Slide number: 22 -->
APPENDIX · B5
Where the 28× comes from
AdaptiveNN, Nature Machine Intelligence 2025 — cited, not reproduced
It is a coarse-to-fine sequence: look at the scene cheaply, then fixate the task-relevant region repeatedly, accumulating evidence across glances.
the loop — coarse, fixate, accumulate, stop — and the budget knob set at inference.
WE BORROW
claim its scale, its backbone, or its accuracy across nine task families.
WE DO NOT
It stops as soon as the prediction is confident, and the budget can be changed at inference without retraining.
28× is a framework-level number over seventeen benchmarks, with a large backbone and a mature training pipeline. Ours is one verification on a lightweight ViT in eight weeks.
Self-rewarding training removes the need for fixation labels.
Reported on seventeen benchmarks across nine task families, with up to twenty-eight times lower inference cost.
Our anchor is 30% of the tokens, one point lost, 1.8× on one dataset — a claim we can defend.
B5

### Notes:
The 28-times figure is reported by AdaptiveNN across seventeen benchmarks. We cite that result but do not claim to reproduce it. We borrow the coarse-to-fine loop, confidence-based stopping, and adjustable inference budget. Our own targets are narrower: a 30-percent token budget, no more than one percentage point of accuracy loss, and a 1.8-times median-latency improvement.

<!-- Slide number: 23 -->
APPENDIX · B6
References
READ CLOSELY
Dosovitskiy, A. et al. An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale. ICLR 2021, arXiv:2010.11929. — our backbone and our cost model
1
Sochirca, D., Chew, J. Y. and Zhang, X. FocusViT: Dynamic Patch Focus for Transformer-based Gaze Estimation. Advanced Robotics 40(10): 527–538, 2026. — one look, and where to put it
2
Wang, A., Chen, H., Lin, Z., Zhao, S., Han, J. and Ding, G. CAIT: Triple-Win Compression Toward High Accuracy, Fast Inference, and Favorable Transferability for ViTs. IEEE TPAMI 48(2): 1373–1389, 2026; DOI 10.1109/TPAMI.2025.3616854, accepted September 2025. — cost without gaze
3
THE PRIOR WORK THAT SHARPENS OUR Q2
Rao, Y. et al. DynamicViT: Efficient Vision Transformers with Dynamic Token Sparsification. NeurIPS 34, 2021, arXiv:2106.02034. — input-adaptive, but one pass
4
Wang, Y., Huang, R., Song, S., Huang, Z. and Gao, H. Not All Images Are Worth 16×16 Words: Dynamic Transformers for Efficient Image Recognition. NeurIPS 34, 2021. — the per-sample budget, already done
5
Ryoo, M. S., Piergiovanni, A., Arnab, A., Dehghani, M. and Angelova, A. TokenLearner: What Can 8 Learned Tokens Do for Images and Videos? NeurIPS 34, 2021, arXiv:2106.11297. — summaries, not coordinates
6
CITED, NOT ANALYSED
Choi, S. et al. Saccade-based Visual Sampling with Where and What Pathways. NeurIPS 2022. — the loop we inherit, reproduced in the brief
7
AdaptiveNN. Adaptive Coarse-to-Fine Inference with Self-Rewarding Training. Nature Machine Intelligence, 2025. — the stopping rule and the budget knob, summarised in the brief
8
B6

### Notes:
The three papers analysed in depth are ViT, FocusViT, and CAIT. DynamicViT, Dynamic Transformer, and TokenLearner help sharpen the research question about adaptive budgets. AdaptiveNN and the saccade-based sampling work are cited as inspiration from the project brief, rather than fully reproduced here. We should always distinguish published results from our own proposed targets.
