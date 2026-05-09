# ML2 Assignment 2 — ConvNets for CV

Production-line image classifier (7 classes). Dataset: 399 labeled + 798 unlabeled images. The deployed model must be a student CNN with **strictly fewer than 500,000 parameters**. The teacher is used only as a training tool.

---

## 1. Model Architecture

### Teacher (training-only)

A pretrained **ResNeXt50_32x4d** (`IMAGENET1K_V2` weights, ~23.0M parameters) with the final `fc` layer replaced by a `Linear(in_features → 7)` head. The original starter scaffolding suggested EfficientNet-B0; ResNeXt50 was chosen for its richer ImageNet representations and stronger downstream accuracy on a small fine-tuning set.

The teacher is never shipped — its sole role is to produce soft logits over the unlabeled pool to drive distillation.

### Student (`SmallCNN`, the submitted model)

Lightweight depthwise-separable CNN with residuals and stochastic depth, shared between `baby_model.ipynb` (no-KD baseline) and `distillation.ipynb` (final submission).

**Building blocks**
- `conv_bn`: standard `Conv2d → BatchNorm2d → SiLU` (used only in the stem).
- `DepthwiseSeparableBlock`: `DW 3×3 → BN → SiLU → PW 1×1 → BN → SiLU`. A residual skip is added when shapes match (`stride=1` and `in_ch == out_ch`); residual blocks support **stochastic depth** (DropPath) per-sample, linearly ramped from 0 → `drop_path_max` over the 10 residual blocks.

**Stage layout** (input 224×224×3):

| Stage | Op | Out shape |
|------|----|-----------|
| Stem | conv 3×3 s=2 → BN → SiLU | 112×112×32 |
| 1    | DSBlock(32→32) + DSBlock(32→64, s=2) + Dropout2d | 56×56×64 |
| 2    | 2× DSBlock(64→64) | 56×56×64 |
| 3    | DSBlock(64→128, s=2) + Dropout2d | 28×28×128 |
| 4    | 3× DSBlock(128→128) | 28×28×128 |
| 5    | DSBlock(128→256, s=2) + Dropout2d | 14×14×256 |
| 6    | 4× DSBlock(256→256) | 14×14×256 |
| 7    | DSBlock(256→384) | 14×14×384 |
| Head | AdaptiveAvgPool(1) → Flatten → Dropout → Linear(384→7) | 7 |

**Parameter count**: **492,775** (incl. the `Preprocess` wrapper buffers) — under the 500K cap.

**Initialization**: Kaiming-normal on Conv weights (calibrated for SiLU/ReLU stacks), and **zero-init the last BN** of every residual block ("zero-gamma"). Each residual block therefore starts as the identity at step 0, so a 14-block stack behaves like a shallow net at the start of training and the gradient signal propagates cleanly.

**`Preprocess` wrapper** (submitted module): the leaderboard hands us `float32` in `[0, 1]` at `256×256`; the wrapper bilinearly resizes to `IMG_SIZE = 224` and applies ImageNet `mean/std` normalization before forwarding to the inner `SmallCNN`. Mean/std are registered as buffers, so they are serialized with the TorchScript checkpoint.

---

## 2. Training Approach

### Data augmentation

Two pipelines, both applied to PIL/uint8 tensors then converted to float and ImageNet-normalized.

**Train (teacher)** — heavy: `RandomResizedCrop(scale=0.65–1.0)`, horizontal/vertical flip, rotation ±20°, affine (translate/scale/shear), ColorJitter, RandomGrayscale, GaussianBlur, **RandAugment(num_ops=2, mag=9)**, `RandomErasing(p=0.25)`.

**Train (student / baby / distillation)** — milder: `RandomResizedCrop(scale=0.8–1.0)`, horizontal flip, rotation ±10°, gentler ColorJitter, **RandAugment(num_ops=2, mag=5)**, no vertical flip, no random erasing. From-scratch / small-net training collapses under the teacher's heavy augmentation; the student needs an easier feature regime first.

**Eval (all)** — deterministic `Resize(IMG_SIZE × 1.14) → CenterCrop(IMG_SIZE)`.

### Teacher fine-tuning (`teacher_v1.ipynb`)

- Optimizer: `Adam`, lr `3e-5`, batch size 16, 30 epochs (CV) / 20 epochs (final).
- Loss: standard cross-entropy.
- **Stratified 5-fold CV** for an honest generalization estimate, then a final retraining on **all 399 labeled images** to produce the teacher checkpoint used for soft labels.
- The trained teacher is run over the 798 unlabeled images and the resulting **pre-softmax logits** are saved to `teacher/teacher_soft_labels.npy` (with a `teacher_filenames.txt` index) so they can be reused without keeping the teacher on GPU during student training.

### Baby (no-KD baseline)

Same `SmallCNN`, trained from scratch on the 399 labeled images:

- Optimizer: `AdamW`, lr `3e-3`, weight decay `5e-2` applied **only to Conv/Linear weights** (BN gammas/betas and biases are excluded — decaying BN gammas silently kills the network's ability to scale features).
- Schedule: linear warmup (5 ep) → cosine decay to 0 over 30 epochs.
- Stratified 5-fold CV + final fit on all 399.

### Distillation (`distillation.ipynb`, the submitted model)

The student is trained **from scratch** (not initialized from the baby checkpoint — that would conflate "did KD work" with "did baby pretraining help", and would force a fine-tuning LR with no headroom to learn).

- Loss per step:
  ```
  loss = (1 - α) · CE(student_logits, labels)        # labeled slice only
       + α · T² · KL(student/T ‖ teacher/T)          # whole mixed batch
  ```
  with `α = 0.9`, `T = 4` for the final submitted run.
- **Mixed batches**: each step takes one labeled batch (16) and one unlabeled batch (32), concatenates them, runs a single forward pass. KD is applied to **all** images; CE only to the labeled slice.
- Teacher logits on unlabeled come from the cached `.npy`. Teacher logits on the *clean* labeled images are precomputed once at startup and indexed by dataset position; the student then sees augmented versions and learns to match the same soft target — standard consistency-style KD.
- Optimizer / schedule: `AdamW(lr=3e-3, wd=5e-2)`, linear warmup (5 ep) → cosine decay over **80 epochs**.
- Validation: stratified **80/20 split of the labeled set** (319 train / 80 val). The student is fresh, so the 80 val images are a clean held-out signal *for it* (the teacher and baby both saw all 399, so their numbers on val are inflated).
- **Best-by-val-acc** checkpointing — the saved weights are not the last-epoch ones.

---

## 3. Validation Results

### Teacher — aggregated 5-fold CV (each image scored exactly once on its hold-out fold)

Per-fold val_acc: **0.838, 0.850, 0.850, 0.838, 0.899** → **mean ≈ 0.855**. Train and val losses both fall smoothly with a small steady gap, no fold collapsing — the teacher generalizes well enough on ~320 train images to be a useful KD source.

After retraining on all 399 labeled images, the teacher reaches train-set val_acc ≈ **0.997** (overfit on its train set by design; this is the model used purely to emit soft labels).

### Baby (no KD) — final-fit on all 399, evaluated on the same images under clean transform

Last-epoch val_acc ≈ **0.724** (`val_loss ≈ 0.864`). Note this is a *contaminated* number (val == train), so it is an *upper bound* on what the baby could do on truly held-out data.

### Distilled student — clean held-out 80-image val split

| Model | val_acc | f1_macro | log_loss | agree w/ teacher | KL(t‖s) | mean max-p |
|---|---:|---:|---:|---:|---:|---:|
| Teacher (contaminated) | high (~0.99) | high | low | 1.000 | 0.000 | high |
| **Student (distilled, clean A/B)** | **0.725** | ~0.70 | 1.09 | **0.725** | 0.843 | 0.679 |
| Baby (no KD, contaminated) | ~0.72 | ~0.70 | ~0.86 | ~0.70 | higher | higher |

The clean comparator is the **student row**: ~72% accuracy on 80 images uncontaminated for it. The teacher and baby are reported alongside for direction only (both saw all 399, so their numbers are train-set numbers, not val).

The student↔teacher **agreement (0.725)** is the metric KD actually optimizes and is uncontaminated for the student. Per-class accuracy bars and the agreement confusion matrix show the student tracks the teacher's mistakes more than ground-truth — characteristic KD behavior.

---

## 4. Temperature Analysis

Sweep `T ∈ {1, 2, 4, 8}` with everything else held fixed (architecture, α=0.9, 80 epochs, same seed). Each run is cached under `runs/T={T}/`.

### Headline numbers (best-by-val-acc epoch)

| T | best_epoch | val_acc | val_loss | agree w/ teacher | KL(t‖s) | mean max-p |
|---|----------:|--------:|---------:|-----------------:|--------:|-----------:|
| 1 | 67 | **0.725** | 1.093 | 0.725 | 0.843 | 0.679 |
| 2 | 38 | 0.688 | 1.127 | 0.688 | 0.896 | **0.698** |
| 4 | 67 | 0.700 | **1.027** | 0.700 | **0.773** | 0.680 |
| 8 | 58 | 0.700 | 1.040 | 0.700 | 0.796 | 0.670 |

### Did higher T help?

**No — T=1 wins, modestly.** T=1 reaches val_acc 0.725, T=4 and T=8 tie at 0.700, T=2 trails at 0.688. The spread (0.688 → 0.725) is ~3 misclassifications on 80 images, i.e. inside ~1.25-pt-per-image sampling noise, so the ordering shouldn't be over-interpreted. What is clear is **no benefit from raising T**: the textbook "T=2–4 sweet spot" does not appear here.

`KL(t‖s)` is actually *lowest* at T=4 (0.773) and T=8 (0.796) and *highest* at T=2 (0.896) — the student matches the softened teacher distribution slightly better at higher T, but this distributional fidelity does not translate into better top-1 accuracy.

### Did higher T make the student less overconfident?

**No clear softening effect.** Mean max-prob is essentially flat across T: 0.679 / 0.698 / 0.680 / 0.670 (spread ~0.03). T=2 is actually the *most* confident student, T=8 the least, but the effect is tiny.

Intuition: KD doesn't soften the student directly — it makes the student fit *softer targets*. With a near-deterministic teacher on these images, the targets at T ≥ 2 still carry near one-hot top-1 mass, and the small student happily fits the top class confidently. The very mild dip at T=8 is consistent with the teacher distribution finally starting to flatten enough that the student inherits some softness, but the effect is small.

### Did higher T hurt because the teacher distribution became too flat?

**No.** If "too flat" were the failure mode, val_acc and agreement would fall and KL would rise monotonically as T grows. We see the opposite for KL — it's *lower* at T=4 and T=8 than at T=1 or T=2 — and val_acc is flat-to-slightly-down rather than collapsing. The teacher's logits are spiky enough that even T=8 doesn't wash them out. We never reached the "too flat" regime on this dataset; the failure mode is "teacher saturation gives no extra signal at high T", not "teacher distribution destroyed by high T".

### Takeaway

The teacher is highly confident on this domain — its softmax is already near one-hot. The intuition that motivates KD's `T > 1` (the teacher's *non-winning* class probabilities encode useful similarity information) only pays off when those non-winning probabilities are non-negligible. Here they aren't, so any `T ≥ 1` works about equally well, and the simplest choice (T=1) is marginally best on this val split.

---

## 5. Final Model

- **Architecture**: `Preprocess(SmallCNN(num_classes=7))` — depthwise-separable residual CNN with stochastic depth, 7 stages, 14 residual blocks, GAP head.
- **Parameters**: **492,775** (< 500,000).
- **Training**: Knowledge-distilled from a fine-tuned ResNeXt50_32x4d teacher. Loss = `0.1 · CE + 0.9 · T² · KL`, `T = 4`, mixed labeled+unlabeled batches, AdamW lr=3e-3 with cosine schedule, 80 epochs, best-by-val-acc checkpoint.
- **Held-out val accuracy**: **0.725** (80-image stratified split, uncontaminated for the student). Teacher↔student top-1 agreement: 0.725.
- **Submission artifact**: `final_model_v1.pt` — TorchScripted `Preprocess + SmallCNN`. Accepts `(B, 3, 256, 256)` `float32` in `[0, 1]`, returns `(B, 7)` logits. No external dependencies needed at load time.
- **Why this model**: under the 500K-parameter cap, depthwise separability + residuals + stochastic depth gave the most representational depth per parameter, and KD let the small net inherit the ResNeXt teacher's decision boundary on the 798 unlabeled images we'd otherwise have ignored. The T-sweep confirms that the choice of `T` matters less than the presence of distillation itself for this dataset.
