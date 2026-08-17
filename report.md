# Fine-Tuning a Vision Transformer with a CNN Baseline (PlantVillage)

## 1. Problem & Data

The task is to fine-tune a Vision Transformer and a comparable CNN on the same image
classification problem under a matched training budget, and investigate where and why they
differ. I used PlantVillage — 38 crop-disease classes, leaf images against mostly plain
backgrounds. I used a fixed-seed random subsample (6,000 train / 1,000 validation / 1,500 test)
out of the full ~54k images, mainly for training speed — the goal here was the architecture
comparison and interpretability analysis, not maximizing absolute accuracy on the full corpus.

One thing worth recording: on my first attempt at loading the pretrained ViT checkpoint
(`google/vit-base-patch16-224-in21k`), the backbone weights silently failed to load due to a
library version mismatch — every actual pretrained weight came back as "missing," and only the
new classification head was real. That run produced a ViT that was effectively trained from
random initialization, and it made the whole architecture comparison meaningless (the CNN was
legitimately using ImageNet-pretrained weights while the "pretrained" ViT wasn't using
pretrained weights at all). I caught this by checking the model-loading log rather than just
trusting that `from_pretrained` had worked, fixed the library version, and reran. The results
below are from the corrected run — the log confirms only `classifier.bias` and
`classifier.weight` were newly initialized (which is exactly what should happen: a fresh head
for 38 classes, real pretrained weights everywhere else).

## 2. Method

ViT-B/16 (`google/vit-base-patch16-224-in21k`) and ResNet-50 (ImageNet-pretrained) were each
fine-tuned on the same data, same number of epochs (5, with early stopping on validation
accuracy), same augmentation (resize + horizontal flip), and same seed. Each model used its own
appropriate input normalization (ViT was pretrained with mean/std of 0.5, ResNet with standard
ImageNet stats) since using the wrong one for either model would have quietly handicapped it —
everything else about the training setup was identical.

## 3. Original Contribution

My hypothesis was that ViT and the CNN baseline would disagree most on images where the
diagnostic lesion is small and off-center — I expected ViT's global self-attention to integrate
context across the whole leaf better, while the CNN's more local receptive fields might miss or
under-weight small, spatially isolated lesions.

To test this without needing a third training run, I combined two things that both use the two
models I was already fine-tuning: a per-class accuracy disagreement analysis (which classes does
each model handle better?), and an interpretability comparison — attention rollout for ViT
against Grad-CAM for ResNet — on examples drawn from the most-disagreement classes.

## 4. Experiments

Both models were evaluated on the same 1,500-image test set. I computed overall accuracy and
macro-F1 (macro-F1 matters here since PlantVillage's 38 classes aren't perfectly balanced), then
per-class accuracy for each model separately, and looked at where the two models diverge the
most. For the three largest-disagreement classes, I picked one test example from each and
generated both an attention-rollout map (ViT) and a Grad-CAM map (ResNet) side by side with the
original image.

## 5. Results & Analysis

| Model | Accuracy | Macro-F1 |
|---|---|---|
| ViT-B/16 | 98.53% | 97.17% |
| ResNet-50 | 98.20% | 97.43% |

The two models are essentially tied in aggregate — ViT slightly ahead on accuracy, ResNet
slightly ahead on macro-F1 (likely driven by a handful of smaller/imbalanced classes weighting
macro-F1 differently than accuracy). Given how close these numbers are, the interesting part of
this project isn't which model "wins" overall — it's whether they make *different* mistakes,
which the per-class table below confirms:

| Class | ViT acc | ResNet acc | Diff (ViT − ResNet) |
|---|---|---|---|
| Corn Cercospora leaf spot | 0.667 | 1.000 | −0.333 |
| Potato healthy | 0.500 | 0.833 | −0.333 |
| Corn Northern Leaf Blight | 0.960 | 0.800 | +0.160 |
| Tomato Early blight | 0.903 | 0.839 | +0.065 |
| Grape healthy | 0.941 | 1.000 | −0.059 |
| Potato Late blight | 0.947 | 0.895 | +0.053 |
| Cherry healthy | 0.955 | 1.000 | −0.045 |
| Pepper bell Bacterial spot | 1.000 | 0.968 | +0.032 |
| Tomato Target Spot | 0.952 | 0.929 | +0.024 |
| Tomato Spider mites | 1.000 | 0.979 | +0.021 |

This is a genuinely bidirectional split — each architecture clearly wins on some classes and
clearly loses on others, which is what makes the interpretability comparison worth doing (if one
model had simply been better everywhere, there wouldn't be much to explain).

![ViT attention rollout vs. ResNet Grad-CAM on three disagreement-class examples](figures/vit_vs_cnn_interpretability.png)

*Figure 1: True label, image, ViT attention rollout, and ResNet Grad-CAM for one example each
from the Corn Cercospora, Potato healthy, and Corn Northern Leaf Blight classes.*

Figure 1, row 1 (Corn Cercospora) is the most informative example, and it actually goes against
my original hypothesis rather than confirming it. On this image, ViT misclassified it as
Northern Leaf Blight while ResNet got it right. Looking at the maps: ResNet's Grad-CAM lands
tightly on the actual diseased patch in the middle of the leaf. ViT's rollout is diffuse, and its
brightest region sits toward the bottom-left of the image — off the lesion entirely, closer to
the leaf edge. This is the opposite of what I predicted: I expected ViT's global attention to
help it integrate context around a small lesion better than a CNN's local receptive fields would.
Here, the CNN's tight local focus is exactly what found the lesion, while ViT's broader attention
seems to have diffused away from it and gotten distracted by something else in the frame.

Row 3 (Corn Northern Leaf Blight) is more consistent with the hypothesis, though less
dramatically — both models classify this example correctly, and this is one of ViT's stronger
classes overall in the disagreement table (+0.160). Row 2 (Potato healthy) is a case where both
models happen to get this specific example right, even though the class-level table shows ResNet
ahead on this class overall (−0.333) — a reminder that one example isn't the same as the
class-level pattern, and I'd want to look at more than one image per class before drawing a firm
conclusion about any single class.

## 6. Discussion & Observation

**1. Design a hybrid that injects attention into a CNN (or convolution into a ViT). Where would
you place it, and what change in learned features would you predict?**

Based on what Figure 1's Cercospora example showed, I'd lean toward injecting self-attention
relatively *late* in a CNN rather than early — after the convolutional layers have already
built up spatially precise, locally-grounded features (which is what let ResNet's Grad-CAM
localize tightly on the actual lesion), and only then let attention integrate global context on
top of those already-precise local features. My reasoning is basically the reverse of what I
would have said before running this experiment: I originally expected global attention early in
processing to help find small lesions, but what I actually observed is that global attention
(as used by ViT throughout its whole depth) seems to have diluted focus away from a small,
spatially precise region rather than helping locate it. Placing attention late, after strong
local features already exist, would hopefully let the model use global context for things
attention is genuinely good at — relating a lesion to its position on the leaf, or aggregating
evidence from multiple small lesions — without giving up the CNN's early precision at pinpointing
where those lesions actually are.

**2. Put ViT's attention maps and the CNN's Grad-CAM side by side. What does each focus on, and
does the difference match your intuition?**

This is essentially what Figure 1 already shows, so I'll describe the three examples directly
rather than in the abstract. On the Cercospora example, ResNet's Grad-CAM is tight and
lesion-aligned; ViT's rollout is diffuse and drifts toward the leaf edge — a clear case where
Grad-CAM's focus looks more "correct" by eye, and this also happens to be the example where
ResNet's prediction was right and ViT's was wrong. On the healthy potato leaf, both maps are
fairly broad (there's no lesion to localize, so this isn't very diagnostic either way, though
ResNet's Grad-CAM is still noticeably more concentrated toward the leaf center than ViT's
rollout). On the Northern Leaf Blight example, ViT's rollout shows a couple of distinct hot spots
along the lesion streaks rather than one single tight blob, which is a different *style* of
localization than Grad-CAM's — more scattered/multi-region rather than one concentrated peak —
but it's still roughly aligned with the visible lesion in this case, unlike the Cercospora
example. My intuition going in was that ViT's attention would consistently look more "spread
out" than Grad-CAM, and that much held up across all three examples — what I didn't expect is
that this spread-out quality would sometimes mean spreading onto the actual diagnostic region
(Northern Leaf Blight) and sometimes mean spreading away from it entirely (Cercospora), rather
than consistently helping or consistently hurting.

## 7. Limitations & Next Steps

Three examples is a small sample to draw firm conclusions from about a systematic
architecture-level pattern — the per-class disagreement table has ten classes with a meaningful
gap, and I only visualized one image from three of them. A more thorough version of this analysis
would sample several images per disagreement class and check whether the "ViT diffuses away from
small lesions" pattern from the Cercospora example generalizes, or whether that was closer to a
one-off case. I also used a 6,000-image training subsample rather than the full ~54k-image
PlantVillage corpus, purely for training speed — it's possible the disagreement pattern would
look different with more training data, since both models might converge toward more similar
learned features given enough examples per class. Given more time, I'd want to run the attention
rollout / Grad-CAM comparison across a larger sample of the top-disagreement classes and check
whether the ViT-diffuses-away-from-small-lesions pattern holds up as a real, reproducible
tendency rather than an artifact of this one training run and this one example image.
