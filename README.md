# Fine-Tuning a Vision Transformer with a CNN Baseline (PlantVillage)

Fine-tuning a Vision Transformer and a ResNet-50 baseline on the same crop-disease classification
task, then comparing where and why they disagree using attention rollout and Grad-CAM. Built as
part of an Advanced Data Mining course project (Spring 2026).

## Summary

- **Data**: PlantVillage, 38 crop-disease classes. A fixed-seed subsample (6,000 train / 1,000
  val / 1,500 test) out of the full ~54k images.
- **Models**: ViT-B/16 (`google/vit-base-patch16-224-in21k`) and ResNet-50 (ImageNet-pretrained),
  fine-tuned under a matched training budget (same data, epochs, augmentation, seed).
- **Original contribution**: per-class disagreement analysis to find where the two architectures
  differ most, followed by attention rollout (ViT) vs. Grad-CAM (ResNet) visualizations on
  examples from the top-disagreement classes.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| ViT-B/16 | 98.53% | 97.17% |
| ResNet-50 | 98.20% | 97.43% |

The two models are essentially tied in aggregate, but per-class accuracy reveals a genuinely
bidirectional split — each architecture clearly wins on some classes and loses on others. On the
clearest disagreement example (Corn Cercospora), ResNet's Grad-CAM localized tightly on the
actual lesion and classified correctly, while ViT's attention rollout was diffuse and drifted
toward the leaf edge, missing the diagnostic region and misclassifying — the opposite of the
original hypothesis that ViT's global attention would help more on small, spatially isolated
lesions. Full writeup, including the interpretability figure and discussion, is in
[`report.md`](./report.md).

## Running it

Self-contained, runs top to bottom in Google Colab with a GPU runtime. Downloads PlantVillage and
both pretrained models automatically — no manual data setup needed.

1. Open `notebook.ipynb` in Colab.
2. Set **Runtime > Change runtime type > GPU**.
3. **Runtime > Run all**.

## Dependencies

Installed automatically by the first cell: `transformers==4.46.3`, `accelerate==1.1.1`,
`scikit-learn`, `torch`, `torchvision`, `datasets`. The transformers version is pinned
deliberately — newer releases changed ViT's internal module naming and fail to load this
checkpoint's pretrained weights correctly. No local setup needed if running in Colab.

## Reproducibility

Random seed fixed at 42 throughout. ViT and ResNet use different input normalization (matching
what each was pretrained with) but identical data, augmentation, epoch count, and evaluation
protocol.
