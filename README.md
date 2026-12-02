# Alzheimer's Disease MRI Classification: ConvNeXt, Data Integrity & Model Reliability

**A reproducible deep-learning study of Alzheimer's disease (AD) versus cognitively normal (CN) classification using ADNI brain MRI slices.**

**Author:** Yuejia Bai · **University of Queensland** · **2026**  
**Stack:** Python · PyTorch · ConvNeXt · CNNs · medical image processing · model calibration · Grad-CAM · Slurm/GPU computing

> **Scope:** This is a research and engineering prototype, not a medical device or a clinical diagnostic system. Predictions are made from 2D MRI slices, not from a physician-reviewed patient assessment.

## Overview

Alzheimer's disease is associated with structural changes in the brain, including cortical and hippocampal atrophy. MRI-based classification is an interesting application of deep learning, but a useful research result requires more than a high accuracy number. The dataset must separate patients correctly, the comparison models must be evaluated fairly, and the model's confidence needs to be examined—especially when it makes mistakes.

I built an end-to-end image-classification pipeline to investigate those questions. The project includes a **ConvNeXt implemented from scratch**, two CNN comparison models, patient-identity checks using ADNI metadata, GPU training and reproducible evaluation, and analysis of errors and prediction confidence.

An important finding emerged while auditing the data: **216 of 331 test subjects in an initial dataset arrangement also appeared in the training folder through a different MRI scan**. This overlap was not obvious from the image filenames, which contained *scan/image IDs*, not patient IDs. I reported the finding to the UQ team responsible for the dataset, and subsequently evaluated the models on a revised split with no shared subjects between development and test data.

On this revised **subject-disjoint** split, a parameter-matched plain CNN achieved **85.16% slice-level accuracy (AUROC 0.929)**, compared with **76.19% (AUROC 0.840)** for ConvNeXt. The simpler CNN also had fewer high-confidence mistakes. The result changed my initial assumption that a more modern backbone would necessarily be the stronger choice on a relatively small medical imaging dataset.

### At a glance

| | Result |
|---|---|
| **Task** | Binary classification: Alzheimer's disease (AD) vs cognitively normal (CN) |
| **Input** | 224 × 224 MRI slices with optional adjacent-slice context (2.5D input) |
| **Data** | ADNI MRI slices, with patient identities recovered from metadata |
| **Models** | ConvNeXt (~1.90M parameters), matched CNN (~1.83M), small CNN (~24K) |
| **Primary comparison** | Revised split: 202 unseen test subjects, 9,000 slices, no train/test subject overlap |
| **ConvNeXt** | 76.19% accuracy · 0.840 AUROC |
| **Matched CNN** | **85.16% accuracy · 0.929 AUROC** |
| **Further analysis** | Patient leakage audit, calibration, reject option, subgroup analysis, Grad-CAM, failure cases |

## What I built

The repository contains the full experimental workflow rather than just a trained neural network:

1. **Data preparation and identity auditing.** Read the MRI slices and metadata, map scan IDs back to ADNI subject IDs, check overlapping subjects, and build patient-level training and validation partitions.
2. **Models implemented in PyTorch.** A compact ConvNeXt with custom residual blocks and stochastic depth, alongside a small CNN and a parameter-matched CNN for comparison.
3. **Training and evaluation.** Configurable training scripts with AdamW, cosine learning-rate scheduling, EMA, label smoothing, model selection on validation, and three-seed ensembles.
4. **Reliability analysis.** Per-class metrics, AUROC, reliability diagrams, expected calibration error (ECE), Brier score, and a confidence-based referral rule.
5. **Failure investigation.** Examine missed AD cases and false alarms at the scan level; compare acquisition year, MRI sequence, subject history, slice-level error patterns, and Grad-CAM maps.
6. **Reproducibility.** Recorded configurations, training histories, protocol notes, evaluation outputs, unit tests, and GPU resource measurements.

## 1. From MRI slices to a prediction

Each example is a 2D slice from a structural brain MRI. The model predicts whether that slice belongs to the **AD** or **CN** category. Each scan contributes 20 exported slices in the dataset used for this project.

For the final ConvNeXt experiments I used a **three-slice context input**: the preceding, current, and following slices from the *same scan* form the three input channels. For the first and last slice, the edge slice is repeated. This adds a small amount of spatial context without training a full 3D model. **The evaluation unit remains a single slice**, and all headline accuracy numbers are slice-level results.

### Model pipeline

```mermaid
flowchart TD
    A[ADNI MRI scan] --> B[Select current slice and adjacent slices]
    B --> C[Resize to 224 × 224 and normalize]
    C --> D[Three-channel 2.5D input]
    D --> E[ConvNeXt stem: 4 × 4 convolution, stride 4]
    E --> F[Stage 1: 56 × 56 × 32, 2 blocks]
    F --> G[Stage 2: 28 × 28 × 64, 2 blocks]
    G --> H[Stage 3: 14 × 14 × 128, 4 blocks]
    H --> I[Stage 4: 7 × 7 × 256, 2 blocks]
    I --> J[Global average pooling and linear classifier]
    J --> K[AD / CN probabilities]
```

The diagram describes the compact ConvNeXt used here. Each block uses a 7 × 7 depthwise convolution, LayerNorm, a pointwise expansion and projection with GELU, LayerScale, and a residual connection with stochastic depth. The four stage widths are **32 / 64 / 128 / 256**, with block depths **2 / 2 / 4 / 2**. This version has **1,900,898 trainable parameters**, with **no pretrained weights**.

The classification head produces two logits. Throughout the analysis, **AD is treated as the positive class** when reporting precision, recall, AUROC, and the confusion matrix. A probability threshold of **0.5** was used for the principal model comparison.

![ConvNeXt training and validation curves](figures/convnext_training_curves.png)

*One ConvNeXt training run. Training includes label smoothing, whereas the plotted validation loss uses ordinary cross-entropy, so the loss curves should not be compared as if they were calculated identically.*

## 2. Data preparation and the patient-overlap investigation

### Preprocessing

The input processing is implemented in [`dataset.py`](dataset.py):

- Resize each slice to **224 × 224** and convert it to grayscale.
- Scale image intensities to **[0, 1]**, then normalize with mean and standard deviation of **0.5**, producing values in **[−1, 1]**.
- Build either a single-slice three-channel input or the adjacent-slice `context3` input.
- Apply small affine transforms (rotation, translation, scaling) and Gaussian noise **during training only**. Validation and test slices are not augmented.
- Split development data by **patient identity**, with assertions against training/validation subject overlap.

### Why scan-level separation was not enough

The initial data folders separated MRI scans, but a patient can have scans from multiple visits. The exported filenames used an image identifier followed by a slice index; the identifier is **not** a patient ID. I matched each image identifier to the ADNI metadata and recovered the subject ID from the original scan path.

This revealed **216 shared subjects out of 331 subjects in the initial test folder**, despite the scans themselves being different. The effect was visible when test results were separated by whether the patient had appeared in development data:

| Initial test group | Subjects | MRI slices | Slice-level accuracy | AD recall |
|---|---:|---:|---:|---:|
| Subjects with another scan in the training folder | 216 | 5,560 | **90.4%** | 88.1% |
| Previously unseen subjects | 115 | 3,440 | **50.8%** | 33.3% |

The groups also have **different class distributions** (37% AD versus 69% AD), and scan year is associated with diagnosis labels in these data. The accuracy gap therefore should **not** be attributed to patient overlap alone. It showed that the initial test score was difficult to interpret as performance on genuinely new patients.

I reported the ID-mapping issue to the dataset's teaching team, which confirmed the distinction between image IDs and patient IDs. A revised version of the data was later provided with **zero shared subjects** between development and test sets. The model comparison below uses that revision.

### Revised evaluation split

| Group | Patients | Notes |
|---|---:|---|
| Development data (training + validation) | 478 | Subject-stratified development split; 382 train / 96 validation subjects |
| Held-out test data | 202 | All unseen during training; **9,000 slices** |
| Train/test shared patients | **0** | Verified against ADNI metadata |

The revised split preserves **4,460 AD** and **4,540 CN** test slices. Because the earlier and revised datasets assign the same images to different subject-level partitions, their aggregate accuracies should not be read as a controlled before/after improvement from a single intervention.

## 3. Training the models

For the principal comparison, ConvNeXt and the parameter-matched CNN were trained with the same input mode, model-selection rule, and random seeds (**42, 43, 44**). Each final prediction is the average AD probability from the three models.

| Setting | Configuration |
|---|---|
| Optimizer | AdamW, learning rate **3 × 10⁻⁴**, weight decay **0.03** |
| Training | **30 epochs**, batch size **8** |
| Schedule | 1 warm-up epoch, then cosine decay |
| Stabilisation | Exponential moving average (EMA), decay **0.999** |
| Regularisation | Label smoothing **0.1**, modest training-only augmentation |
| Checkpoint selection | Highest **validation macro-F1**, with AD recall and loss as tie-breakers |
| Prediction threshold | **0.5** for the main comparison |
| Ensemble | Three independently trained seeds; average AD probability |

The **MatchedCNN** is a conventional VGG-style network with stacks of 3 × 3 Conv–BatchNorm–ReLU layers, max-pooling, global average pooling and a classifier. At **1,834,122 parameters**, it is close in size to ConvNeXt's **1,900,898** parameters. Using a similar parameter budget and identical input/ensemble settings made this comparison more informative than comparing ConvNeXt against a tiny CNN alone.

Training ran on UQ GPU resources, including **NVIDIA A100** and **NVIDIA L4** devices. I kept the model weights out of the repository; the saved training configurations and aggregate results are in [`run_logs/`](run_logs/).

## 4. Results on unseen patients

These are results on the **revised, subject-disjoint test set**: **202 patients / 9,000 slices**, with the same held-out images for both models.

| Test metric | ConvNeXt ensemble | MatchedCNN ensemble |
|---|---:|---:|
| **Slice accuracy** | 76.19% | **85.16%** |
| **AUROC (AD positive)** | 0.840 | **0.929** |
| AD precision | 0.766 | **0.870** |
| AD recall | 74.8% | **82.4%** |
| AD F1 | 0.757 | **0.846** |
| CN recall | 77.6% | **87.9%** |
| Macro-F1 | 0.762 | **0.851** |
| Expected calibration error (ECE) | 0.076 | **0.047** |
| Brier score | 0.171 | **0.109** |
| Incorrect slices predicted with confidence ≥ 0.9 | 561 | **65** |
| Parameters per model | 1.90M | 1.83M |
| GPU forward time per slice, 3-model ensemble (A100) | **0.71 ms** | 1.14 ms |

![ConvNeXt confusion matrix on revised test split](figures/adni_v2_convnext_test_confusion.png)
![Matched CNN confusion matrix on revised test split](figures/adni_v2_matched_test_confusion.png)

![ConvNeXt ROC curve on revised test split](figures/adni_v2_convnext_roc.png)
![Matched CNN ROC curve on revised test split](figures/adni_v2_matched_roc.png)

### What the comparison means

I initially expected ConvNeXt's more modern design to help on MRI classification, but that was not what the matched experiment showed. With a similar number of parameters, the plain CNN was **8.97 percentage points more accurate**, achieved higher AUROC, and made substantially fewer high-confidence errors on these test slices.

This does **not** demonstrate that plain CNNs are universally better for medical imaging. It shows that in this particular setup—a small number of training subjects, 2D/2.5D input, from-scratch training and a shared training recipe—the simpler architecture was the stronger candidate. ConvNeXt was faster and used less GPU memory during inference, so the architectures still offer different speed/accuracy trade-offs.

The result also makes an important distinction: **a model that performs well on a slice-level dataset is not automatically validated for patient diagnosis**. The data have acquisition-year and label correlations, and external clinical validation was not performed.

## 5. Can the confidence scores be trusted?

Accuracy alone cannot tell us whether the model knows when it is likely to be wrong. I evaluated reliability diagrams, ECE, Brier score, and the accuracy of predictions at different confidence thresholds.

On the revised split, ConvNeXt produced **561 incorrect test slices with confidence ≥ 0.9**, compared with **65 for MatchedCNN**. The matched CNN also had lower ECE and Brier score overall.

![ConvNeXt reliability diagram](figures/adni_v2_convnext_reliability.png)
![Matched CNN reliability diagram](figures/adni_v2_matched_reliability.png)

### A confidence-based referral experiment

I tested a simple reject option: **automatically accept a prediction only when its confidence exceeds a threshold; otherwise refer it for human review**. For each model, the confidence cut-off was selected using validation data to target **90% accuracy among accepted slices**, then applied unchanged to test data.

| Revised test split | ConvNeXt | MatchedCNN |
|---|---:|---:|
| Automatically accepted slices (coverage) | 57.5% | 75.1% |
| Accuracy among accepted test slices | 86.6% | **92.3%** |
| AD slices missed and *not* referred | 370 / 4,460 (8.3%) | 320 / 4,460 (7.2%) |

MatchedCNN's validation-chosen threshold transferred better to the revised test set. Even so, **320 AD slices were missed without being referred**. This is why the experiment should be understood as an analysis of model behaviour, not as a safe patient-triage policy.

## 6. Investigating failure cases

I analysed both **false negatives** (AD predicted as CN) and **false positives** (CN predicted as AD). Rather than selecting only visually interesting examples, I examined the most confident errors and errors closer to the median confidence among incorrect scans.

The [`failure_autopsy.py`](failure_autopsy.py) workflow groups predictions by MRI scan, counts how many of its 20 slices are misclassified, checks the subject's other visits in the available metadata, and generates Grad-CAM overlays for selected images. This helped answer several concrete questions:

- **Are errors confined to a few difficult slices?** No. In the eight analysed error cases, **14–20 of 20 slices** were misclassified, suggesting a scan-wide issue rather than isolated slice-boundary effects.
- **Are false alarms caused by diagnosis changes across visits?** The reviewed subjects' other available visits carried the same labels; a recorded label change did not explain those cases.
- **Do scan date and acquisition conditions matter?** Diagnosis and scan year are correlated in the available test data. AD recall varied substantially by year. This suggests potential acquisition-related shortcuts, but the analyses do not isolate a causal mechanism.
- **What does Grad-CAM suggest?** Some corrected-split CN predictions placed attention on image background or corners rather than mainly on brain tissue. Since the map comes from a coarse **7 × 7 feature grid**, it is a clue to investigate, not proof of the network's reasoning.

I also performed a simple **brightness-sensitivity experiment** on validation slices. Changing intensity by 10% altered the predicted class for approximately **6–9%** of the sampled slices. That supports further work on intensity normalisation and scanner/protocol effects, without proving that brightness caused the observed test errors.

### Limits of the interpretation

The analysis includes a small set of selected failure scans, and the patient groups differ in label prevalence and acquisition year. These are observations about the evaluated data—not a clinical analysis, a causal study, or evidence of generalisation to other hospitals.

## 7. Compute and reproducibility

The project was designed to be inspectable and repeatable: model selection comes from validation, configurations are saved with checkpoints, and aggregate evaluation logs are archived. The recorded protocol for the revised split is in [`run_logs/adni_v2/PROTOCOL.md`](run_logs/adni_v2/PROTOCOL.md).

### Software environment

The original experiments used **Python 3.10.21**, **PyTorch 2.0.1**, **torchvision 0.15.2**, **NumPy 1.26.4**, **Pillow 12.3.0**, and **matplotlib 3.10.9**. Exact packages are recorded in [`requirements.txt`](requirements.txt). GPU Lab and Rangpur had compatible CUDA-specific PyTorch builds.

To prepare an environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Data are not included in this repository.** To reproduce the experiments, you need authorised access to the preprocessed ADNI images and the associated metadata. Set their locations using the environment variables expected by the scripts:

```bash
export ADNI_DATA_ROOT=/path/to/ADNI_v2/AD_NC
export ADNI_METADATA_PATH=/path/to/ADNI_v2/meta_data_with_label.json

# Inspect split counts and subject-overlap checks before training
python dataset.py official
```

### Train a ConvNeXt model

```bash
python -u train.py --model convnext --split-mode official --input-mode context3 \
  --epochs 30 --batch-size 8 --learning-rate 0.0003 \
  --optimizer adamw --weight-decay 0.03 --augment \
  --scheduler cosine --warmup-epochs 1 --ema-decay 0.999 \
  --label-smoothing 0.1 --num-workers 4 --seed 42 \
  --run-name adni_v2_convnext_s42
```

Repeat with `--seed 43` and `--seed 44` for the three-model ensemble. Run names in the archival logs may differ from this example, but the saved configurations record the actual commands and settings. `train.py` saves checkpoints, configurations, and learning curves locally.

### Train the parameter-matched CNN

```bash
python -u train.py --model cnn_matched --split-mode official --input-mode context3 \
  --epochs 30 --batch-size 8 --learning-rate 0.0003 \
  --optimizer adamw --weight-decay 0.03 --augment \
  --scheduler cosine --warmup-epochs 1 --ema-decay 0.999 \
  --label-smoothing 0.1 --num-workers 4 --seed 42 \
  --run-name adni_v2_cnn_matched_s42
```

For evaluation, supply the trained checkpoints to `predict.py` or `analyze.py`. Test evaluation requires the script's explicit confirmation flag and access to the correct data split:

```bash
python -u predict.py --split validation --num-workers 4 \
  --checkpoint path/to/seed42/best.pth path/to/seed43/best.pth path/to/seed44/best.pth

python -u analyze.py --confirm-final-test --num-workers 4 \
  --output-dir evaluation_results \
  --checkpoint path/to/seed42/best.pth path/to/seed43/best.pth path/to/seed44/best.pth
```

**Do not use the test set to choose hyperparameters or calibrate thresholds.** The results reported above are from archived experiments; newer exploratory work, if added, should be labelled separately rather than presented as a new untouched test evaluation.

### Repository guide

| Path | Purpose |
|---|---|
| [`modules.py`](modules.py) | ConvNeXt model, LayerNorm, residual blocks and stochastic depth |
| [`baseline.py`](baseline.py) | Small CNN and matched-parameter CNN; model parameter counts |
| [`dataset.py`](dataset.py) | MRI loading, metadata mapping, preprocessing and subject-level split assertions |
| [`train.py`](train.py) | Training, validation, checkpoints and experiment configuration |
| [`predict.py`](predict.py) | Saved-model inference and slice/scan/subject metrics |
| [`analyze.py`](analyze.py) | Metrics, confidence calibration, rejection policy, subgroup analysis and plots |
| [`failure_autopsy.py`](failure_autopsy.py) | Selected error cases, visit consistency checks and Grad-CAM |
| [`diagnose_development.py`](diagnose_development.py) | Patient-overlap and development-data audit |
| [`show_examples.py`](show_examples.py) | MRI input/output illustration (only where image-sharing permission allows) |
| [`run_logs/`](run_logs/) | Experiment settings, training histories and aggregate evaluation results |
| [`run_logs/adni_v2/`](run_logs/adni_v2/) | Revised-split protocol, six model runs and evaluation logs |
| [`figures/`](figures/) | Confusion matrices, ROC, reliability and other visualisations |
| `test_*.py` | Synthetic-data unit tests and analysis helpers |

Large model weights, ADNI image files, identifiable scan IDs and local GPU job outputs are intentionally excluded. Before publishing a public version, review the folder for **MRI-derived image panels and Grad-CAM overlays**, which may be subject to ADNI data-use permissions even if patient names are absent.

## 8. What I learned and where this can go next

The most useful part of this work was discovering how easily a model evaluation can look convincing for the wrong reasons. When multiple scans from one person appear across different dataset partitions, a model may benefit from familiar patient-specific appearance. But the gap I measured was also entangled with label imbalance and acquisition-year differences. Fixing the split is necessary; it is not enough to guarantee a realistic estimate of clinical performance.

The model comparison made a second point: **the strongest architecture depends on the data and the evaluation setup**. In this experiment, the simpler matched CNN was more accurate and better calibrated than ConvNeXt, while ConvNeXt offered lower inference cost. Neither model was reliable enough to justify autonomous clinical decisions.

The next investigations I would prioritise are a test set balanced by acquisition year and site, per-scan intensity harmonisation, more thorough subject-level analysis, external validation, and calibration using data from the intended deployment setting. Background masking or skull-stripped inputs would also help test whether image-background cues are affecting predictions.

## Project background and acknowledgement

I developed this implementation and ran the experiments as an individual project at **The University of Queensland** in 2026, using a preprocessed copy of ADNI data made available through the university's computing environment. I raised the patient/scan identity issue with the team managing the dataset, and the revised subject-disjoint split was provided by that team. This repository is an independently presented portfolio version of the work, not a peer-reviewed publication or clinically validated system.

**AI assistance and verification.** I used ChatGPT, OpenAI Codex and Claude Code for debugging, code review, analysis-script extensions, tests, and editing documentation. I implemented the initial ConvNeXt architecture and data loader, decided on and ran the experiments, reviewed the resulting metrics, and verified claims against saved logs. Suggested code and interpretations were checked rather than accepted without testing. Additional detail about the experimental records is available in [`run_logs/`](run_logs/).

## References

1. Liu, Z., et al. **A ConvNet for the 2020s.** *CVPR*, 2022. [Paper](https://arxiv.org/abs/2201.03545).
2. Huang, G., et al. **Deep Networks with Stochastic Depth.** *ECCV*, 2016. [Paper](https://arxiv.org/abs/1603.09382).
3. Guo, C., et al. **On Calibration of Modern Neural Networks.** *ICML*, 2017. [Paper](https://arxiv.org/abs/1706.04599).
4. Alzheimer's Disease Neuroimaging Initiative (ADNI). [ADNI website](https://adni.loni.usc.edu/).
