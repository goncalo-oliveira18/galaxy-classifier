# Galaxy classifier: AN2DL 2026–27 challenge

Team **Bacalhau**'s solution to the image classification challenge of the *Artificial Neural Networks and Deep Learning* course, Politecnico di Milano, 2026–27.

The task was to classify 256 × 256 galaxy images into 10 classes (named after pasta shapes), scored by weighted F1. The challenge warned that the training archive could not be fully trusted and that the test images might look different. Most of our work went into finding out **how** they differed, measuring it, and building a pipeline around those measurements.

| | Weighted F1 |
| --- | --- |
| Public leaderboard | 0.8674 |
| **Private leaderboard** | **0.8720** |

Challenge grade: **6/6**.

**[Read the report (PDF)](report.pdf)**

## The classes

| Label | Class | What it looks like | Training images |
| :-: | --- | --- | --: |
| 0 | Spaghetti alla rinfusa | tangled mess (disturbed galaxy) | 213 |
| 1 | Gemelli | two galaxies, too close | 345 |
| 2 | Gnocchi | round, smooth | 744 |
| 3 | Ravioli | round-ish, in between | 685 |
| 4 | Penne | smooth, cigar-shaped | 83 |
| 5 | Fusilli con la sbarra | spiral with a bar | 584 |
| 6 | Fusilli stretti | tightly wound spiral | 565 |
| 7 | Riccioli | loose spiral | 477 |
| 8 | Linguine | thin, flat, seen from the side | 276 |
| 9 | Lasagna | side view with a central bump | 356 |

4,328 labelled training images and 14,736 unlabelled test images (256 × 256 RGB). Counts are as given, before cleaning.

## What we found in the data

All of this is measured in [`notebooks/01_data.ipynb`](notebooks/01_data.ipynb).

| Problem | How we found and measured it | What we did |
| --- | --- | --- |
| **Pasted alien stickers**: 332 training images (7.7%), none in test | ImageNet ResNet-18 embeddings (no training), cosine similarity to the mean of 6 hand-picked examples; flagged ≥ 0.69 vs clean ≤ 0.24 | removed them |
| **Swapped colour channels**: 34.8% of test images | a self-supervised channel-order classifier (EfficientNet-B0, 99.6% on held-out images) run on the test set | simulated in training at the measured rate |
| **Blur**: 31.5% of test is less sharp than 98% of training images | sharpness = variance of the Laplacian; blur strength calibrated by matching sharpness (σ 0.65–0.85 px) | simulated in training at the measured rate |
| **Grainy copies with swapped labels**: 1,003 training images with a bright, noisy sky, almost all in classes 2, 3, 5, 6 | Gaussian mixture on sky level and noise; then **star maps** (field stars stay in place when an image is degraded) matched by normalised correlation, with a clean-vs-clean control | 973 matched a clean original; **972 carried the neighbouring class** (chance: 12.2%). Relabelled to the original's class |
| **A sky shortcut**: the grainy sky alone predicts the class above chance (F1 0.259 vs 0.125) | a background-swap test: a CNN called 70.5% of other-class galaxies with a grainy sky "class 2/3/5/6" | confirmed, and understood why it doesn't matter on test |

**The grainy copies.** A degraded copy is the same patch of sky with brightness and noise added: the galaxy becomes hard to compare, but the field stars stay where they were. Each pair below is a grainy image (left) and its best clean match (right). The labels differ, always by one neighbouring class:

![Grainy images next to their clean originals, with different labels](docs/img/twins_examples.png)

To know which similarities are real matches, we compared clean images with their most similar *other* clean image (blue: pairs known to be different). They almost never pass 0.75; the grainy images (red) almost always do:

![Star-map similarity: clean-vs-clean control against grainy-vs-clean matches](docs/img/twins_control.png)

## The pipeline

1. **Baseline** (course lab, EfficientNet-B0, after fixing training length and learning rate): 0.774 validation but only 0.673 on the leaderboard. The gap is what sent us to the data.
2. **Damage augmentation** at the measured rates, 224 px: leaderboard 0.793.
3. **ConvNeXt-Tiny** (+0.023 LB, much more robust to blur and swaps), **ImageNet-22k weights at 384 px** (+0.022).
4. **AdamW + warm-up + cosine decay**, which fixed noisy, "lucky" best epochs (+0.033 on our validation plateau).
5. **Pseudo-labelling**: an average of four models labels the test images where it is ≥ 95% correct on a clean validation set (11,731 images). The students beat the teacher (0.8706 vs 0.8552); compared with the same recipe without pseudo-labels, they gain more on test-like damaged images than on clean ones.
6. **Round 2** with ConvNeXt-Small students for diversity. Final submission: ½ six ConvNeXt-Tiny students + ½ three ConvNeXt-Small students, with 8-view test-time augmentation.

```mermaid
flowchart TD
    L["Labelled training set<br/>4,328 images"] --> A["Data audit<br/>332 aliens removed · 973 labels corrected"]
    T["Test set<br/>14,736 unlabelled images"]
    A --> B["Teacher<br/>average of 4 ConvNeXt-Tiny models"]
    subgraph R1["Round 1"]
        B -->|"keep if confidence ≥ 0.73"| P1["11,731 pseudo-labels"]
        P1 --> S["4 ConvNeXt-Tiny students<br/>3,196 labelled + pseudo-labels"]
        P1 --> FD["2 ConvNeXt-Tiny students<br/>all 3,996 labelled + pseudo-labels"]
    end
    T -.-> P1
    subgraph R2["Round 2"]
        S -->|"as new teacher, keep if ≥ 0.86"| P2["12,296 pseudo-labels"]
        P2 --> SM["3 ConvNeXt-Small students"]
    end
    T -.-> P2
    S --> E["Final ensemble<br/>½ × six Tiny + ½ × three Small<br/>8-view test-time augmentation"]
    FD --> E
    SM --> E
    E --> R["Private weighted F1 0.8720"]
```

**What the model sees in training.** Each row is one training image (left) and random versions of it: flips and rotations plus the measured test damage (swapped channels, blur, the occasional block) in the *standard* columns, and TrivialAugment on top in the last three (used in two of the four teacher models). The dataset doesn't grow; every epoch shows the model a different version of each image.

![Training images with random augmentations: rotations, flips, channel swaps, blur, TrivialAugment](docs/img/augmentation.jpg)

### Step by step

| Step | Change | Public LB | Private LB |
| --- | --- | :-: | :-: |
| 1 | Course lab baseline (EfficientNet-B0, 128 px) | 0.5715 | – |
| 2 | Longer training, learning rate 1e-4 (validation 0.774: the gap that sent us to the data) | 0.6732 | – |
| 3 | Test damage simulated in training (guessed rates) | 0.7251 | – |
| 4 | 224 px | 0.7846 | – |
| 5 | Measured damage rates + label smoothing | 0.7928 | – |
| 6 | ConvNeXt-Tiny (ImageNet-1k) | 0.8158 | – |
| 7 | ImageNet-22k weights, 384 px | 0.8297 | – |
| 8 | AdamW + warm-up + cosine decay | 0.8474 | – |
| 9 | Pseudo-labelling, four ConvNeXt-Tiny students | 0.8660 | 0.8674 |
| 10 | + two students trained on all labelled data | 0.8658 | 0.8699 |
| **11** | **Round 2: + three ConvNeXt-Small students (final)** | **0.8674** | **0.8720** |

Single submissions are noisy (the same recipe in two runs differed by up to 0.009), so we decided on our own validation scores and used the leaderboard as a check. Step 10 is a good example: flat on the public board, but better on the private one.

Every comparison from AdamW on used a **decision rule fixed before the run**, with margins above the measured seed noise. The full reasoning, with every number, is in [`report.pdf`](report.pdf).

## Repository layout

| Path | Contents |
| --- | --- |
| `notebooks/01_data` | data audit: aliens, test damage, sky groups, twins, split |
| `notebooks/02_teacher` | the four teacher models |
| `notebooks/03_student` | pseudo-labels and four ConvNeXt-Tiny students |
| `notebooks/04_full_data` | two students on all labelled data; average of six |
| `notebooks/05_round2` | second round, ConvNeXt-Small students; final submission |
| `experiments/E01`–`E07` | the earlier runs the report cites; each opens with what it tested, the result and the decision |
| `report.pdf` | the 3-page challenge report |

All notebooks are saved **with their outputs**, so they can be read without running them.

## Running it

The notebooks were run on **Kaggle** (one T4 GPU; about 17 GPU-hours in total). They read from `/kaggle/input/...` paths: attach the competition data and the outputs of the previous notebook as Kaggle inputs, then run them in order (01 → 05). Set `QUICK_TEST = True` in the first code cell to check inputs and code on a few small images before spending GPU time.

The competition data is **not included**. It was available to course participants on the [Kaggle competition page](https://www.kaggle.com/competitions/an2dl2627) (a private competition).

```
pip install -r requirements.txt
```

## What we would do differently

Looking back, and comparing with the top of the leaderboard:

- **Larger pretrained backbones** (above ConvNeXt-Small), which most top teams used. As a team of two (most teams had four) we had two Kaggle GPU quotas, and a single ConvNeXt-Small student already took about 92 minutes on a T4, so larger models did not fit our compute budget.
- **More pseudo-labelling rounds**, possibly with soft labels.
- **Restore the channel order at test time.** We chose robustness instead; our detector (99.6%) could have undone the swaps.
- **A split that keeps each original with its grainy copies**, so validation is not slightly optimistic.
- **Measure the remaining test shifts** (brightness and gamma) that we did not quantify.

## Team

Pedro Gonçalo Mendes and Guilherme Roque Ferreira (team Bacalhau).

## Data and licences

- **Code** (all notebook source code): [MIT](LICENSE).
- **Data**: the competition data is provided by the AN2DL course (AIRLab, Politecnico di Milano) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The **notebook outputs** (figures and example images) are derived from that data and modified by us (damage, crops, star maps, plots); they are shared under the same licence, **CC BY-NC-SA 4.0**, for non-commercial use with attribution.
- No external data was used. Pretrained weights: ConvNeXt from [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0), ResNet-18 and EfficientNet-B0 from [torchvision](https://github.com/pytorch/vision) (BSD-3-Clause).
- AI use: as declared in the report (Appendix B), we used Claude (Anthropic) for coding assistance, debugging and refining the text.
