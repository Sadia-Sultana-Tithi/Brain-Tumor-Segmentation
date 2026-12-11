# Brain Tumour Segmentation on Multimodal MRI (BraTS)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sadia-Sultana-Tithi/Brain-Tumor-Segmentation/blob/main/brain_tumor_segmentation.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-ee4c2c) ![Data](https://img.shields.io/badge/data-BraTS%202021-green)

Gliomas are the most common primary malignant brain tumours. Outlining a glioma and its sub-regions on MRI is necessary for surgical planning, radiotherapy and monitoring response to treatment, but doing it by hand is slow and varies between experts. This repository trains a **U-Net that segments gliomas and their sub-regions from four MRI sequences** and reports results with the standard BraTS evaluation.

It has two parts:
1. **[`brain_tumor_segmentation.ipynb`](brain_tumor_segmentation.ipynb)**: a clean, reproducible PyTorch pipeline on **BraTS 2021**. It downloads the data, pre-processes it, trains, evaluates per patient in 3D, and includes figures and discussion. It runs end to end on Colab.
2. **[`paper/`](paper/Jahir_Sultana_2024_brain_tumor_segmentation.pdf)**: our earlier study, *"Brain tumor segmentation using an encoder-decoder fully convolutional network"* (I. Jahir & S. Sultana, North South University, 2024). It compared U-Net, an ensemble of U-Nets with VGG/ResNet/Inception backbones, and LinkNet on BraTS 2020.

---

## Task

Each case has four co-registered, skull-stripped MRI sequences (**T1, T1-CE, T2, FLAIR**, 240 × 240 × 155 voxels at 1 mm³) and an expert label map:

| Label | Tissue |
|---|---|
| 1 | Necrotic / non-enhancing tumour core (NCR) |
| 2 | Peritumoural oedema (ED) |
| 3 | GD-enhancing tumour (ET), label 4 in the raw files |

Following the BraTS challenge, results are reported for three nested regions: **Whole Tumour (WT = 1+2+3)**, **Tumour Core (TC = 1+3)** and **Enhancing Tumour (ET = 3)**.

![Example case](figures/example_case.png)

## Method

| Step | Choice |
|---|---|
| Data | BraTS 2021 training cases from the Hugging Face mirror [`rocky93/BraTS_segmentation`](https://huggingface.co/datasets/rocky93/BraTS_segmentation). 60 patients on CPU, 150 on GPU (configurable) |
| Split | **by patient** 70 / 15 / 15 % (train 42 / val 9 / test 9), seed 42. No slice from a test patient is ever seen in training |
| Pre-processing | per-sequence z-score inside the brain mask; crop to the central 192 × 192; resize to 128 × 128; all tumour slices plus one third of tumour-free brain slices for training |
| Model | 2D U-Net, 4 input channels and 4 output classes (1.9 M parameters on CPU, wider on GPU) |
| Loss | cross-entropy + soft Dice, to handle severe class imbalance (tumour is about 3 % of voxels) |
| Training | AdamW with a OneCycle LR schedule and flip/rotation augmentation; the checkpoint with the best mean validation Dice is kept |
| Evaluation | slices are stacked back into **3D volumes**, then Dice and IoU are computed **per patient** for WT, TC and ET |

## Results

Test set: 9 unseen patients. CPU run, 60 cases, 10 epochs.

| Region | Dice (mean ± sd) | Dice (median) | IoU (mean) |
|---|---|---|---|
| Whole tumour (WT) | **0.909** ± 0.058 | 0.921 | 0.837 |
| Tumour core (TC) | **0.820** ± 0.289 | 0.913 | 0.756 |
| Enhancing tumour (ET) | **0.846** ± 0.059 | 0.821 | 0.737 |

<p align="center"><img src="figures/test_dice.png" width="75%"></p>

**Best, median and worst test patient** (yellow necrotic core, green oedema, red enhancing tumour):

![Qualitative results](figures/qualitative_best_median_worst.png)

Training converged within about 7 epochs:

![Training curves](figures/training_curves.png)

## Discussion

- **Whole tumour is the easiest region.** Even a small 2D U-Net trained on 42 patients reaches Dice > 0.9. Oedema is bright on FLAIR, so the outer boundary of the lesion has strong contrast.
- **Tumour core is the least reliable region.** Eight of the nine test patients have TC Dice between 0.86 and 0.95, but one patient scores about 0.05. This single failure explains the gap between the TC mean (0.82) and median (0.91). Core tissue is the rarest class (0.3 % of training voxels) and the most varied in appearance, so one miss is costly.
- **Enhancing tumour** is consistent across patients (sd 0.06). Most of its error is along the thin enhancing rim, where a shift of one voxel at 128 × 128 changes the overlap substantially.
- The weakest whole-tumour case (Dice 0.76) has a large fluid-like cavity next to the tumour, and the model under-segments the FLAIR-bright rim around it.

### Comparison with our 2024 study

The [paper](paper/Jahir_Sultana_2024_brain_tumor_segmentation.pdf) trained on BraTS 2020 and reported **IoU** for the tumour classes of **58 % (U-Net), 61 % (VGG/ResNet/Inception ensemble) and 56 % (LinkNet)**, with pixel accuracy of about 97 %. The two studies are not directly comparable, because they use a different dataset version, split, resolution and IoU definition. Two lessons from that study shaped this pipeline:
- **Pixel accuracy is not informative here.** More than 97 % of voxels are background, so a model that predicts "no tumour" everywhere already scores about 97 %. This notebook therefore reports only overlap metrics (Dice and IoU) per BraTS region and per patient.
- **The split must be made by patient.** Splitting slices at random puts neighbouring slices of the same tumour in both train and test, which inflates the scores.

## Limitations

- This is a small CPU experiment: 60 of 1,251 BraTS 2021 cases, 10 epochs, and 9 test patients, so the confidence intervals are wide.
- 2D slices at 128 × 128 lose 3D context and fine boundary detail. 3D models such as nnU-Net, trained on full-resolution data, are the reference standard.
- There is no post-processing, test-time augmentation or ensembling, and no external validation on data from a different scanner or institution.
- This is a research and portfolio project. It is not a medical device.

## How to run

**Colab (recommended):** click the badge, choose *Runtime → Change runtime type → T4 GPU*, then *Run all*. With a GPU the notebook uses 150 patients, 30 epochs and a wider U-Net automatically.

**Locally:**
```bash
git clone https://github.com/Sadia-Sultana-Tithi/Brain-Tumor-Segmentation.git
cd Brain-Tumor-Segmentation
pip install -r requirements.txt
jupyter notebook brain_tumor_segmentation.ipynb
```
Set `QUICK_RUN = True` for a 2-minute smoke test. `N_CASES` controls how many patients are downloaded (about 10 MB each).

## Repository structure

```
brain_tumor_segmentation.ipynb   main notebook (executed, with outputs)
figures/                         figures used in this README
paper/                           2024 study (Jahir & Sultana, North South University)
archive/                         an unrelated earlier notebook (ISIC skin-lesion classification), kept for reference
requirements.txt
```

## Data and references

- BraTS 2021: U. Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification*, arXiv:2107.02314 (2021). Also B. H. Menze et al., IEEE TMI 34(10), 2015, and S. Bakas et al., Sci. Data 4, 170117 (2017). Please follow the BraTS data-use terms and cite these papers when using the data.
- O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- F. Isensee et al., *nnU-Net*, Nature Methods 18, 2021.
- I. Jahir, S. Sultana, *Brain tumor segmentation using an encoder-decoder fully convolutional network*, North South University, 2024.
