<p align="center">
  <img src="assets/mtdr.svg" width="100%" alt="MTDR — Mean Teacher-guided Difference Refinement for Unsupervised Multimodal Change Detection">
</p>

<p align="center">
  <img src="assets/python.svg" height="28" alt="Python">
  <img src="assets/pytorch.svg" height="28" alt="PyTorch">
  <img src="assets/kan.svg" height="28" alt="KAN">
  <img src="assets/mean-teacher.svg" height="28" alt="Mean Teacher">
  <img src="assets/rpca.svg" height="28" alt="RPCA">
</p>

## <img src="assets/method.svg" width="24" alt=""> The Paper



#### [Mean Teacher-guided Difference Refinement for Unsupervised Multimodal Change Detection](https://ieeexplore.ieee.org/document/11865134/)

Published in **IEEE Geoscience and Remote Sensing Letters (IEEE GRSL), 2026**.

This repository provides the PyTorch implementation of **MTDR**.

## Method

MTDR addresses unsupervised multimodal change detection using a perturbation-driven KAN student network, an exponential moving average (EMA) teacher, and robust principal component analysis (RPCA). RPCA-derived superpixel weights refine the teacher's pixel-wise difference scores for pseudo-label generation. No manual change annotations are required for training.

</p align="center">   
<img src="assets/architecture.png" width="100%" alt="MTDR architecture: KAN student, EMA teacher, and RPCA-guided pseudo-label refinement"> 
</p>

## Results

MTDR achieves the highest mean F1 and Kappa scores among the compared methods on all four datasets. The following results are averaged over five independent runs, as reported in Table II of the paper.

| Dataset  |      OA ↑ |   Kappa ↑ |      F1 ↑ |
| :------- | --------: | --------: | --------: |
| Tianhe   |     0.994 | **0.784** | **0.786** |
| Texas    | **0.979** | **0.885** | **0.898** |
| Shuguang | **0.987** | **0.842** | **0.850** |
| River    | **0.983** | **0.731** | **0.740** |

</p align="center">   
<img src="assets/comparison.png" width="100%" alt="Visual comparison of binary change maps across four datasets"> 
</p>

**Visual comparison of binary change maps.** Columns: (a) ACE-Net, (b) AEKAN, (c) CDRL, (d) CFRL, (e) CGSL, (f) GiToF, (g) PRBCD, (h) SDC-GAE, (i) SRF, and (j) MTDR. Rows (top to bottom): Tianhe, Texas, Shuguang, and River. White, black, red, and green indicate true positives (TP), true negatives (TN), false positives (FP), and false negatives (FN), respectively.

## Requirements

- Python 3.8+
- torch>=1.13.1
- numpy>=1.21.5,<2; python_version < "3.12"
- numpy>=1.26; python_version >= "3.12"
- scipy>=1.9.1
- scikit-image>=0.19.2
- Pillow>=9.2.0


## Getting Started

### Clone the repository

```bash
git clone https://github.com/wangdetong-ctrl/MTD.git
cd MTD
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Train

```bash
python main.py
```

The script independently trains MTDR on Tianhe, Texas, Shuguang, and River for **90 epochs each**. Outputs are saved under:

```text
results/
├── tianhe/
│   ├── epochs/
│   └── 01_results_save_scores.txt
├── texas/
│   ├── epochs/
│   └── 01_results_save_scores.txt
├── shuguang/
│   ├── epochs/
│   └── 01_results_save_scores.txt
└── river/
    ├── epochs/
    └── 01_results_save_scores.txt
```

**Note:** Ground-truth labels are used only for evaluation and retrospective identification of the best-scoring epoch, not for training. Single-run results may differ from the five-run averages reported in the paper.

## Citation

If you find our work useful for your research, please consider citing our paper:


## Comparison Methods
The publicly available code repositories for the methods compared in our experiments are listed below:
ACE-Net: [Heterogeneous_CD](https://github.com/llu025/Heterogeneous_CD)

AEKAN: [AEKAN-for-MCD](https://github.com/TongfeiLiu/AEKAN-for-MCD)

CDRL: [CDRL](https://github.com/OMEGARS/CDRL)

CFRL: [CFRL-for-MCD](https://github.com/TongfeiLiu/CFRL-for-MCD)

CGSL: [CGRL-for-MCD](https://github.com/TongfeiLiu/CGSL-for-MCD)

GiToF: [GiToF](https://github.com/yulisun/GiToF)

PRBCD-Net: [PRBCD-Net](https://github.com/lh-rs/PRBCD-Net)

SDC-GAE: [SDCGAE](https://github.com/rshante0426/SDCGAE)

SRF: [SRF](https://github.com/yulisun/SRF)

We thank the authors for making their code publicly available.

## Contact Us

For questions or suggestions, please contact **Detong Wang** at [w2120463905@163.com](mailto\:w2120463905@163.com).
