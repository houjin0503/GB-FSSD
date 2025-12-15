# Snow Depth Synthetic Data & Estimation Framework

This repository contains code and data related to Uncertainty-Aware Few-Shot Snow Depth Estimation in Complex Terrains via Generative-Bayesian Deep Learning. i.e., the proposed **GB-FSSD** framework. It includes multiple generative strategies, evaluation scripts, and visualization tools.

---

## 1. Synthetic Data Generation

The repository includes three main generative methods for producing synthetic snow depth time series:

| Script | Description |
|--------|-------------|
| `cWGAN-GP_AUG.py` | Conditional Wasserstein GAN with Gradient Penalty (cWGAN-GP) for generating synthetic samples conditioned on real data. |
| `WGAN-GP_AUG.py` | Original WGAN-GP for unconditional synthetic data generation. |
| `MixUp_AUG.py` | MixUp-based data augmentation strategy for generating synthetic samples by mixing real samples. |

---

## 2. Snow Depth Estimation

The repository includes Bayesian SD estimation models based on biGRU for both enhanced and original datasets:

| Script | Description |
|--------|-------------|
| `SD_BiGRU_Bayes_AUG.py` | Bayesian SD estimation using **augmented synthetic samples** to improve model generalization and uncertainty estimation. |
| `SD_BiGRU_Bayes_Ori.py` | Bayesian SD estimation using **original real samples** without augmentation. |

---

## 3. Evaluation and Visualization Scripts

The repository includes several scripts for evaluating and visualizing the synthetic and real data:

| Script | Description |
|--------|-------------|
| `MMD_sub.py` | Computes **Maximum Mean Discrepancy (MMD)** between real and synthetic samples per variable. |
| `tsne_sub.py` | Generates **t-SNE projections** for real and synthetic samples to visualize distribution similarity. |
| `Entropy_compare.py` | Performs **Shannon entropy analysis** comparing real and synthetic samples. |
| `SD_timeseries_range.py` | Plots **time series range and mean** for real and synthetic samples for visual comparison. |

---

## 4. Usage

1. **Synthetic Data Generation:**  
   Run the corresponding script (`cWGAN-GP_AUG.py`, `WGAN-GP_AUG.py`, or `MixUp_AUG.py`) to generate synthetic snow depth samples.

2. **Snow Depth Estimation:**  
   Run `SD_BiGRU_Bayes_AUG.py` for Bayesian SD estimation based on augmented samples, or `SD_BiGRU_Bayes_Ori.py` for estimation based on original real samples. 

3. **Evaluation:**  
   - Use `MMD_sub.py` to compute similarity metrics.  
   - Use `tsne_sub.py` to visualize high-dimensional data via t-SNE.  
   - Use `Entropy_compare.py` to compare information entropy of real vs. synthetic data.  
   - Use `SD_timeseries_range.py` to visualize the range and mean of snow depth time series.

---

## 5. Directory Structure
├─ cWGAN-GP_AUG.py
├─ WGAN-GP_AUG.py
├─ MixUp_AUG.py
├─ MMD_sub.py
├─ tsne_sub.py
├─ Entropy_compare.py
└─ SD_timeseries_range.py


---

## 6. Requirements

- Python ≥ 3.8  
- `numpy`, `h5py`, `matplotlib`, `scipy`, `sklearn`, `seaborn`, `torch` (if using GB-FSSD)  

---

## 7. Reference

This repository supports experiments for Uncertainty-Aware Few-Shot Snow Depth Estimation in Complex Terrains via Generative-Bayesian Deep Learning
