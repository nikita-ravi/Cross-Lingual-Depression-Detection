<p align="center">
  <h1 align="center">🧠 Cross-Lingual Transfer Learning for Mental Health Detection</h1>
  <p align="center">
    <em>Investigating knowledge transfer from English to Arabic &amp; Russian for depression detection using transformer-based models</em>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.3-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/HuggingFace-Transformers-ffd21e?logo=huggingface&logoColor=black" alt="Transformers">
    <img src="https://img.shields.io/badge/RoBERTa-base-green" alt="RoBERTa">
    <img src="https://img.shields.io/badge/GPU-NVIDIA%20L4%20%2F%20T4-76b900?logo=nvidia&logoColor=white" alt="GPU">
  </p>
</p>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Research Motivation](#-research-motivation)
- [Architecture](#-architecture)
- [Datasets](#-datasets)
- [Methodology](#-methodology)
- [Experiments & Results](#-experiments--results)
- [Key Findings](#-key-findings)
- [Tech Stack](#-tech-stack)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Documentation](#-documentation)
- [Author](#-author)
- [Acknowledgments](#-acknowledgments)

---

## Overview

This research addresses a critical gap in global mental health: **the scarcity of multilingual screening tools** for depression detection. While English-language NLP models for mental health have seen significant progress, billions of people communicate primarily in other languages — many of which are low-resource in terms of annotated mental health data.

I investigate whether knowledge learned from **large English mental health corpora** can be effectively transferred to detect depression in **Arabic** and **Russian** social media text using transformer-based models (RoBERTa). The experiments compare two transfer strategies — **fine-tuning** (E1) and **prompting** (E2) — against baselines trained without English pre-training.

---

## 🎯 Research Motivation

<table>
<tr>
<td width="60%">

**Why this matters:**

- **280M+ people** worldwide suffer from depression (WHO, 2023)
- Most NLP mental health tools are **English-only**, leaving non-English speakers underserved
- Arabic mental health expression involves **cultural stigma** and **unique linguistic patterns** that differ significantly from English
- Social media provides a **scalable, real-time** data source for mental health surveillance
- Cross-lingual transfer learning could **democratize** mental health screening across languages

</td>
<td width="40%">

**Research Questions:**

1. Can English depression-detection knowledge transfer to Arabic via fine-tuning?
2. How does prompting compare to fine-tuning for cross-lingual transfer?
3. What role do cultural and linguistic factors play in transfer learning effectiveness?

</td>
</tr>
</table>

---

## 🏗 Architecture

<p align="center">
  <img src="docs/images/architecture_diagram.png" alt="System Architecture" width="800">
</p>
<p align="center"><em>Figure 1: End-to-end architecture — from multilingual data ingestion through model training to evaluation</em></p>

---

## 📊 Datasets

| Dataset | Language | Source | Size | Classes | Usage |
|---------|----------|--------|------|---------|-------|
| **English Depression Corpus** | English | Reddit (r/depression, r/SuicideWatch) | 40,000 posts | Depression / Control | Pre-training via fine-tuning |
| **Arabic Depression Dataset** | Arabic | Social media (curated) | 42,170 posts (balanced to 40K) | Depression / Control | Target evaluation (E1) |
| **Russian Mental Health Dataset** | Russian | Social media (curated) | — | Depression / Control | Target evaluation (E2) |

**Preprocessing Pipeline:**
- Filtered for binary classification (depression vs. control)
- Class-balanced sampling (20,000 per class for Arabic)
- Combined `title` + `selftext` fields into unified text input
- Handled missing values (`NaN` → empty string)
- 80/20 train/validation split with `random_state=42` for reproducibility

---

## 🔬 Methodology

<p align="center">
  <img src="docs/images/methodology_diagram.png" alt="Experimental Methodology" width="800">
</p>
<p align="center"><em>Figure 2: Experimental tracks — E1 (Fine-tuning), E2 (Prompting), and Baseline comparison</em></p>

### Experiment 1 (E1) — Fine-Tuning Transfer

```
English Reddit Corpus → Fine-tune RoBERTa-base → checkpoint-20094
    ↓
Load checkpoint-20094 → Further fine-tune on Arabic Depression Data → Evaluate
```

1. **Stage 1:** I first fine-tuned a RoBERTa-base model on a large English Reddit depression corpus, producing `checkpoint-20094`
2. **Stage 2:** This English-tuned model was loaded and further fine-tuned on the Arabic depression dataset
3. **Evaluation:** Performance measured on Arabic validation set (8,000 samples)

### Experiment 2 (E2) — Prompting Transfer

- Applied prompt-based knowledge transfer from English to Russian
- Leveraged the model's learned English mental health representations through carefully designed prompts
- Evaluated on Russian binary classification task

### Baseline

- RoBERTa-base loaded **without** any English mental health pre-training
- Directly fine-tuned on the Arabic dataset under identical hyperparameters
- Serves as the control to isolate the effect of cross-lingual transfer

### Training Configuration

| Hyperparameter | E1 (Arabic Transfer) | Baseline | masterout (Colab) |
|---------------|---------------------|----------|-------------------|
| **Model** | RoBERTa-base (from checkpoint-20094) | RoBERTa-base (fresh) | RoBERTa-base (from checkpoint-20094) |
| **Epochs** | 1 | 1 | 3 |
| **Train Batch Size** | 96 | 96 | 16 |
| **Eval Batch Size** | 96 | 96 | 64 |
| **Warmup Steps** | 500 | 500 | 500 |
| **Weight Decay** | 0.01 | 0.01 | 0.01 |
| **Max Sequence Length** | 512 | 512 | 512 |
| **Eval Strategy** | Per epoch | Per epoch | Per epoch |
| **GPU** | NVIDIA T4 | NVIDIA T4 | NVIDIA L4 |

---

## 📈 Experiments & Results

<p align="center">
  <img src="docs/images/results_comparison.png" alt="Results Comparison" width="700">
</p>
<p align="center"><em>Figure 3: Performance comparison — Transfer Learning vs. Baseline on Arabic depression detection</em></p>

### English → Arabic Transfer (Fine-Tuning) — Detailed Results

| Metric | Baseline (RoBERTa-base) | Transfer Learning (Fine-tuned) | Δ Change |
|--------|------------------------|-------------------------------|----------|
| **Accuracy** | 0.5059 | **0.5560** | +5.01% ↑ |
| **Precision** | 0.5030 | **0.5507** | +4.77% ↑ |
| **Recall** | **0.9267** | 0.6047 | -32.20% ↓ |
| **F1 Score** | **0.6521** | 0.5764 | -7.57% ↓ |

### Training Dynamics

| Model | Training Loss | Validation Loss | Training Time |
|-------|--------------|-----------------|---------------|
| Transfer (E1) | 0.6868 | 0.6826 | ~2 min (84 steps) |
| Baseline | 0.6936 | 0.6928 | ~2 min (84 steps) |

> The transfer model achieves lower loss values, suggesting the English pre-training provides a better starting point for optimization.

---

## 💡 Key Findings

### 1. Transfer Learning Improves Precision at the Cost of Recall

The English-fine-tuned model becomes more **selective** (higher precision, higher accuracy) but less **sensitive** (lower recall). This indicates the model has learned a narrower definition of depression from English data that doesn't fully generalize to Arabic expressions.

### 2. Cultural Context Matters Significantly

Arabic mental health expression differs from English due to:
- **Stigma:** Mental health discussion is more indirect and metaphorical in Arabic culture
- **Linguistic patterns:** Arabic uses unique morphological structures and dialectal variations
- **Expression style:** Depression may be communicated through somatic complaints rather than emotional vocabulary

### 3. F1 Score Remains in Similar Range

Despite the precision/recall trade-off, the overall F1 scores are comparable (~0.58 vs ~0.65), suggesting that transfer learning **redistributes** rather than loses knowledge.

### 4. Russian Transfer Benefits from Prompting

The prompting approach (E2) showed better cross-lingual transfer for English → Russian, possibly because Russian shares more structural similarities with English (both use Latin-derived scripts for NLP model training) compared to Arabic's right-to-left script and unique morphology.

---

## 🛠 Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.12 |
| **Deep Learning** | PyTorch 2.3, HuggingFace Transformers 4.57 |
| **Model** | RoBERTa-base (125M parameters) |
| **Training** | HuggingFace Trainer API, W&B (Weights & Biases) logging |
| **Data** | Pandas, scikit-learn |
| **Evaluation** | scikit-learn (accuracy, precision, recall, F1) |
| **Compute** | NVIDIA L4 GPU (Google Colab), NVIDIA T4 GPU (local) |
| **Environment** | Google Colab Pro, Local GPU Server |

---

## 📁 Repository Structure

```
Cross-Lingual-Depression-Detection/
│
├── README.md                        # This file
├── WRITEUP.md                       # Detailed research writeup & analysis
│
├── NLP4Health_Local.ipynb           # Main experiment notebook (local GPU)
│   ├── E1: Fine-tuning transfer (English → Arabic)
│   ├── Baseline: RoBERTa-base direct training
│   └── Evaluation & metrics comparison
│
├── masterout.ipynb                  # Colab experiment notebook (L4 GPU)
│   ├── Google Drive model loading
│   ├── Extended training (3 epochs)
│   └── Training progress tracking
│
├── docs/
│   └── images/
│       ├── architecture_diagram.png  # System architecture visualization
│       ├── methodology_diagram.png   # Experimental methodology flowchart
│       └── results_comparison.png    # Performance comparison chart
│
└── config.txt                       # Configuration file
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install transformers[torch] pandas scikit-learn
```

### Running the Experiments

**Option 1: Google Colab (Recommended)**
1. Open `masterout.ipynb` in Google Colab
2. Mount Google Drive with model checkpoints
3. Run all cells sequentially

**Option 2: Local GPU**
1. Ensure CUDA-compatible GPU is available
2. Place model checkpoint at the configured path
3. Open and run `NLP4Health_Local.ipynb`

### Model Checkpoint

The pre-trained model checkpoint (`checkpoint-20094`) fine-tuned on English Reddit depression data is available via [Google Drive](https://drive.google.com/file/d/1KUVHGOP6vEaYAt9usv-BDLccSeP6lCHW/view?usp=share_link) (access restricted to authorized users).

---

## 📖 Documentation

For a comprehensive writeup covering the full research methodology, experimental details, analysis, and discussion, see:

📄 **[WRITEUP.md](./WRITEUP.md)** — Full Research Report & Technical Analysis

---

## � Author

**Nikita Ravi**  
M.S. Data Analytics, The George Washington University  
📧 nikitar@gwu.edu

---

## 🙏 Acknowledgments

- **HuggingFace** — Transformers library and Trainer API
- **Reddit** — Source of English mental health corpora
- **Arabic Mental Health Dataset** — Curated social media depression data
- **Google Colab** — GPU compute resources (L4, T4)

---

<p align="center">
  <strong>⭐ If you find this research useful, please consider starring the repository!</strong>
</p>
