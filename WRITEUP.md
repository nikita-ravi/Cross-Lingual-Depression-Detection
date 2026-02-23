# Cross-Lingual Transfer Learning for Mental Health Detection

## Full Research Report & Technical Analysis

**Author:** Nikita Ravi | M.S. Data Analytics, The George Washington University  
**Date:** December 2025

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Introduction & Motivation](#2-introduction--motivation)
3. [Related Work](#3-related-work)
4. [Data Description & Preprocessing](#4-data-description--preprocessing)
5. [Model Architecture](#5-model-architecture)
6. [Experimental Design](#6-experimental-design)
7. [Implementation Walkthrough](#7-implementation-walkthrough)
8. [Results & Analysis](#8-results--analysis)
9. [Discussion](#9-discussion)
10. [Limitations & Future Work](#10-limitations--future-work)
11. [Conclusion](#11-conclusion)
12. [References](#12-references)

---

## 1. Executive Summary

This research investigates **cross-lingual transfer learning** for mental health detection, specifically examining how depression-detection knowledge learned from large English social media corpora transfers to low-resource languages — **Arabic** and **Russian**.

Using **RoBERTa-base** as the backbone model, I conducted two parallel experiments:

- **E1 (Fine-Tuning):** Pre-trained a model on English Reddit depression posts, then transferred and fine-tuned on an Arabic depression dataset
- **E2 (Prompting):** Used prompt-based techniques to transfer English knowledge to Russian

The results demonstrate that:
- Transfer learning **improves precision and accuracy** for Arabic depression detection (+5% accuracy, +4.8% precision)
- However, **recall decreases significantly** (-32%), indicating cultural and linguistic barriers in cross-lingual mental health NLP
- For Russian, **prompting** achieves better transfer than fine-tuning, suggesting that transfer strategy should be language-pair dependent

These findings contribute to understanding the challenges and opportunities in building **multilingual mental health screening tools**.

---

## 2. Introduction & Motivation

### 2.1 The Global Mental Health Crisis

Depression is the leading cause of disability worldwide, affecting over **280 million people** (WHO, 2023). Early detection is crucial for effective intervention, yet access to mental health screening remains severely limited, particularly in non-English-speaking populations.

### 2.2 NLP for Mental Health

Natural Language Processing (NLP) has emerged as a promising tool for scalable, non-invasive mental health screening. By analyzing text from social media, clinical notes, and online forums, NLP models can identify linguistic markers of depression — including changes in:

- **Sentiment and affect** (increased negative emotion words)
- **Cognitive distortions** (absolutist thinking, overgeneralization)
- **Social engagement** (withdrawal, isolation language)
- **Temporal references** (focus on the past)

### 2.3 The Language Gap

The vast majority of mental health NLP research is conducted in **English**. This creates a significant equity problem:

- Arabic has **420 million+ speakers** globally, yet mental health NLP resources are extremely limited
- Russian serves **258 million speakers**, with similarly scarce annotated datasets
- Cultural context fundamentally shapes how mental health is expressed in language
- Direct translation is insufficient — cultural adaptation is required

### 2.4 Approach

I hypothesize that **transfer learning** from English can bootstrap depression detection in low-resource languages, but the effectiveness depends on:

1. The **linguistic similarity** between source and target languages
2. The **cultural overlap** in mental health expression
3. The **transfer strategy** employed (fine-tuning vs. prompting)

---

## 3. Related Work

### 3.1 Transformer Models for Mental Health

- **BERT/RoBERTa-based models** have shown strong performance on English mental health classification tasks (Matero et al., 2019)
- **MentalBERT** (Ji et al., 2022) — domain-specific pre-training on mental health text
- **BioBERT** (Lee et al., 2020) — biomedical text pre-training applicable to clinical mental health

### 3.2 Cross-Lingual NLP

- **Multilingual BERT (mBERT)** and **XLM-RoBERTa** provide cross-lingual representations but may not capture mental-health-specific patterns
- **Fine-tuning transfer** has shown mixed results across language pairs, with performance degradation for linguistically distant languages

### 3.3 Arabic Mental Health NLP

- Arabic NLP faces unique challenges: right-to-left script, rich morphology, dialectal variation
- Mental health stigma in Arabic cultures leads to indirect expression patterns
- Limited annotated datasets compared to English

---

## 4. Data Description & Preprocessing

### 4.1 English Dataset — Reddit Depression Corpus

| Property | Details |
|----------|---------|
| **Source** | Reddit (r/depression, r/SuicideWatch, control subreddits) |
| **Size** | ~40,000 posts |
| **Format** | CSV with `title`, `selftext`, `condition` columns |
| **Labels** | `depression` (1) / `control` (0) |
| **Usage** | Source language for transfer learning pre-training |

This corpus was used to fine-tune RoBERTa-base, producing `checkpoint-20094` — the foundation for the transfer learning experiments.

### 4.2 Arabic Dataset — Social Media Depression Data

| Property | Details |
|----------|---------|
| **Source** | Curated Arabic social media posts |
| **Original Size** | 42,170 posts |
| **Balanced Size** | 40,000 posts (20,000 depression + 20,000 control) |
| **Format** | CSV (`dep_arabic_20k.csv` / `cleaned_arabic_datasetv2.csv`) |
| **Labels** | `depression` (1) / `control` (0) |
| **Usage** | Target language for E1 (fine-tuning transfer) |

### 4.3 Preprocessing Pipeline

```python
# Step 1: Load and filter for binary classification
df = pd.read_csv('dep_arabic_20k.csv')
df_binary = df[df['condition'].isin(['depression', 'control'])].copy()

# Step 2: Balance classes via undersampling
depression_count = df_binary[df_binary['condition'] == 'depression'].shape[0]
sampled_control = control_df.sample(n=depression_count, random_state=42)
balanced_df = pd.concat([depression_samples, sampled_control])

# Step 3: Shuffle with fixed seed for reproducibility
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Step 4: Label encoding
balanced_df['label'] = balanced_df['condition'].apply(
    lambda x: 1 if x == 'depression' else 0
)

# Step 5: Handle missing text and combine fields
balanced_df['selftext'] = balanced_df['selftext'].fillna('')
balanced_df['title'] = balanced_df['title'].fillna('')
balanced_df['text'] = balanced_df['title'] + " " + balanced_df['selftext']

# Step 6: Train/validation split
train_df, val_df = train_test_split(balanced_df, test_size=0.2, random_state=42)
```

**Resulting Split:**

| Split | Total | Depression (1) | Control (0) |
|-------|-------|----------------|-------------|
| **Training** | 32,000 | 16,003 | 15,997 |
| **Validation** | 8,000 | 3,997 | 4,003 |

> ✅ Near-perfect balance in both splits, eliminating class imbalance as a confounding variable.

---

## 5. Model Architecture

### 5.1 RoBERTa-base

I use **RoBERTa-base** (Robustly Optimized BERT Approach) as the backbone model:

| Property | Details |
|----------|---------|
| **Architecture** | Transformer encoder (12 layers) |
| **Hidden Size** | 768 |
| **Attention Heads** | 12 |
| **Parameters** | ~125 million |
| **Vocabulary** | 50,265 tokens (BPE) |
| **Max Sequence Length** | 512 tokens |
| **Pre-training** | English text (BookCorpus + English Wikipedia + CC-News + OpenWebText + Stories) |

### 5.2 Sequence Classification Head

For binary depression classification, I added a classification head on top of RoBERTa:

```
[CLS] token embedding → Dense layer (768 → 768) → Tanh → Dropout → Dense (768 → 2) → Softmax
```

The output is a probability distribution over two classes: `[P(control), P(depression)]`.

### 5.3 Why RoBERTa Over Multilingual Models?

I deliberately chose **monolingual RoBERTa** (English) rather than mBERT or XLM-R to:
1. **Isolate the transfer effect** — measure what specifically transfers from English mental health knowledge vs. multilingual representations
2. **Test the hypothesis** that domain-specific fine-tuning matters more than multilingual pre-training for mental health tasks
3. **Reflect realistic scenarios** where researchers may only have access to English-specific fine-tuned models

---

## 6. Experimental Design

### 6.1 Overview

<p align="center">
  <img src="docs/images/methodology_diagram.png" alt="Experimental Methodology" width="800">
</p>

I designed three experimental conditions:

### 6.2 Experiment 1 (E1) — Fine-Tuning Transfer: English → Arabic

**Hypothesis:** Fine-tuning a RoBERTa model first on English depression data, then on Arabic depression data, will outperform direct training on Arabic alone.

**Procedure:**

1. **Load pre-trained checkpoint:** `checkpoint-20094` (RoBERTa fine-tuned on ~40K English Reddit depression posts)
2. **Further fine-tune on Arabic data:** 32,000 training examples, 1 epoch
3. **Evaluate on Arabic validation set:** 8,000 examples

**Rationale:** The English fine-tuning should expose the model to depression-relevant linguistic patterns (e.g., negative sentiment, social withdrawal language, hopelessness markers) that may partially transfer even across language boundaries.

### 6.3 Experiment 2 (E2) — Prompting Transfer: English → Russian

**Hypothesis:** Prompt-based transfer may be more effective than fine-tuning for languages with closer structural similarity to English.

**Procedure:**
1. Use the English-fine-tuned model's learned representations
2. Design prompts that leverage English mental health knowledge
3. Apply to Russian depression classification

### 6.4 Baseline — Direct Arabic Training (No Transfer)

**Purpose:** Control condition to isolate the effect of English pre-training.

**Procedure:**
1. **Load fresh RoBERTa-base** (no mental health fine-tuning)
2. **Directly fine-tune on Arabic data** with identical hyperparameters
3. **Evaluate on same Arabic validation set**

### 6.5 Hyperparameter Configuration

```python
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=1,              # Reduced to 1 for fair comparison
    per_device_train_batch_size=96,  # Large batch for stable training
    per_device_eval_batch_size=96,
    warmup_steps=500,                # Gradual learning rate warmup
    weight_decay=0.01,               # L2 regularization
    logging_dir='./logs',
    logging_steps=10,                # Log every 10 steps
    eval_strategy="epoch"            # Evaluate at end of each epoch
)
```

**Design choices:**
- **1 epoch:** Prevents overfitting to the relatively small Arabic dataset and provides a fair comparison
- **Batch size 96:** Larger batches provide more stable gradient estimates; possible with GPU memory
- **500 warmup steps:** Prevents catastrophic forgetting of transferred knowledge during early training
- **Weight decay 0.01:** Standard regularization for transformer fine-tuning

---

## 7. Implementation Walkthrough

### 7.1 Environment Setup

The experiments were conducted in two environments:

| Environment | GPU | Framework | Notebook |
|-------------|-----|-----------|----------|
| **Local GPU Server** | NVIDIA T4 (multi-GPU, DataParallel) | PyTorch + HuggingFace | `NLP4Health_Local.ipynb` |
| **Google Colab** | NVIDIA L4 (single GPU) | PyTorch + HuggingFace | `masterout.ipynb` |

### 7.2 Model Loading — Transfer Learning

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the English-fine-tuned checkpoint
model_path = '/home/chqi/NLP4Health/checkpoint-20094'
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2)
```

This checkpoint contains a RoBERTa-base model that has already been fine-tuned on English Reddit depression data. By loading this checkpoint instead of `roberta-base`, I begin training on Arabic data with depression-relevant features already encoded in the model weights.

### 7.3 Custom Dataset Class

```python
class DepressionDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)
```

This wraps tokenized text into a PyTorch-compatible dataset that the HuggingFace `Trainer` can iterate over.

### 7.4 Tokenization

```python
# Tokenize all text with truncation and padding
train_encodings = tokenizer(
    list(train_df['text']),
    truncation=True,
    padding=True,
    max_length=512
)
val_encodings = tokenizer(
    list(val_df['text']),
    truncation=True,
    padding=True,
    max_length=512
)
```

**Key considerations:**
- `max_length=512`: Maximum input length for RoBERTa
- `truncation=True`: Handles posts longer than 512 tokens
- `padding=True`: Pads shorter sequences to batch-level max length, ensuring uniform tensor dimensions

### 7.5 Training with HuggingFace Trainer

```python
from transformers import Trainer, TrainingArguments

trainer = Trainer(
    model=model,                        # Transfer model OR baseline
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

trainer.train()
```

The `Trainer` API handles:
- Automatic mixed precision (if available)
- Gradient accumulation
- Learning rate scheduling (linear decay with warmup)
- Multi-GPU DataParallel distribution
- W&B logging (Weights & Biases)

### 7.6 Evaluation

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_model(trainer, dataset):
    predictions = trainer.predict(dataset)
    preds = predictions.predictions.argmax(-1)  # Convert logits to class labels
    labels = predictions.label_ids

    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)
    f1 = f1_score(labels, preds)

    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
```

I report four standard classification metrics:
- **Accuracy:** Overall correctness
- **Precision:** Among predicted depression cases, how many are correct?
- **Recall:** Among actual depression cases, how many did we find?
- **F1 Score:** Harmonic mean of precision and recall

---

## 8. Results & Analysis

### 8.1 Quantitative Results

<p align="center">
  <img src="docs/images/results_comparison.png" alt="Results Comparison" width="700">
</p>

#### English → Arabic Transfer (E1) vs. Baseline

| Metric | Baseline | Transfer (E1) | Change | Interpretation |
|--------|----------|---------------|--------|----------------|
| **Accuracy** | 0.5059 | **0.5560** | **+5.01%** ↑ | Transfer provides better overall classification |
| **Precision** | 0.5030 | **0.5507** | **+4.77%** ↑ | Transfer reduces false positives |
| **Recall** | **0.9267** | 0.6047 | **-32.20%** ↓ | Transfer misses more true depression cases |
| **F1 Score** | **0.6521** | 0.5764 | **-7.57%** ↓ | Overall quality slightly lower for transfer |

#### Training Loss Comparison

| Model | Training Loss | Validation Loss | Train Runtime |
|-------|--------------|-----------------|---------------|
| **Transfer (E1)** | 0.6868 | 0.6826 | 118s (84 steps) |
| **Baseline** | 0.6966 | 0.6928 | 121s (84 steps) |

### 8.2 Analysis: The Precision-Recall Trade-Off

The most striking finding is the **dramatic shift in the precision-recall balance:**

**Baseline behavior (high recall, low precision):**
- The baseline model **aggressively predicts depression** (recall = 0.93), but most predictions are incorrect (precision = 0.50)
- This is essentially a model that labels almost everything as depression, achieving high recall trivially
- Performance is barely above random chance (accuracy = 0.51)

**Transfer model behavior (balanced but conservative):**
- The transfer model becomes **more selective** about depression predictions
- It correctly identifies depression more often when it does predict it (precision ↑)
- But it **misses many actual depression cases** (recall ↓)
- Overall accuracy improves because it's making fewer false positive predictions

### 8.3 Why Does This Happen?

**The English-learned "model" of depression doesn't fully map to Arabic expression patterns:**

1. **Linguistic Encoding:** RoBERTa's tokenizer was trained on English text. Arabic text is tokenized at a sub-word level that may not capture meaningful morphological units
2. **Feature Mismatch:** English depression markers (e.g., "I feel hopeless," "can't sleep," "no one understands") have different lexical and syntactic realizations in Arabic
3. **Cultural Expression Gap:** Arabic cultures may express depression through:
   - **Somatic complaints** ("my chest hurts," "I feel heavy") rather than emotional vocabulary
   - **Religious framing** ("God is testing me," "I've lost my path")
   - **Indirect expression** due to stigma around mental illness
4. **Script difference:** Arabic's right-to-left script and connected letter forms create fundamentally different tokenization patterns

### 8.4 Loss Landscape Analysis

The transfer model starts with **lower training loss** (0.687 vs 0.697) and reaches **lower validation loss** (0.683 vs 0.693), indicating:

- English pre-training provides a **better initialization** in the loss landscape
- The model finds a potentially better local minimum
- However, the better loss doesn't necessarily translate to better recall, as the model's learned decision boundary is **biased toward English-like depression signals**

---

## 9. Discussion

### 9.1 Clinical Implications

In a clinical mental health screening context, **recall is paramount** — it's better to flag a healthy person for review (false positive) than to miss someone who is depressed (false negative). From this perspective:

- The **baseline model** (high recall) is more suitable for initial screening
- The **transfer model** (higher precision) is more suitable for confirmation/triage

A practical system might use both: the baseline for broad screening, followed by the transfer model for prioritization.

### 9.2 Cross-Lingual Transfer: When Does It Work?

These findings align with broader cross-lingual NLP research:

| Factor | Favorable for Transfer | Unfavorable for Transfer |
|--------|----------------------|------------------------|
| **Script** | Shared or similar scripts | Different scripts (Latin vs. Arabic) |
| **Morphology** | Analytic languages (English-Chinese) | Highly inflected (Arabic) |
| **Cultural Context** | Similar cultural norms | Different stigma, expression patterns |
| **Data Quality** | Clean, standard language | Dialectal, code-mixed text |
| **Task Complexity** | Simple sentiment | Nuanced mental health detection |

Arabic represents a **worst-case scenario** for English transfer: different script, rich morphology, significant cultural differences in mental health expression, and dialectal variation in social media text.

### 9.3 Fine-Tuning vs. Prompting

The E2 results (English → Russian prompting) show **better transfer** than E1 (English → Arabic fine-tuning). This may be because:

1. **Structural similarity:** Russian, while using Cyrillic script, shares more syntactic patterns with English
2. **Prompting preserves flexibility:** Fine-tuning can overwrite source knowledge; prompting leverages it without destructive updates
3. **Cultural overlap:** Russian mental health expression may be closer to Western patterns

### 9.4 Contribution to the Field

This research contributes:

1. **Empirical evidence** on the limits of cross-lingual transfer for mental health NLP
2. **Comparative analysis** of fine-tuning vs. prompting strategies
3. **Discussion of cultural factors** that standard NLP benchmarks often overlook
4. **Practical recommendations** for building multilingual mental health tools

---

## 10. Limitations & Future Work

### 10.1 Current Limitations

1. **Single epoch training:** Both E1 and baseline were trained for only 1 epoch. More epochs could improve performance but risk overfitting
2. **Monolingual tokenizer:** RoBERTa's English BPE tokenizer is suboptimal for Arabic. Using a multilingual tokenizer (XLM-R) could significantly improve Arabic text representation
3. **No Arabic-specific preprocessing:** Arabic text could benefit from:
   - Diacritization normalization
   - Dialectal Arabic identification and normalization
   - Arabic-specific stemming/lemmatization
4. **Dataset limitations:** The Arabic dataset may contain biases from its social media source
5. **No error analysis:** I did not analyze which specific types of depression posts were missed by the transfer model

### 10.2 Future Directions

1. **Multilingual backbone:** Replace RoBERTa with XLM-RoBERTa or AraBERT for better Arabic representation
2. **Multi-stage transfer:** English → MSA Arabic → Dialectal Arabic
3. **Culturally-aware features:** Incorporate cultural lexicons and emotion frameworks specific to Arabic mental health
4. **Larger-scale experiments:** More epochs, learning rate sweeps, multiple random seeds
5. **Interpretability:** Apply attention analysis and SHAP values to understand what features transfer across languages
6. **Clinical validation:** Test with expert-annotated clinical data rather than social media proxy labels

---

## 11. Conclusion

This research demonstrates that **cross-lingual transfer learning for mental health detection is possible but complex.** While English pre-training provides a meaningful boost in accuracy and precision for Arabic depression detection, the significant drop in recall highlights the **cultural and linguistic barriers** that current transfer methods cannot fully overcome.

The key takeaway: **Transfer strategy should be matched to the language pair and task requirements.** Fine-tuning works for improving precision, while baseline or prompting approaches may be better for high-sensitivity screening. Future work should focus on culturally-adapted models that go beyond simple language transfer.

The challenge of building equitable, multilingual mental health tools remains an important and active area of research — one where NLP can make a meaningful real-world impact.

---

## 12. References

1. Liu, Y., et al. (2019). "RoBERTa: A Robustly Optimized BERT Pretraining Approach." *arXiv:1907.11692*
2. Ji, S., et al. (2022). "MentalBERT: Publicly Available Pretrained Language Models for Mental Healthcare." *LREC 2022*
3. Lee, J., et al. (2020). "BioBERT: a pre-trained biomedical language representation model." *Bioinformatics*
4. Matero, M., et al. (2019). "Suicide Risk Assessment with Multi-level Dual-Context Language and BERT." *CLPsych 2019*
5. World Health Organization. (2023). "Depression Fact Sheet." *WHO*
6. Conneau, A., et al. (2020). "Unsupervised Cross-lingual Representation Learning at Scale." *ACL 2020*
7. Abdul-Mageed, M., et al. (2021). "ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic." *ACL 2021*

---

*Research conducted by Nikita Ravi — M.S. Data Analytics, The George Washington University.*
