# Pretrained vs. Fine-Tuned BERT for SMS Spam Detection

This repository compares two transformer-based approaches for SMS spam classification:

1. a fine-tuned `bert-base-uncased` model trained on the project dataset  
2. a pretrained compact model: `mrm8488/bert-tiny-finetuned-sms-spam-detection`

## Project Overview

The notebook performs a controlled comparison between a custom fine-tuned BERT base model and a pretrained BERT tiny spam-detection model on the same SMS dataset and test split.

The goal is to evaluate trade-offs between model size, transfer learning convenience, and classification performance.

## Comparison Goals

- Assess whether a task-specific pretrained lightweight model can match or outperform a custom fine-tuned BERT base model
- Compare predictive performance on the same held-out test set
- Analyze differences in:
  - accuracy
  - sensitivity
  - specificity
- Demonstrate practical model benchmarking in NLP

## Workflow

### 1. Dataset Preparation
- Load and standardize the SMS spam dataset
- Reuse the same 80/20 train-test split as the fine-tuning notebook
- Preserve consistency for fair evaluation

### 2. Shared Evaluation Utilities
- Build reusable tokenization, dataloader, inference, and metrics functions
- Standardize label mappings and evaluation logic

### 3. Fine-Tuned BERT Base Reconstruction
- Reload the fine-tuned `bert-base-uncased` model from the previous training workflow
- Evaluate it on the common test split

### 4. Pretrained BERT Tiny Evaluation
- Load `mrm8488/bert-tiny-finetuned-sms-spam-detection`
- Run direct inference on the same test data
- Compute comparable classification metrics

### 5. Head-to-Head Comparison
Generate a side-by-side comparison table for:
- test accuracy
- test sensitivity
- test specificity

## Why This Project Matters

This notebook highlights an important applied machine learning question:

**When should we fine-tune a larger general-purpose transformer, and when is it sufficient to use a smaller pretrained task-specific model?**

It is relevant for:
- NLP benchmarking
- model selection
- applied ML trade-off analysis
- performance vs. efficiency decision-making

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- pandas
- NumPy
- scikit-learn

## Repository Structure

- `Answer for problem3_pretrained_vs_finetuned_sms_spam.ipynb`  
  Main notebook for model comparison and benchmarking

## Installation

```bash
pip install torch transformers scikit-learn pandas numpy
