# SOM + SHAP Fraud Detection
### Explainable Unsupervised Fraud Detection Framework

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Fraud Detection](https://img.shields.io/badge/Domain-Fraud%20Detection-darkgreen)
![SOM](https://img.shields.io/badge/Model-Self--Organizing%20Map-orange)
![SHAP](https://img.shields.io/badge/XAI-SHAP-purple)
![Demo](https://img.shields.io/badge/Demo-Interactive-brightgreen)
![Status](https://img.shields.io/badge/Status-Portfolio%20Project-black)

A research-oriented portfolio project for **explainable unsupervised fraud detection** using **Self-Organizing Maps (SOM)** and **SHAP-based interpretation**.

The framework combines behavioural clustering, surrogate modelling, and feature-level explainability to help analysts understand suspicious transaction patterns in a more transparent and interpretable way.

---

## Interactive Demo

Below is a preview of the interactive Streamlit demo included in this repository.

![Demo preview](assets/demo/demo.gif)

The demo supports transaction-level inspection with:
- behavioural cluster assignment
- fraud risk prediction
- SHAP-based feature explanations
- transparent review of suspicious cases

---

## Key Features

- **SOM-based behavioural clustering** for transaction pattern discovery
- **Surrogate XGBoost risk model** for interpretable fraud scoring
- **SHAP-based explanation layer** for local feature attribution
- **Interactive Streamlit demo** for transaction-level exploration
- **Cross-dataset evaluation** across CreditCard, PaySim, and Vesta

---

## Framework Overview

![Framework Overview](assets/architecture/framework_overview.png)

This pipeline combines unsupervised behavioural clustering with surrogate modelling and SHAP explanations to make suspicious transactions easier to interpret.

---

## Project Motivation

Fraud detection in real financial systems is challenging because of:

- extreme class imbalance
- delayed or missing labels
- evolving fraud strategies
- the need for transparency and auditability

Many approaches optimise either predictive performance or interpretability, but rarely both in an unsupervised setting.

This project explores how **SOM-based clustering** and **SHAP explanations** can be combined into a more transparent fraud analysis workflow.

---

## Datasets

The framework was evaluated across three complementary datasets:

| Dataset | Domain | Purpose |
|--------|--------|---------|
| CreditCard | Card payments | Baseline experiments with PCA-transformed features |
| PaySim | Mobile money | Behavioural flow analysis and domain shift evaluation |
| Vesta | E-commerce | High-dimensional real-world fraud patterns |

A lightweight Vesta demo sample is included in this repository for reproducibility and Streamlit-based exploration.

---

## Example Outputs

### High-risk transaction example
![High Risk Example](assets/demo/high-risk.png)

### Normal transaction example
![Normal Example](assets/demo/normal-transaction.png)

### Detailed SHAP feature impact table
![Feature Impact Table](assets/demo/feature-impact-table.png)

---

## Additional Visual Results

### SOM U-Matrix visualisation
![SOM U-Matrix](assets/vesta_som_umatrix.png)

### SHAP summary for suspicious behaviour
![SHAP Summary](assets/fp_shap_summary.png)

### Surrogate model confusion matrix
![Confusion Matrix](assets/surrogate_confusion_matrix.png)

### Baseline comparison
![Baseline Comparison](assets/baseline_comparison_extended_final.png)

---

## Repository Structure

```text
The repository includes:
- visual assets and experiment outputs
- a Streamlit demo with lightweight demo data
- scripts and saved model artefacts

Run Locally
git clone https://github.com/MazurPavel/som-shap-fraud-detection.git
cd som-shap-fraud-detection
cd demo/som-shap-demo
streamlit run app.py

Results Summary

- interpretable fraud pattern discovery in an unsupervised setting
- meaningful SHAP explanations for suspicious transactions
- visual comparison against classical baselines
- support for false-positive analysis
- cross-domain evaluation across multiple datasets
- A central goal of the project is to show that unsupervised fraud detection does not have to be a black box.

Future Work

- real-time or streaming fraud detection
- faster explainability pipelines for larger datasets
- counterfactual explanations
- hybrid SOM + sequence-based architectures
- analyst-in-the-loop workflows

Author

Pavel Mazur
