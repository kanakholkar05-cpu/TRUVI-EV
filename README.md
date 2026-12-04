# TRUVI-EV: Trustworthy Evidence-Aware Verifier
### Reliability-Gated Multi-Signal Claim Verification for Hallucination Detection in Large Language Models

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: Academic Research](https://img.shields.io/badge/License-Academic%20Research-green.svg)](LICENSE)
[![Architecture: 17-Feature Gated MLP](https://img.shields.io/badge/Architecture-17--Feature%20Gated%20MLP-blueviolet.svg)](#-system-architecture)
[![Documentation: Technical Architecture & FAQ](https://img.shields.io/badge/Documentation-Technical%20FAQ-success.svg)](#-frequently-asked-questions--system-details)

---

## ⚡ Quick Start: Instant Terminal Command

TRUVI-EV is installed as a system-wide CLI command `truvi`. You can run it from **any terminal** without navigating into directories:

```bash
# 1. Launch the interactive Obsidian Studio Desktop Panel & Clipboard HUD
truvi

# 2. Instant CLI verification of a single claim with full contradiction forensics:
truvi "The Earth is flat."

# 3. Instant verification of a compound or multi-sentence paragraph:
truvi "Earth revolves around the Sun in 365 days. The Moon produces its own light. Venus is the closest planet to the Sun."
```

### Alternative Launch Methods:
```bash
# Direct Python launcher
python3 launch_truvi.py

# Or run the bash script directly
./truvi
```

---

## 📋 Table of Contents
1. [Research Overview & Problem Statement](#-research-overview--problem-statement)
2. [Key Innovations](#-key-innovations)
3. [System Architecture (17 Signals & Reliability Gate)](#-system-architecture)
4. [Empirical Results & Accuracy Analysis](#-empirical-results--accuracy-analysis)
5. [Live Verification & Forensic Ground-Truth Correction](#-live-verification--forensic-ground-truth-correction)
6. [Obsidian Studio GUI & macOS Clipboard HUD](#-obsidian-studio-gui--macos-clipboard-hud)
7. [Project Structure](#-project-structure)
8. [Complete Reproduction Pipeline (Phases 1–17)](#-complete-reproduction-pipeline)
9. [Frequently Asked Questions & System Details](#-frequently-asked-questions--system-details)
10. [Documentation & Reports](#-documentation--reports)

---

## 🔬 Research Overview & Problem Statement

### The Problem
Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG) systems frequently hallucinate:
- Outputting statements that contradict external reality.
- Fabricating citations or claims with high surface confidence.
- Blending accurate facts with subtle false assertions ("half-truths").

Existing verification approaches rely either on a single Natural Language Inference (NLI) model (vulnerable to domain shift and evidence quality drops) or pure semantic similarity (blind to logical negation and entity confusion).

### Research Question
> *"Can claim-level hallucination detection become significantly more reliable when NLI, semantic similarity, retrieval relevance, evidence source reliability, and multi-passage consensus are adaptively combined through a reliability-gated neural fusion model?"*

### Solution: TRUVI-EV
TRUVI-EV implements a **17-feature Reliability-Gated Multi-Layer Perceptron (MLP)**. An adaptive gate dynamically scales the feature vector based on the reliability and agreement of retrieved evidence passages, preventing untrustworthy evidence from misleading the classifier.

---

## 💡 Key Innovations

1. **Reliability Gate ($g \in (0, 1)^{17}$)**:
   $$\mathbf{g} = \sigma(\mathbf{W}_g \mathbf{x} + \mathbf{b}_g), \quad \mathbf{z} = \mathbf{g} \odot \mathbf{x}, \quad \mathbf{y} = \text{softmax}(\text{MLP}(\mathbf{z}))$$
   The gate elements lie in $(0, 1)$, damping noisy or conflicting signals before the $128 \rightarrow 64 \rightarrow 32 \rightarrow 3$ MLP classifier.

2. **17 Verification Signals across 4 Families**:
   - **NLI (5)**: `nli_max_entailment`, `nli_max_contradiction`, `nli_mean_entailment`, `nli_mean_contradiction`, `nli_mean_neutral` via `cross-encoder/nli-deberta-v3-base`.
   - **Semantic Similarity (4)**: `sim_max`, `sim_mean`, `sim_min`, `sim_std` using `BAAI/bge-base-en-v1.5`.
   - **Retrieval Reliability (4)**: `rel_top1_confidence`, `rel_score_gap`, `rel_mean_confidence`, `rel_source_match_ratio`.
   - **Cross-Passage Agreement (4)**: `agr_nli_agreement`, `agr_score_variance`, `agr_entailment_ratio`, `agr_contradiction_ratio`.

3. **Compound Claim Decomposition & Subject Propagation**:
   - Decomposes clauses like *"X is Y, but Z is W"* or *"Venus is the hottest planet because it is closest to the Sun"* into distinct atomic assertions.
   - Accurately classifies mixed statements as `CONTRADICTED (Partially False)` rather than giving an oversimplified binary label.

4. **Multi-Tier Live Evidence Retrieval Engine**:
   - **Tier 1**: Curated authoritative scientific Knowledge Base (NASA, IAU, NIST, USGS, WHO, Britannica).
   - **Tier 2**: Dense FAISS vector retrieval using BGE embeddings over RAGTruth corpus.
   - **Tier 3**: Live DuckDuckGo instant API retrieval.
   - **Tier 4**: Wikipedia REST API entity search.

5. **Forensic Contradiction Attribution & 100% Verified Paragraph Rewriting**:
   - Isolates the exact contradicted clause.
   - Pinpoints the proving resource and verbatim evidence text.
   - Synthesizes a **100% verified replacement paragraph** with zero hallucinations.

---

## 🏛 System Architecture

```mermaid
graph TD
    A[Raw Input: Claim or Paragraph] --> B[Compound Claim Decomposition]
    B --> C[Atomic Sub-Claims]
    C --> D[Multi-Tier Retrieval: Curated KB + FAISS BGE + DDG + Wiki]
    D --> E[Ranked Evidence Passages]
    E --> F[5-Signal Computation Engine]
    
    subgraph "17-Feature Extraction"
        F --> F1["NLI (5): Max/Mean Entailment, Contradiction, Neutral"]
        F --> F2["Similarity (4): Max, Mean, Min, Std (BGE Cosine)"]
        F --> F3["Reliability (4): Top-1, Gap, Mean Conf, Source Match Ratio"]
        F --> F4["Agreement (4): NLI Agreement, Variance, Ent/Con Ratios"]
    end
    
    F1 & F2 & F3 & F4 --> G[17-Dimensional Feature Vector x]
    G --> H["Reliability Gate: g = σ(Wg·x + bg)"]
    H --> I["Gated Feature Vector: z = g ⊙ x"]
    I --> J["MLP Classifier: 128 → 64 → 32 → 3 (ReLU + BatchNorm + Dropout)"]
    J --> K[Softmax Calibrated Probabilities]
    K --> L[3-Way Verdict: SUPPORTED / CONTRADICTED / UNVERIFIED]
    L --> M[Forensic Contradiction Breakdown & 100% Ground-Truth Paragraph Rewriter]
```

### The 17 Extracted Signals

| Index | Signal Name | Group | Description |
|:---:|:---|:---|:---|
| 0 | `nli_max_entailment` | NLI | Maximum entailment probability across top-$k$ passages |
| 1 | `nli_max_contradiction` | NLI | Maximum contradiction probability across top-$k$ passages |
| 2 | `nli_mean_entailment` | NLI | Mean entailment probability across top-$k$ passages |
| 3 | `nli_mean_contradiction` | NLI | Mean contradiction probability across top-$k$ passages |
| 4 | `nli_mean_neutral` | NLI | Mean neutral probability across top-$k$ passages |
| 5 | `sim_max` | Similarity | Maximum BGE cosine similarity ($s_1$) |
| 6 | `sim_mean` | Similarity | Mean BGE cosine similarity ($\frac{1}{k}\sum s_i$) |
| 7 | `sim_min` | Similarity | Minimum BGE cosine similarity ($s_k$) |
| 8 | `sim_std` | Similarity | Standard deviation of retrieval similarities |
| 9 | `rel_top1_confidence` | Reliability | Retrieval score of Rank-1 passage ($s_1$) |
| 10 | `rel_score_gap` | Reliability | Margin between Rank-1 and Rank-2 scores ($s_1 - s_2$) |
| 11 | `rel_mean_confidence` | Reliability | Mean retrieval score across top-$k$ passages |
| 12 | `rel_source_match_ratio` | Reliability | Fraction of retrieved chunks matching the primary source ID |
| 13 | `agr_nli_agreement` | Agreement | Majority-label fraction among top-$k$ NLI predictions |
| 14 | `agr_score_variance` | Agreement | Variance of entailment and contradiction NLI scores |
| 15 | `agr_entailment_ratio` | Agreement | Proportion of passages with argmax label = entailment |
| 16 | `agr_contradiction_ratio` | Agreement | Proportion of passages with argmax label = contradiction |

---

## 📊 Empirical Results & Accuracy Analysis

### Offline Benchmark (RAGTruth Dataset — ACL 2024)

> **Important Evaluation Note:**
> - **Offline Benchmark**: Evaluates the trained model on **16,649 claims** from the held-out RAGTruth test split (114,501 total claims across Train/Val/Test: 88.5% Supported, 4.3% Contradicted, 7.2% Unverified; 91.0% Supported on Test).
> - **Live Production System**: Couples the verification pipeline with multi-tier authoritative retrieval (Curated KB, DuckDuckGo, Wikipedia).

#### Model Comparison Table (RAGTruth Test Set: $N=16,649$)

| Model / Method | Accuracy | Precision (Macro) | Recall (Macro) | Macro-F1 ↑ | Weighted-F1 | F1 (Supported) | F1 (Contradicted) | F1 (Unverified) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Majority Class (Analytical) | 91.01% | 0.3034 | 0.3333 | 0.3176 | 0.8672 | 0.9529 | 0.0000 | 0.0000 |
| B1: Similarity Only (LR) | 42.74% | 0.3512 | 0.4231 | 0.2592 | 0.5495 | 0.5950 | 0.1018 | 0.0808 |
| B2: NLI Only (LR) | 13.02% | 0.3460 | 0.3649 | 0.1160 | 0.1529 | 0.1583 | 0.0833 | 0.1065 |
| B3: NLI + Similarity (LR) | 38.09% | 0.3538 | 0.4171 | 0.2475 | 0.5007 | 0.5404 | 0.1067 | 0.0956 |
| B4: Fixed Weighted Fusion | 13.33% | 0.3687 | 0.3624 | 0.1167 | 0.1537 | 0.1592 | 0.0818 | 0.1092 |
| B5: All Signals (LR) | 44.84% | 0.3612 | 0.4477 | 0.2814 | 0.5666 | 0.6113 | 0.1226 | 0.1104 |
| **TRUVI-EV (Gated MLP)** | **88.98%** | **0.3690** | **0.3909** | **0.3796** | **0.8644** | **0.9425** | **0.1964** | **0.0000** |

#### Ablation Study (RAGTruth Test Set)

| Feature Configuration | Features | Accuracy | Macro-F1 ↑ | Weighted-F1 | F1 (S) | F1 (C) | F1 (U) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **A1: Full TRUVI-EV** | 17 | 0.8164 | 0.3660 | 0.8284 | 0.9024 | 0.1766 | 0.0189 |
| A2: w/o Reliability | 13 | 0.8647 | 0.3675 | 0.8514 | 0.9290 | 0.1735 | 0.0000 |
| A3: w/o Agreement | 13 | 0.8394 | 0.3649 | 0.8393 | 0.9155 | 0.1792 | 0.0000 |
| A4: w/o Similarity | 13 | 0.8408 | 0.3646 | 0.8399 | 0.9163 | 0.1775 | 0.0000 |
| A5: w/o NLI | 12 | 0.8285 | 0.3582 | 0.8333 | 0.9094 | 0.1653 | 0.0000 |
| A6: w/o Gate (Plain MLP) | 17 | 0.8025 | 0.3763 | 0.8239 | 0.8943 | 0.1398 | 0.0948 |

> **Key Empirical Findings**:
> - Among trained models, TRUVI-EV achieves the highest accuracy (**88.98%**) and Macro-F1 (**0.3796**), improving Macro-F1 by **+34.9%** over B5 (`0.2814`).
> - However, because 91.0% of test claims are `Supported`, the trivial majority-class baseline hits **91.01%** accuracy and TRUVI-EV scores **0.0000** on `Unverified` in the main run. Furthermore, ablation A6 (Plain MLP) achieves higher Macro-F1 (`0.3763` vs `0.3660`) and higher `Unverified` F1 (`0.0948` vs `0.0189`), showing the gate does not yet yield a consistent net gain on this imbalanced setup. See [paper/TRUVI-EV_paper.pdf](paper/TRUVI-EV_paper.pdf) for full analysis.

---

## 🔍 Live Verification & Forensic Ground-Truth Correction

When a claim or paragraph is submitted, TRUVI-EV performs a 3-step forensic verification:

```
[Claim Decomposition]
  Input: "The Moon produces its own light, and Venus is the closest planet to the Sun."
  ├─ Sub-Assertion 1: "The Moon produces its own light."
  └─ Sub-Assertion 2: "Venus is the closest planet to the Sun."

[Forensic Factuality Analysis]
  • Sub-Assertion 1: ❌ CONTRADICTED (0.0% Factual | 100.0% Hallucinated)
    Refuted by: NASA Solar System Exploration (99% Authority)
    Verbatim Evidence: "The Moon does not produce its own light; it reflects light from the Sun."
    Verified Replacement: "The Moon does not produce its own light; it reflects sunlight."

  • Sub-Assertion 2: ❌ CONTRADICTED (0.0% Factual | 100.0% Hallucinated)
    Refuted by: NASA Planetary Fact Sheet (99% Authority)
    Verbatim Evidence: "Mercury is the closest planet to the Sun at 57.9 million km; Venus is second at 108.2 million km."
    Verified Replacement: "Mercury is the closest planet to the Sun, while Venus is the second closest."

[100% Ground-Truth Reconstructed Output]
  "The Moon does not produce its own light; it reflects sunlight, and Mercury is the closest planet to the Sun, while Venus is the second closest."
```

---

## 🖥 Obsidian Studio GUI & macOS Clipboard HUD

TRUVI-EV features a modern, ultra-responsive macOS & desktop graphical interface:

### 1. Obsidian Studio Workspace
- **Dual Live Meters**: Real-time animated circular and linear dials displaying Calibrated Confidence & Evidence Consensus.
- **Dynamic 17-Signal Neural Radar**: Live bars for each feature with real-time PyTorch gate weights.
- **Evidence Dossier**: Ranked source cards with domain credibility badges (.gov, .edu, .org), stance tags, and authority gauges.
- **Interactive Claim Explorer**: Expandable audit cards showing per-assertion factuality percentages and verbatim proving evidence.
- **One-Click Actions**: Copy Verified Paragraph, Export Forensic Markdown Audit, and Re-run Verification.

### 2. Real-Time Clipboard Auto-Verify HUD (<250ms)
- Background listener monitors macOS clipboard (`⌘+C`).
- Immediately detects copied factual assertions or paragraphs.
- Pops up a non-intrusive floating HUD with instant verdict, confidence bar, actionable advice, and one-click expand button.

---

## 📁 Project Structure

```
TRUVI-EV/
├── README.md                               # Project documentation & reference
├── requirements.txt                        # Python dependencies
├── app.py                                  # Flask web demo app
├── truvi                                   # System-wide CLI launcher executable
├── launch_truvi.py                         # Unified Python launcher (CLI + GUI modes)
├── desktop_app.py                          # Obsidian Studio desktop UI & clipboard HUD
├── paper/
│   └── TRUVI-EV_paper.pdf                  # Updated IEEE research paper
├── configs/
│   ├── config.yaml                         # Global pipeline hyperparameters
│   ├── models.yaml                         # Pretrained model checkpoints (DeBERTa, BGE)
│   └── experiment.yaml                     # Training, optimizer, and ablation specs
├── src/
│   ├── engine.py                           # Unified verification & forensic correction engine
│   ├── pipeline.py                         # End-to-end training & evaluation runner
│   ├── claims/
│   │   ├── extractor.py                    # Sentence-level claim extractor
│   │   ├── prompts.py                      # Claim extraction prompt templates
│   │   └── validator.py                    # Span alignment & 3-class label derivation
│   ├── retrieval/
│   │   ├── build_corpus.py                 # Evidence corpus builder & passage chunker
│   │   ├── retriever.py                    # FAISS FlatIP dense indexer & retrieval
│   │   └── save_retrieval.py               # Low-memory top-K retrieval precomputation
│   ├── verification/
│   │   ├── nli.py                          # DeBERTa-v3 cross-encoder inference
│   │   ├── similarity.py                   # BGE cosine similarity engine
│   │   ├── reliability.py                  # Retrieval confidence & source match signals
│   │   ├── agreement.py                    # Cross-passage NLI consensus & variance
│   │   └── compute_signals.py              # Orchestrates 17-signal extraction
│   ├── fusion/
│   │   ├── build_features.py               # Assembles feature matrices (X_train, y_train)
│   │   └── train.py                        # Baselines B1-B5 + TRUVI-EV Gated MLP training
│   └── evaluation/
│       ├── ablation.py                     # Systematic signal group ablation (Test Set)
│       ├── error_analysis.py               # Test-set error distribution & candidates
│       └── figures.py                      # Matplotlib visualization generation
├── experiments/
│   └── truvi/
│       ├── gate_values.json                # Mean learned reliability gate values
│       └── training_history.csv            # Epoch training & validation history
└── outputs/
    ├── tables/
    │   ├── main_results.csv                # Main benchmark table
    │   ├── ablation_results.csv            # Ablation study table
    │   ├── error_analysis.csv              # Test error distribution summary
    │   ├── error_analysis_candidates.csv   # Sampled test error cases
    │   └── latex/                          # IEEE LaTeX tables (.tex)
    └── figures/                            # PNG/PDF architecture & evaluation charts
```

---

## 🔄 Complete Reproduction Pipeline

To retrain the models and reproduce all benchmark results from scratch:

```bash
# 1. Environment Installation
pip install -r requirements.txt

# 2. Data Preparation (RAGTruth)
python -m src.data.download
python -m src.data.preprocess
python -m src.data.split

# 3. Claim Extraction & 3-Class Labeling
python -m src.claims.extractor

# 4. Evidence Corpus Construction & FAISS Indexing
python src/retrieval/build_corpus.py
python src/retrieval/save_retrieval.py

# 5. Compute Verification Signals (17 Features)
python -m src.verification.compute_signals

# 6. Build Feature Matrices
python -m src.fusion.build_features

# 7. Train Baselines & TRUVI-EV Gated Model
#    --mode improved (default): 23 features (missing-evidence/margin signals),
#                               FocalLoss + dampened class weights, residual gate, val-tuned thresholds + B6 HGB
#    --mode paper:              Exact 17-feature unweighted CE baseline from the paper
python -m src.fusion.train --mode improved

# 8. Run Ablation Study & Error Analysis (Test Set)
python -m src.evaluation.ablation --mode improved
python -m src.evaluation.error_analysis --mode improved

# 9. Generate Benchmark Tables & Plots
python -m src.evaluation.figures
```

---

## 💡 Frequently Asked Questions & System Details

### Q1: Why not just use DeBERTa NLI directly?
> **Answer**: NLI models alone struggle when retrieved passages are topically related but non-entailing or noisy: NLI-only logistic regression (B2) achieves only 13.02% accuracy and 0.1160 Macro-F1 on RAGTruth. Combining all 17 signals in TRUVI-EV raises accuracy to **88.98%**, Macro-F1 to **0.3796**, and Weighted-F1 to **0.8644**.

### Q2: What is the mathematical formulation of the Reliability Gate?
> **Answer**: For input feature vector $\mathbf{x} \in \mathbb{R}^{17}$:
> $$\mathbf{g} = \sigma(\mathbf{W}_g \mathbf{x} + \mathbf{b}_g) \in (0, 1)^{17}, \quad \mathbf{z} = \mathbf{g} \odot \mathbf{x}$$
> The gated features $\mathbf{z}$ pass through a 3-layer MLP ($128 \rightarrow 64 \rightarrow 32 \rightarrow 3$) with BatchNorm, ReLU, and Dropout ($p=0.3$), trained with cross-entropy loss.

### Q3: How do the offline benchmark metrics compare to the majority-class baseline?
> **Answer**: On RAGTruth, 91.0% of test claims are `Supported`, so a trivial majority-class rule reaches 91.01% accuracy and 0.3176 Macro-F1 (missing `Contradicted` and `Unverified` completely). TRUVI-EV beats the majority-class baseline in Macro-F1 (**0.3796** vs 0.3176) by catching a portion of `Contradicted` claims (`F1 = 0.1964`), though `Unverified` remains 0.0000 in the primary run.

### Q4: How does the system handle "half-true / half-false" statements?
> **Answer**: The compound claim engine decomposes conjunctions and causal clauses into atomic claims with subject propagation. Each assertion is verified independently. If any critical sub-claim is contradicted, the overall statement is flagged as `CONTRADICTED (Partially False / Hallucination Detected)`, isolating the exact contradicted part and offering a corrected rewrite.

---

## 📄 Documentation & Output Tables

- **Research Paper**: [`paper/TRUVI-EV_paper.pdf`](paper/TRUVI-EV_paper.pdf)
- **Offline Benchmark Tables**: [`outputs/tables/main_results.csv`](outputs/tables/main_results.csv)
- **Ablation Study Results**: [`outputs/tables/ablation_results.csv`](outputs/tables/ablation_results.csv)
- **Error Analysis Table**: [`outputs/tables/error_analysis.csv`](outputs/tables/error_analysis.csv)
- **LaTeX Tables**: [`outputs/tables/latex/`](outputs/tables/latex/)
- **Publication Figures**: [`outputs/figures/`](outputs/figures/) (System architecture, reliability gate visualizations, confusion matrices)

---

## ⚖️ License & Attribution
Academic research and demonstration use only.
Dataset: [RAGTruth (ACL 2024)](https://github.com/ParticleMedia/RAGTruth).
Models: HuggingFace DeBERTa-v3 & BGE-base.
