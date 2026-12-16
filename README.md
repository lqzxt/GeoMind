# GeoMind: Context-Aware Lithology Prediction via Evidence-Grounded Agentic Reasoning

![KDD 2027](https://img.shields.io/badge/KDD-2027%20Accepted-blue)

> 🎉 **News:** Our paper, **"GeoMind: Context-Aware Lithology Prediction via Evidence-Grounded Agentic Reasoning,"** has been accepted to **KDD 2027**.
>
> This repository contains the official implementation of GeoMind.

## 📖 Overview

**GeoMind** is a tool-augmented agentic framework for **context-aware lithology prediction from well logs**. Reliable lithology prediction requires more than mapping geophysical measurements to rock types: it requires integrating depth-wise trends, historical geological references, and stratigraphic constraints.

Rather than treating lithology prediction as a static, single-step mapping, GeoMind formulates it as a **sequential reasoning process that adaptively acquires and integrates contextual evidence**. Through a Planner–Executor–Reflector workflow, GeoMind coordinates numerical predictors and LLM-based reasoning to produce accurate, geologically consistent, and traceable predictions.

To facilitate effective contextual reasoning, GeoMind combines domain-adaptive supervised fine-tuning (SFT) with fine-grained process supervision and **Module-Aware Group Relative Policy Optimization (MAPO)**, guiding intermediate evidence interpretation, reasoning, and prediction refinement.

## 🚀 Key Features

- **Adaptive contextual evidence acquisition:** Dynamically selects and orchestrates analytical tools according to well-log characteristics and geological context.
- **Evidence-grounded agentic reasoning:** Integrates heterogeneous geological evidence through a Planner–Executor–Reflector workflow equipped with seven specialized tools.
- **Fine-grained process supervision:** Provides dedicated learning signals for trend interpretation, intermediate prediction accuracy, and reflection-based correction.
- **Module-aware policy optimization:** Employs module-local group-relative advantages and state-aware attenuation to address credit assignment across multi-step agent interactions.

## 🧩 GeoMind Framework

### Planner–Executor–Reflector

1. **Planner:** Analyzes well-log characteristics, including signal variability and depth continuity, and generates an adaptive sequence of tool invocations.
2. **Executor:** Acquires and integrates contextual evidence through perception, reasoning, and analysis tools to generate candidate lithology predictions, confidence signals, and diagnostic reports.
3. **Reflector:** Reconciles heterogeneous evidence and predictor disagreements, refining predictions under geological constraints and producing a final lithology label with an explanation.

The executor does not follow a fixed tool sequence: actual execution paths are dynamically determined by the planner.

### Toolkit

| Layer | Tool | Purpose |
| --- | --- | --- |
| Perception | Case Retriever | Retrieves similar historical well-log windows and their lithology labels. |
| Perception | Trend Pattern Extractor | Converts log curves into depth-aware descriptions of trends, turning points, and magnitude changes. |
| Reasoning | Neighbor Vote Aggregator | Forms lithology confidence estimates via similarity-weighted neighbor voting. |
| Reasoning | Neural Probability Interpreter | Converts neural classifier probabilities into interpretable evidence. |
| Reasoning | Semantic Reasoning Engine | Combines well-log measurements, trend descriptions, and retrieved cases to infer candidate lithology labels. |
| Analysis | Consensus Conflict Scanner | Detects disagreements among neural, neighbor-based, and LLM predictions. |
| Analysis | Stratigraphic Sequence Validator | Flags implausible lithological transitions using a transition model learned from training labels. |

## 🧠 Process-Supervised Training with MAPO

GeoMind uses **domain-adaptive SFT followed by MAPO-based agentic reinforcement learning**.

**Domain-adaptive SFT.** A Qwen3-4B model is adapted to lithology interpretation with geological instruction data.

**Process reward design.** MAPO uses three complementary signals:

| Reward | Supervised behavior |
| --- | --- |
| Trend Analysis Reward | Accurate, complete, clear, and depth-aligned trend descriptions, together with classification correctness. |
| LLM Classification Accuracy Reward | Correct intermediate lithology predictions by the semantic reasoning engine. |
| Reflection Correction Reward | Correctly resolving disagreements between candidate predictors when the correct label is among the candidates. |

The **Planner** is optimized using terminal classification correctness. MAPO computes **module-specific group-relative advantages** rather than sharing one trajectory-level return across all steps. A **state-dispersion gate** down-weights updates when sampled trajectories reach substantially different module contexts, and a KL term constrains deviation from the reference policy.

For inference-consistent policy learning, numerical predictor outputs used in RL observations are generated **out of fold at the well level**. The case-retrieval index and stratigraphic transition statistics are also built without the held-out wells for each fold.

## 📊 Benchmark Results

GeoMind is evaluated on four public well-log benchmarks. The table reports **weighted F1** as presented in the paper.

| Dataset | GeoMind (Weighted F1) |
| --- | ---: |
| SEAM | **0.8821** |
| Facies | **0.4582** |
| FORCE | **0.3741** |
| GeoLink | **0.4401** |

GeoMind achieves the highest weighted F1 among the evaluated baselines on all four datasets. It also reduces anomalously short lithology fragments by **up to 27.9%** relative to XGBoost in the reported analysis.

## 🛠️ Environment Setup

1. **Clone this repository.**
2. **Create and activate a virtual environment:**

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

## 📂 Data Preparation

| Dataset | Source | Wells (Train / Val / Test) | Samples | Channels | Classes |
| --- | --- | ---: | ---: | ---: | ---: |
| [SEAM](https://wiki.seg.org/wiki/Open_data#Well_logs) | SEG Wiki open well-log resources | 3 / 1 / 1 | 7,092 | 9 | 7 |
| [Facies](https://www.kaggle.com/datasets/imeintanis/well-log-facies-dataset) | Council Grove gas reservoir well logs | 4 / 1 / 2 | 3,164 | 7 | 9 |
| [FORCE](https://www.kaggle.com/datasets/faresazzam/well-logs-dataset-for-machine-learning) | FORCE 2020 lithology prediction context | 4 / 2 / 5 | 52,766 | 9 | 5 |
| [GeoLink](https://github.com/LukasMosser/geolink_dataset) | GEOLINK-S2 North Sea well logs | 80 / 23 / 25 | 580,205 | 9 | 11 |

Store the prepared CSV splits under `well_dataset/`. Training reads `train_gpt4ts` and `val_gpt4ts` by default because the example passes `--model_name gpt4ts`. Inference reads `train_gpt4ts` and `test_gpt4ts`. Use the unsuffixed `train`, `val`, and `test` directories when running with no model-name suffix. FORCE-2020 uses `dev` and `dev_gpt4ts` for validation.

```text
well_dataset/
├── facies/
│   ├── train_gpt4ts/
│   ├── val_gpt4ts/
│   └── test_gpt4ts/
├── FORCE-2020/
│   ├── train_gpt4ts/
│   ├── dev_gpt4ts/
│   └── test_gpt4ts/
├── geolink/
│   ├── train_gpt4ts/
│   ├── val_gpt4ts/
│   └── test_gpt4ts/
└── SEAM/
    ├── train_gpt4ts/
    ├── val_gpt4ts/
    └── test_gpt4ts/
```

Each split directory contains one labeled CSV per well. To use a user-defined train/validation or fold split, pass both `--train_dir` and `--val_dir`; those directories are read directly and are supported for one dataset per run.

## 🚅 Training


```bash
python train_well_log.py train \
    --exp_name geomind_kdd27_facies \
    --model qwen3-4b \
    --model_name gpt4ts \
    --datasets facies \
    --gpus 4 \
    --nodes 1
```

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@article{cheng2026geomind,
  title={GeoMind: An Agentic Workflow for Lithology Classification with Reasoned Tool Invocation},
  author={Cheng, Mingyue and Zhou, Yitong and Wang, Jiahao and Mao, Qingyang and Liu, Qi},
  journal={arXiv preprint arXiv:2604.21501},
  year={2026}
}
```
