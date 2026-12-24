# Consensus-Driven Multi-Tiered Machine Learning Framework for Marine Natural Product Lead Discovery

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-green.svg)](https://www.python.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aakilkhanemon/machine-learning-consensus-scoring-framework/blob/main/notebooks/consensus_lead_scoring_colab.ipynb)

<p align="center">
  <img src="assets/Workflow_Architecture.png" alt="Consensus Machine Learning Scoring Architecture" width="850">
</p>

Official implementation of the multi-criteria machine learning consensus scoring and lead prioritization architecture from:  
**"Consensus-Driven Multi-Tiered Machine Learning Framework for Marine Natural Product Lead Discovery Across Dual-Family Viral Ensembles"**  
*Mohammed Emon et al.*

---

## Algorithmic Architecture and Multi-Criteria Decision Logic

High-throughput virtual screening of structurally complex marine natural products (MNPs) frequently suffers from single-estimator bias, where static docking scores over-prioritize high-molecular-weight macrocycles despite pharmacokinetic or toxicological liabilities. This framework reconciles six orthogonal evaluation tracks across dual-family viral target ensembles (**SARS-CoV-2**; **Influenza A H5N1**) into a unified, dimensionless coordinate landscape ($S \in [0.00, 100.00]$):

1. **Tier 0: Ingestion, Directional Sign-Inversion and Feature Scaling (`src/normalizer.py`)**
   - **Spatial and Thermodynamic Tracks:** GNINA empirical Vina affinity ($\text{kcal/mol}$), GNINA 3D Convolutional Neural Network (CNN) pose probability ($0.00–1.00$), and induced-fit GBVI/WSA $\Delta G$ ($\text{kcal/mol}$).
   - **Pharmacokinetic and Phenotypic Tracks:** SwissADME/pkCSM composite ADME score, multi-organ toxicological safety hard-stop index (Ames, hERG I/II, GHS $\text{LD}_{50}$), and PASS antiviral bioactivity probability ($P_a > P_i$).
   - **Transformation:** Lower-is-better energetic metrics undergo directional sign inversion ($X'_i = -X_i$) prior to localized receptor-subgroup Min-Max normalization.

2. **Tier 1: Unsupervised Consensus Method — UCM (`src/consensus_engine.py`)**
   - **Formulation:** Evaluates an unweighted arithmetic mean across all $N = 6$ standardized descriptor tracks ($w_k = 16.67\%$ per domain) to eliminate single-predictor noise and establish an unbiased baseline stability index:
     $$S_{\text{UCM}} = \frac{1}{N} \sum_{k=1}^{N} S_k$$

3. **Tier 2: Supervised Consensus Method — SCM (`src/consensus_engine.py`)**
   - **Formulation:** Applies a biologically constrained linear combination allocating **65% weight to 3D structural engagement** and **35% weight to 2D ADMET/safety profiles**, followed by non-parametric hierarchical tie-breaking (`Receptor_ID` $\rightarrow$ `Supervised` $\rightarrow$ `Unsupervised`):
     $$S_{\text{SCM}} = 0.25 S_{\text{Vina}} + 0.20 S_{\text{CNN}} + 0.20 S_{\text{Induced}} + 0.12 S_{\text{ADME}} + 0.13 S_{\text{Tox}} + 0.10 S_{\text{PASS}}$$

4. **Tier 3: Perturbation Sensitivity Analysis - PSA (`src/consensus_engine.py`)**
   - Validates ranking robustness against heuristic weight drift by executing Monte Carlo / systematic $\pm 10\%$ weight perturbations and reporting Kendall's $\tau$ rank correlation stability.

---

## Quickstart

### 1. Install dependencies

```bash
conda env create -f environment.yml
conda activate consensus-scoring
```

### 2. Prepare screening data

```bash
ls data/raw/
```

Place your multi-track screening CSV matrices (e.g., `data/raw/sample_metrics.csv`) under `data/raw/` before scoring.

### 3. Configure and run consensus scoring

Edit `data/raw/sample_metrics.csv` (or pass your own CSV path) — set `Receptor_ID` and adjust consensus weights (`--w-struct`, `--w-admet`, `--perturb`, `--iter`) as needed:

```bash
python -m src.consensus_engine --input data/raw/sample_metrics.csv --output results/tables/ranked_leads.csv
```

### 4. Run notebooks or visualizer

```bash
cd notebooks
jupyter lab
```

Open `consensus_lead_scoring_colab.ipynb` to inspect the walkthrough, or export plots via `python -m src.visualizer --dpi 600 --format png`.

---

## Directory Layout

```text
├── assets/                 # Workflow and consensus architecture diagrams
├── data/
│   ├── raw/                # Input multi-track screening matrices (CSV)
│   └── processed/          # Normalized and ranked consensus lead tables
├── notebooks/
│   └── consensus_lead_scoring_colab.ipynb  # Interactive Google Colab notebook
├── src/
│   ├── __init__.py
│   ├── normalizer.py       # Directional sign inversion and Min-Max scaling
│   ├── consensus_engine.py # UCM/SCM scoring, tie-breaking and sensitivity audit
│   └── visualizer.py       # Pareto and sensitivity plots
├── results/
│   ├── figures/            # Exported tiff figures
│   └── tables/             # Exported ranked lead tables
├── CITATION.cff            # Academic citation metadata
├── environment.yml         # Reproducible Conda environment
├── LICENSE                 # Strict License
└── README.md               # Repository documentation
```

---

## Citation

If you use this consensus scoring framework in your research, please cite:

```bibtex
@software{emon2026consensus,
  author       = {Emon, Mohammed and Papakonstantinou, Eleni and Vlachakis, Dimitrios},
  title        = {{Consensus-Driven Multi-Tiered Machine Learning Framework for Marine Natural Product Lead Discovery Across Dual-Family Viral Ensembles}},
  year         = {2026},
  version      = {1.0.0},
  url          = {[https://github.com/aakilkhanemon/machine-learning-consensus-scoring-framework](https://github.com/aakilkhanemon/machine-learning-consensus-scoring-framework)}
}"
