<img src="assets/churnbot_icon.png" align="right" width="96">

# Project ChurnBot — Interpretable Customer Decision Intelligence

> A research-driven glass-box cascade for transparent customer decision modeling.

**ChurnBot** predicts bank term-deposit subscription using **GLASS**, a four-stage interpretable machine learning cascade.

**GLASS Architecture**

Logistic Regression → Symbolic Router → Explainable Boosting Machine → Arbiter

**Research objective:** Compare GLASS against a matched black-box cascade to quantify the tradeoffs between predictive performance, interpretability, and operational effectiveness.

**Research status:** Phase 1 complete · Phase 2 underway.

### [⬇️ Download executed notebooks (.zip)](https://github.com/HKtrill/ai-business-coach/releases/latest/download/executed_notebooks.zip)

**Tech Stack:**
<img src="https://cdn.simpleicons.org/python/3776AB" alt="Python" width="24"/> Python,
<img src="https://cdn.simpleicons.org/jupyter/F37626" alt="Jupyter" width="24"/> Jupyter,
<img src="https://cdn.simpleicons.org/sqlite/003B57" alt="SQLite" width="24"/> SQLite,
<img src="https://cdn.simpleicons.org/typescript/3178C6" alt="TypeScript" width="24"/> TypeScript,
<img src="https://cdn.simpleicons.org/react/61DAFB" alt="React" width="24"/> React,
<img src="https://cdn.simpleicons.org/nodedotjs/5FA04E" alt="Node.js" width="24"/> Node.js,
<img src="https://cdn.simpleicons.org/docker/2496ED" alt="Docker" width="24"/> Docker

**Author:** 👤 Phillip Harris

---

## ⚙️ Installation & Environment Setup

ChurnBot runs fully locally with no external services, API keys, or cloud dependencies.

For installation steps, OS-specific virtual environment commands, and hardware recommendations, see the **[Setup & Hardware Guide](documentation/setup_and_hardware.md)**.

---

## 📖 Synopsis

Project ChurnBot is a research-driven customer decision intelligence system built around interpretable cascade architectures. Rather than treating customer behavior as a single black-box prediction task, it decomposes decision-making into explicit stages that capture:

- linear effects
- interaction-driven symbolic rules
- nonlinear response curves
- selective routing and abstention
- confidence-weighted final arbitration

The primary architecture, **GLASS**, is the interpretable reasoning engine. Each stage has a distinct role, and a prediction can be traced through calibrated scores, symbolic routing decisions, additive feature effects, and final arbitration.

A structurally matched black-box cascade is developed alongside GLASS to measure the predictive cost, if any, of the interpretability constraint imposed at each stage. An optional local natural-language layer is planned for conversational interaction with predictions and explanations; it would sit outside, and remain independent of, the core decision pipeline.

The project therefore focuses on **traceability, abstention, model complementarity, and a controlled glass-box vs. black-box comparison**, not on predictive performance alone.

---

> ⚠️ **Research Status & Dataset Audit Notice**
>
> ChurnBot is under active research. Phase 1, the implementation and validation of both cascades on the **UCI Bank Marketing term-deposit dataset**, is complete (see **Phase 1 Status** below). Phase 2 research follows before the architecture is transferred back to customer-churn modeling.
>
> Leakage and temporal-validity auditing identified `duration`, `poutcome`, and `pdays` as unsuitable for deployment-realistic pre-contact prediction. The experiment therefore evaluates the harder task of estimating subscription likelihood before contact, without post-call or prior-campaign artifacts. These issues were surfaced through dataset auditing, interpretable modeling, and symbolic-rule diagnostics.
>
> Later audit passes tightened the **stage-to-stage contracts** and the **feature-research pipeline**:
>
> - every stage hands downstream stages out-of-fold (OOF) training predictions;
> - operating thresholds are selected on training data only;
> - every artifact carries split, index, and fold provenance that downstream stages verify before use;
> - learned feature transformations are fit on training rows only, and target-derived features are refit inside each CV fold.
>
> Full research status and dataset audit notes: **[Dataset Audit & Research Status](documentation/dataset_audit_and_research_status.md)**

---

## 🚨 Research Problem: The Interpretability–Performance Trade-off

Machine-learning systems often gain predictive flexibility by adopting model structures that are hard to inspect directly. A common deployment pattern is therefore to:

- train a high-capacity black-box model;
- apply post-hoc explanation tools such as SHAP or LIME;
- approximate the model's reasoning after training;
- accept reduced transparency in exchange for flexibility.

Project ChurnBot investigates a different question:

> **How much predictive performance is actually lost when interpretability is imposed as an architectural constraint rather than added after training?**

### ChurnBot Approach

Instead of relying on post-hoc approximation, GLASS builds interpretability into the inference architecture itself. Predictions are grounded in interpretable coefficients, explicit symbolic rules, additive shape functions, explicit routing states, and confidence-weighted arbitration that abstains when confidence is insufficient.

A matched black-box cascade removes these constraints stage by stage while keeping the same data, splits, feature contracts, and evaluation protocol. This lets the project measure the interpretability–performance trade-off directly rather than assume it.

---

## 🎯 Architecture: GLASS Cascade

**GLASS** stands for **Glass-box Layered Abstention-aware Scoring System**: a four-stage interpretable decision architecture designed to keep inference traceable. How competitive it remains against less constrained alternatives is the question the project tests.

```text
Stage 1: Calibrated Logistic Regression

  ↓ Captures global linear trends through interpretable coefficients
  ↓ Produces calibrated, out-of-fold training probabilities


Stage 2: GLASS Router

  ↓ Operates over binary predicate atoms derived from audited source features
  ↓ Searches a constrained symbolic rule space (RF-guided ordering,
    beam pruning, feasibility checks)
  ↓ Selects each pass's rule set with a set-aware ILP selector
    (union coverage, selected-set novelty, hard cardinality)
  ↓ Train-side routes come from an outer cross-fit, so every training
    row is routed by rules that never saw its label

  Pass 1: NOT_SUBSCRIBE
    ↓ Routes high-confidence non-subscriber regions
    ↓ Unresolved samples continue to Pass 2

  Pass 2: SUBSCRIBE
    ↓ Routes subscriber regions among the remainder
    ↓ Unresolved samples abstain


Stage 3: Explainable Boosting Machine

  ↓ Models nonlinear response curves through additive shape functions,
    with a limited number of pairwise interactions
  ↓ Out-of-fold probabilities; feature engineering refit per fold;
    OOF-gated, fold-nested calibration


Stage 4: GLASS Arbiter

  ↓ Receives aligned, verified Stage 1–3 outputs (out-of-fold on the
    training side, full-training refits on the test side)
  ↓ LR and EBM vote at Stage 4 cuts set for 70% training recall; the
    GLASS Router votes only on rows it routes, its evidence being the
    matched rule's positive rate against the training base rate
  ↓ Weights each vote by its margin from the voter's cut and a trust
    weight (inverse Brier blended with accuracy, training OOF)
  ↓ Predicts the side with the larger weighted confidence; abstains when
    it falls below a cut chosen on training rows


Customer-Level Prediction with Stage-by-Stage Traceability
```

Selector design: **[GLASS Router ILP Rule Selector](prototype/bank_pipeline/glass_pipeline/glass_router/ilp_rule_selector/documentation/selector_design.md)**

### Stage-Level Traceability

* **Logistic Regression:** direct coefficient inspection and calibrated linear scoring
* **GLASS Router:** explicit IF–THEN routing rules, pass-level decisions, and abstention behavior
* **EBM:** additive shape functions exposing nonlinear feature effects
* **GLASS Arbiter:** performance-weighted, margin-based voting with confidence-threshold abstention; every weight, cut, and abstention threshold is an inspectable scalar, and each decision decomposes into per-voter contributions

The goal is not simply to stack interpretable models. Each stage has a distinct decision role, and the cascade is evaluated through complementarity, disagreement, abstention behavior, and shared-failure reduction.

Some training-time components, such as Random Forest feature importance, guide symbolic rule discovery. Inference-time decisions remain traceable through calibrated scores, explicit rules, EBM effects, and GLASS Arbiter decisions.

---

## ⚖️ Black-Box Counterpart Cascade

The black-box cascade (**OPAQUE** in the Phase 2 research documentation) mirrors GLASS stage for stage. Each stage keeps its GLASS counterpart's inputs, split, folds, operating obligations, and evaluation protocol, and removes one interpretability constraint:

| Stage | GLASS | Black-box counterpart | Constraint removed |
| --- | --- | --- | --- |
| 1 | Calibrated Logistic Regression | Calibrated MLP | linearity |
| 2 | GLASS Router (symbolic rules) | Two-pass RF Router | explicit IF–THEN rules |
| 3 | Explainable Boosting Machine | XGBoost | additive structure |
| 4 | GLASS Arbiter (weighted confidence) | Meta-XGB (stacked XGBoost) | explicitly specified arbitration structure |

Stage 4 isolates the arbitration question. **Meta-XGB** receives exactly the same information channels as the GLASS Arbiter (the three stage probabilities and the router's Pass 1 / Pass 2 / abstain state) and nothing else: no raw features, labels, upstream thresholds, or test-derived values. The GLASS Arbiter combines these signals through an explicitly specified weighted-confidence structure with data-derived weights and thresholds; Meta-XGB learns the combination function from training data. The GLASS Arbiter's weighted score ranks rows but is not a calibrated probability.

### Shared evaluation protocol

- **One split:** both arms use the same `GLOBAL_SPLIT` (80/20, `random_state=42`). Every artifact records a split fingerprint that downstream stages recompute and validate.
- **One fold plan:** a shared stratified 5-fold partition drives Stage 2–3 cross-fitting in both arms and Meta-XGB's Stage 4 cross-fitting; Stage 1 uses a shared 10-fold partition. The GLASS Arbiter has no Stage 4 folds: its cuts, weights, and abstention threshold are derived from the full training-side OOF table.
- **Out-of-fold hand-offs:** each stage passes OOF training predictions downstream, and scores the held-out test rows with its full-training refit. In-sample predictions are kept for diagnostics only and are rejected by the Stage 4 loader.
- **Training-only configuration:** thresholds, calibration, trust weights, and abstention cuts are chosen on training data only, and the held-out test split is scored after configuration is frozen. Test-fitted thresholds may be recorded for reference but are never used operationally.
- **Shared Stage 4 contract:** `shared/stage4/` reads and validates both arms' Stage 1–3 artifacts with the same checks: split identity, row and index alignment, labels, fold provenance, OOF honesty, and router semantics.
- **Paired statistics (registered in PR 45):** Stage 4 and cascade comparisons follow the registered [comparison specification](prototype/bank_pipeline/research_logs/pr45/stage4_comparison_v1.json): paired, class-stratified bootstrap intervals on identical rows, Bonferroni-adjusted primary families, and verdicts against practical margins rather than an interval that merely excludes zero. Selective metrics are reported across a 10–100% coverage grid.

---

## 🧠 Core Thesis: Can Glass Boxes Compete with Black Boxes?

### Research Hypothesis

Carefully designed interpretable cascade architectures can approach or match black-box performance while keeping every stage transparent, particularly in structured decision domains such as subscription modeling and customer retention.

### How the Hypothesis Is Tested

- Stage-by-stage comparison against a structurally matched black-box counterpart under one shared protocol
- Threshold-free (ROC-AUC, PR-AUC) and operating-point (recall, precision, F2) metrics on identical held-out rows
- Abstention behavior compared at each arm's own training-selected configuration and, in Phase 3, at matched coverage levels
- Uncertainty reported through paired bootstrap intervals rather than point differences
- Full prediction traceability retained on the GLASS side through interpretable intermediate stages

The working view is that much of the perceived interpretability–performance trade-off comes from architectural choices rather than a fundamental limitation. The matched comparison is designed to confirm or refute that view.

---

## 🗣️ Planned Optional NLP Interface

ChurnBot is designed to support an optional natural-language interface for interacting with model outputs and explanations. It would let users:

1. submit natural-language queries;
2. route requests through the interpretable pipeline stages;
3. receive predictions together with the stage-level reasoning behind them.

Explanations would come from the pipeline's own interpretable outputs; the language layer would present them, not replace them.

---

## 🎯 Planned Interfaces

⚡ **Terminal Version (Lightweight)**  
For analysts and technical users who need fast inspection of rules, coefficients, and predictions.

📈 **Dashboard Version (Heavyweight)**  
For presentation-oriented workflows, with visualizations of:

- rule networks
- shape functions
- routing behavior
- model arbitration

Both versions are intended to run fully locally.

---

## 🔒 Privacy & Security: Local-First Philosophy

ChurnBot runs entirely locally with no cloud dependencies.

### Advantages
- No external data transfers
- No API fees or cloud subscriptions
- Full data sovereignty and compliance control
- No network latency or cloud downtime
- Auditable predictions and decision traces

Cloud-hosted black-box systems, by contrast, typically externalize both the model logic and the data handling.

---

## 💼 Intended Real-World Impact

### Business
- More precise targeting, with the potential to reduce acquisition and marketing spend
- Decision-making supported by transparent intervention logic
- No recurring cloud API costs
- Full organizational data control

### Security & Compliance
- Local data privacy
- Auditability for high-stakes decisions
- A deployment model suited to enterprise environments
- Inspectable reasoning to support explainable-AI requirements

---

## ✅ Phase 1 Status: Implementation and Validation

Phase 1 implemented, regenerated, and validated both cascades under frozen, pre-registered contracts.

- **Accepted baseline:** Stage 2 routers `c3_20261112_153333` (PR 38); Stages 1 and 3 `c4_20261115_204125`; Stage 4 arbiters and the 2×2 arbiter crossover `c5_20261116_153459`; reproduction and freeze `c6_20261116_194111` (PR 39).
- **Validation:** 3,390 fast, 110 real-data, and 11 slow tests passed; both cascade notebooks executed top to bottom in fresh kernels; the reproduction was deterministic (maximum numerical difference 0.0, with identical decisions, abstentions, routing, thresholds, and crossover results). PR 40 removed the recurring test-fixture warnings without suppression or behavior change.
- **Registered 2×2 crossover:** each Stage 4 arbiter is evaluated on each upstream cascade (four cells), so the two arbiters can be compared with the upstream cascade held fixed.
- **Records:** [PR 39 research log index](prototype/bank_pipeline/research_logs/pr39/README.md)

> **Evaluation scope:** Phase 1 results establish a reproducible comparative baseline under frozen experimental protocols. Because the test split was examined during earlier development, these findings are treated as descriptive. Independent evaluation on previously unexamined data remains necessary for stronger comparative conclusions.

---

## 🗺️ Research Roadmap

Phase 1 (cascade implementation and validation) is complete. Phase 2 organizes the research notebooks, investigates feature validity and training strategies, and produces optimized cascades. PR 45 froze the Phase 2 research baseline on the training rows: the six retained Stage 1–3 producers, with the original GLASS Arbiter formula and searched Meta-XGB, each issuing native full-coverage decisions. The **GLASS Linear Arbiter** (a regularized logistic model on log-odds voter-confidence signals) and the registered abstention policies were evaluated but not adopted, and neither baseline is deployment-validated. PR 46 froze full-coverage experimental references for GLASS and OPAQUE. Neither arm promoted review. PR 47 builds selective multi-model cascades, PR 48 prepares comparison-ready notebooks, and PR 49 consolidates the repository and assesses Phase 2 completion. PRs 50–52 cover controlled comparisons, standalone baselines and robustness. PR 53 prepares the publication exports.

See the detailed implementation and research roadmap: **[Research Roadmap](prototype/bank_pipeline/documentation/research_roadmap.md)**

---

## ⚠️ Limitations

- Dataset variability introduces generalization challenges
- Rule consolidation may require domain-specific threshold tuning
- The multi-stage cascade adds computational overhead
- Shape-function interpretation still requires statistical and domain expertise
- Results currently come from a single train/test split and seed; bootstrap intervals capture test-sampling uncertainty but not training variability
- OOF hand-offs reduce direct training leakage, but upstream model-selection or tuning decisions not fully nested within the outer folds may introduce training-side selection optimism
- The held-out test split was used during earlier development, so current results are descriptive; no independent evaluation dataset is currently available
- Every target-derived feature (two Stage 1 encodings and three Stage 2–3 sources) uses labels of later contacts under the random split (PR 42). Held-out labels never reach their own encodings, so the frozen results are valid random-split evidence, but not forward-in-time performance; past-only versions are evaluated in Phase 2
- The Stage 4 arbiters use different prediction mechanisms and threshold-selection procedures. Both select abstention cutoffs using retained F2, so threshold-dependent performance comparisons require matched-coverage evaluation.
- Training-side constraints, such as the Stage 4 coverage floor and Stage 2 routing obligations, are not guaranteed to hold on unseen data

---

## 📚 Dataset Sources & Citations

### **1) Bank Marketing – Term Deposit Subscription**

This project uses the **Bank Marketing** dataset for primary empirical evaluation.
The dataset is publicly available for research use via the UCI Machine Learning Repository.

**Dataset Source:**  
Moro, S., Rita, P., & Cortez, P. (2014).  
*Bank Marketing Dataset.*  
UCI Machine Learning Repository.  
DOI: https://doi.org/10.24432/C5K306

**Required Citation (Academic):**  
Moro, S., Laureano, R., & Cortez, P. (2011).  
*Using Data Mining for Bank Direct Marketing: An Application of the CRISP-DM Methodology.*  
In P. Novais et al. (Eds.), *Proceedings of the European Simulation and Modelling Conference – ESM’2011*,  
pp. 117–121, Guimarães, Portugal. EUROSIS.

Available at:  
- PDF: http://hdl.handle.net/1822/14838  
- BibTeX: http://www3.dsi.uminho.pt/pcortez/bib/2011-esm-1.txt

**Public Access:**  
- UCI Machine Learning Repository: https://archive.ics.uci.edu/ml/datasets/bank+marketing

---

### **2) IBM Telco Customer Churn Dataset (Exploratory / Feasibility)**

The IBM Telco Customer Churn dataset was used during early experimentation to validate
the feasibility of the glass-box cascade architecture. Results derived from this dataset
should be interpreted as **architectural validation**, not final performance claims.

Originally published by IBM as part of the **IBM Analytics Accelerator Catalog**.

**Original Source (IBM):**  
https://www.ibm.com/communities/analytics/watson-analytics-blog/guide-to-customer-churn-dataset/

**Public Mirrors:**  
- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn  
- OpenML: https://www.openml.org/d/42178

---

## 📂 Project Structure

> ⚠️ Partial overview; full structure documentation will follow the modular refactor and documentation cleanup.

```text
ai-business-coach/
├── assets/
├── documentation/                 setup guide, dataset audit & research status
└── prototype/
    └── bank_pipeline/
        ├── documentation/         research roadmap, notebook map
        ├── feature_research/      Feature Research (PR 42) and Training Research (PRs 43–45) notebooks, exploratory notebook, stage trainers
        ├── glass_pipeline/        GLASS cascade notebook and stages (GLASS Router, GLASS Arbiter)
        ├── blackbox_pipeline/     black-box cascade notebook and stages (RF Router, Meta-XGB)
        ├── shared/                stage I/O, Stage 3 and Stage 4 contracts, validation
        ├── notebook_packaging/    builds and verifies the executed-notebook archives
        ├── research_logs/         accepted research records, by PR
        └── tests/                 regression tests (incl. the ILP rule selector)
```

### Notebooks: source, executed copies and archives

| Form | Where | What it holds |
| --- | --- | --- |
| Tracked source notebook | in Git: `glass_pipeline/glass_cascade.ipynb`, `blackbox_pipeline/blackbox_cascade.ipynb`, `feature_research/feature_research.ipynb`, `feature_research/training_research.ipynb`, `feature_research/exploratory_feature_research.ipynb` | the code and Markdown; outputs are cleared, as a separate step, once a verified archive holds an accepted executed copy and the current outputs are preserved outside the repository |
| Executed copy | outside the repository, one file per accepted run (`<run_id>_<notebook>_executed.ipynb`; three early PR 42 copies have other names, listed in the notebook map) | the outputs of one fresh-kernel execution; its run's research record identifies it (by SHA-256 or run id) |
| Published archive | GitHub release assets | `executed_notebooks.zip`: the latest accepted executed copy of each notebook, at the ZIP root (original paths are recorded in `MANIFEST.json`; the download link is above). `prN_executed_notebooks.zip`: one PR's accepted runs, with run ids in the file names |

`python -m notebook_packaging` builds the archives from the accepted executions listed in `notebook_packaging/accepted_executions.json`. It copies the executed files unchanged and never moves or edits them. See the [notebook map](prototype/bank_pipeline/documentation/notebook_map.md), section 6.