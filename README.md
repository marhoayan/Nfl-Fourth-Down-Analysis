# Nfl-Fourth-Down-Analysis

## Dan Campbell's Vision: 4th Down Analytics Breakdown
A Distributed PySpark Pipeline for Predicting NFL 4th-Down Decisions
DS/CMPSC 410 — Pennsylvania State University, Fall 2025
Team BDE (Big Data Energy): Rishi Nair, Chaoping Li, Oghenemarho Ayanruoh

## Overview
This project investigates which game-state factors drive an NFL team's decision to **go for it**, **punt**, or **kick a field goal** on 4th down — a decision that has become one of the most debated topics in football analytics, popularized in part by Detroit Lions head coach Dan Campbell's aggressive fourth-down tendencies.

Using 25 seasons of play-by-play data, the project builds a distributed PySpark pipeline to clean and engineer features from ~90,000 4th-down plays, then trains a Spark MLlib logistic regression model to predict the binary decision of **GO vs. NOT-GO** based on the game situation at the time of the play.

**Research question:** Given game-situation factors (distance to go, field position, score differential, quarter), can we predict whether a team will go for it on 4th down?

## Methods

### Data Integration
- Loaded 25 full seasons (1999–2024) of play-by-play data into PySpark
- Filtered to isolate valid 4th-down plays only
- Removed penalties, no-plays, QB kneels, and QB spikes to ensure clean decision labels
- Standardized schema across seasons (older seasons had inconsistent formatting)

### Decision & Success Labeling
Each play was assigned a `decision` label based on play type:

```
decision =
    "go"    if play_type ∈ {run, pass}
    "punt"  if play_type == punt
    "fg"    if play_type == field_goal
```

A `success` flag was then computed per decision type:

```
success = 1  if decision == "go"   AND yards_gained ≥ ydstogo
success = 1  if decision == "fg"   AND field_goal_result == "made"
success = 1  if decision == "punt" AND punt_inside_twenty == True
success = 0  otherwise
```

### Feature Engineering
Four interpretable, football-aware features were selected for modeling:

| Feature | Description |
|---|---|
| `ydstogo` | Difficulty of conversion (yards needed) |
| `yardline_100` | Field position (distance from opponent end zone) |
| `score_differential` | Game-state pressure |
| `quarter` | End-game aggressiveness |

Categorical buckets (distance, field position, score) were also engineered for exploratory analysis, though the model itself uses the four continuous/ordinal features above.

### Model: Logistic Regression
The model predicts the probability of a "GO" decision as a binary classification:

```
p(GO | x) = σ(w·x + b),   x = [yardline_100, ydstogo, score_differential, quarter]
```

Logistic regression was chosen because:
- The 4th-down decision is fundamentally binary (go / not go)
- Coefficients directly show the **direction and magnitude** of each feature's influence, which matters for interpretability
- It scales efficiently on Spark MLlib and retrains quickly — important for repeated runs during the cluster scaling experiments
- Probability outputs `p(GO)` are useful for plotting decision curves

### Distributed Processing with Spark
- Spark DataFrames used for all transforms and feature engineering
- `VectorAssembler` used to combine features into a single vector column for MLlib
- Model training and evaluation repeated across multiple partition settings as part of the scaling experiments below

## Dataset
- **Source:** [nflverse / nflfastR](https://github.com/nflverse/nflfastR) public play-by-play repository, with supplementary game metadata from [nflreadr](https://github.com/nflverse/nflreadr)
- **Coverage:** 1999–2024 (25 seasons)
- **Raw size:** ~1.2–1.5 million plays, 3–5 GB as CSV
- **After filtering:** ~70,000–90,000 4th-down plays, reduced to ~1.5 GB in Parquet
- **Format:** Structured tabular data — numeric, categorical, and Boolean fields, including time-based (quarter, game clock) and spatial (yardline, field position) features

### Data Challenges
- Missing values on EPA, win probability, drive info, and down/distance for penalized or aborted plays
- Inconsistent formatting across older seasons
- Severe class imbalance — GO attempts are rare relative to punts and field goals
- Large data volume requiring distributed processing for efficient ETL and repeated joins across play-by-play, games, and teams tables

## Key Findings

### Model Performance
Evaluated on a held-out test split (70/30):

| Metric | Value |
|---|---|
| Accuracy | 0.873 |
| GO-class precision | 0.675 |
| GO-class recall | 0.261 |

**Confusion Matrix (GO vs. NOT-GO)**

| | Predicted NOT-GO | Predicted GO |
|---|---|---|
| **Actual NOT-GO** | 24,316 | 536 |
| **Actual GO** | 3,155 | 1,116 |

The model is highly accurate overall but this is driven almost entirely by its strength on the majority (NOT-GO) class. Recall on GO decisions is low (0.261) — the model misses roughly 3 out of 4 actual go-for-it decisions, a direct consequence of class imbalance in the training data.

### Feature Importance
Ranked by absolute logistic regression coefficient magnitude:

1. **quarter** (~0.57) — by far the strongest predictor; end-game situations heavily influence aggressiveness
2. **ydstogo** (~0.19)
3. **score_differential** (~0.07)
4. **yardline_100** (~0.02) — field position had the weakest individual influence

### Data Distribution Insights
- 4th-down attempts cluster around midfield to the long-field-goal range (40–80 yards from the opponent's end zone), consistent with teams avoiding 4th-down decisions deep in their own territory
- Yards-to-go is heavily right-skewed — most 4th downs occur in short-yardage situations (0–5 yards), explaining why go-for-it attempts, when they happen, tend to be low-risk conversions

## ICDS / Roar-Collab Cluster Utilization
This project required Penn State's Institute for Computational and Data Sciences (ICDS) Roar-Collab cluster due to:

- **Data volume & complexity:** 25 seasons of play-by-play data with hundreds of columns per play, multiple heavy transformation steps (filtering, feature engineering, `VectorAssembler`, repeated ML training)
- **Local resource limits:** repeated shuffles, repartitions, and model fits on this dataset are impractical on a typical laptop and prone to crashing local Spark sessions
- **Scaling experiments:** the project required timing runs across different partition counts, which would be prohibitively slow to run end-to-end locally

**Usage breakdown:**
- **Interactive Jupyter (8 cores):** data cleaning, feature engineering, and all visualizations
- **Cluster-mode execution:** one distributed Spark job submitted via `spark-submit`, containing three scaling experiments (8, 16, and 32 partitions), each measuring shuffle time, model training time, and evaluation time
- Multiple interactive validation runs on the Jupyter server prior to the full cluster-mode job

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Model | Logistic Regression (Spark MLlib) |
| Max iterations | 50 |
| Regularization | None (`regParam=0.0`, `elasticNetParam=0.0`) |
| Train/test split | 70% / 30% (seed=42) |
| Partition settings tested | 8, 16, 32 |
| Cluster | Roar-Collab (Slurm-managed) |

## Repository Structure
```
fourth-down-analytics/
├── README.md
├── src/
│   └── Fourth_Down_Cluster.py       # Full PySpark ETL, feature engineering, and modeling pipeline
├── report/
│   ├── DS410_Project_Report.pdf     # Final written report
│   └── Project_Presentation.pdf     # Slide deck
└── results/
    ├── confusion_matrix.png
    ├── feature_importance.png
    └── scaling_experiment_log.csv   # Timing results across 8/16/32 partitions
```

## Requirements
```
pip install pyspark pandas matplotlib seaborn scikit-learn
```
**Environment:** Requires access to a Spark cluster (or local Spark install) for full-scale runs. Developed and tested on Penn State's Roar-Collab cluster (Slurm-managed).

## How to Run

**1. Interactive / local testing** (validates the pipeline logic on a subset of data):
```bash
python Fourth_Down_Cluster.py
```
This defaults to 32 partitions if no argument is passed.

**2. Cluster-mode scaling experiment** (submits a distributed Spark job and specifies partition count):
```bash
spark-submit Fourth_Down_Cluster.py 16
```
Repeat with `8`, `16`, and `32` as the partition argument to reproduce the scaling experiment results.

**3. Outputs:**
- Cleaned 4th-down data: `PBP_2020_2024_4th_clean.parquet`
- Model predictions: `GO_model_predictions.parquet`
- Console output includes decision counts, success rates by bucket, test accuracy, and scaling experiment timing

## Limitations
- Severe class imbalance limits the model's ability to correctly identify GO decisions (recall of only 0.261 on the minority class)
- Logistic regression assumes linear relationships between features and the log-odds of the decision — may not capture more complex coaching heuristics
- Feature set is intentionally minimal (4 features) for interpretability, at the cost of predictive power
- No coach-specific or team-specific tendencies included, despite the project's framing around individual coaching aggressiveness (e.g., Dan Campbell)

## Future Work
- Address class imbalance via oversampling (SMOTE), class weighting, or threshold tuning
- Incorporate richer features: win probability, coach-specific tendencies, personnel groupings, and historical team behavior
- Compare logistic regression against tree-based models (Random Forest, Gradient-Boosted Trees) available in Spark MLlib
- Extend scaling experiments to more partition/executor configurations to build a fuller performance profile
- Build team- and coach-level dashboards comparing actual vs. optimal 4th-down decision-making

## Credit
- **Chaoping Li:** Conceptualization, Methodology, Software, Data curation
- **Oghenemarho Ayanruoh:** Data acquisition, PySpark preparation pipeline, ICDS/Roar-Collab cluster scaling experiments, Writing (original draft), Visualization, Investigation
- **Rishi Nair:** Supervision, Validation, Writing (review and editing)

## References
- nflverse / nflfastR play-by-play data (1999–2024). [github.com/nflverse/nflfastR](https://github.com/nflverse/nflfastR)
- nflreadr dataset utilities. [github.com/nflverse/nflreadr](https://github.com/nflverse/nflreadr)
