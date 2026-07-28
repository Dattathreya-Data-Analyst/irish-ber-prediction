#  Predicting Building Energy Rating Bands of Irish Dwellings

**MSc Data Analytics — National College of Ireland, 2026**

A machine learning pipeline that predicts the BER energy rating 
band (A–B / C–D / E–G) of Irish residential dwellings using real 
national SEAI certificate data — without requiring an on-site 
assessment visit.

---

##  Project Overview

Ireland's Climate Action Plan targets 500,000 home energy 
retrofits by 2030. BER bands decide who qualifies for retrofit 
grants and green mortgages — but a full assessment costs 
€100–150 per visit. This model pre-screens homes from existing 
data at near-zero cost.

---

##  Results

| Model | Accuracy | F1 (macro) | ROC-AUC |
|---|---|---|---|
| **XGBoost ** | **0.829** | **0.725** | **0.935** |
| Random Forest | 0.824 | 0.684 | 0.930 |
| Logistic Regression | 0.766 | 0.654 | 0.918 |

**Validated with:** Stratified 5-fold CV (XGBoost: 0.717 ± 0.007) 
and bootstrap 95% CI — non-overlapping with Random Forest, 
confirming the result is statistically meaningful.

---

##  SHAP Explainability

Top predictors by mean absolute SHAP value:
1. Wall U-value
2. Window U-value
3. Ground floor area
4. Roof U-value
5. Floor U-value

The model learned real building physics — not spurious 
correlations. Heat-loss quantities dominate, consistent with 
SEAI's own BER methodology.

---

##  Figures

### Class Distribution
![Class Distribution](figures/class_distribution.png)

### Model Comparison
![Model Comparison](figures/model_comparison.png)

### Confusion Matrix — XGBoost
![Confusion Matrix](figures/confusion_matrix.png)

### SHAP Feature Importance
![SHAP Summary](figures/shap_summary.png)

---

##  Dataset

**Filtered Irish EPC (BER) Dataset** — Raushan et al. (2024),
published on Mendeley Data (TU Dublin), derived from SEAI's 
national BER register.

🔗 https://data.mendeley.com/datasets/hxpmt994js/1

**To use:**
1. Download the dataset from the link above
2. Place the CSV in the `data/` folder
3. Update `DATA_PATH` in `src/analysis.py`
4. Run `python src/analysis.py`

---

##  How to Run

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the pipeline
```bash
python src/analysis.py
```

**Runtime:** ~15–20 minutes (CV + bootstrap on 61,783 rows)

**Outputs:**
- `figures/` — 4 PNG charts
- `results/metrics.csv` — model performance table
- `results/summary.txt` — full results summary

---

##  Pipeline 
Raw CSV (61,783 rows, 215 columns)
↓
Clean & encode (impute, one-hot encode, strip whitespace)
↓
Feature matrix (98 features — BerRating/CO2Rating excluded)
↓
Train 3 classifiers (80/20 stratified split)
↓
Evaluate (accuracy, macro-F1, ROC-AUC)
↓
Validate (5-fold CV + bootstrap CI)
↓
Explain (SHAP TreeExplainer on XGBoost)
↓
Save figures + results

---

##  Tech Stack

- **Python** — core language
- **Pandas / NumPy** — data processing
- **Scikit-learn** — Logistic Regression, Random Forest, CV
- **XGBoost** — best performing classifier
- **SHAP** — explainability
- **Matplotlib / Seaborn** — visualisation

---

##  Ethics

This model is intended for **grant-targeting only**.

Risks identified:
- **Downstream discrimination** — older homes (disproportionately 
  lower-income households) could be penalised by insurers/lenders
- **Quasi-identification** — county + dwelling type + era 
  combinations could re-identify rural properties

Deployment must be restricted to public-information and 
grant-targeting use cases — never insurance underwriting 
or credit scoring.

---

##  Key References

1. Raushan et al. — *Filtered Irish EPC Dataset*, 
   Energy and Buildings, 2024
2. Chen & Guestrin — *XGBoost*, KDD 2016
3. Lundberg & Lee — *SHAP*, NeurIPS 2017
4. Barocas & Selbst — *Big Data's Disparate Impact*, 
   California Law Review, 2016
