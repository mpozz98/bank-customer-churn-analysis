# Bank Customer Churn — Analysis and a Lesson in Target Leakage

Predicting which retail-banking customers will churn — and finding out why the first
answer was wrong.

**[→ Read the notebook](notebooks/churn_analysis.ipynb)**

---

## The short version

A retail bank has a 30% churn rate across 2,996 customers. The task: identify who leaves,
and build a model the retention team can act on.

The first modelling pass looked encouraging — gradient boosting reached **0.646 ROC-AUC**.
But logistic regression scored **0.502**, dead-on chance, and every feature's correlation
with churn was below 0.035. Tree models finding structure that is invisible to every other
measurement is not a subtle interaction; it usually means a feature encodes the answer.

It did. The data-cleaning step had imputed missing values with a **mean grouped by the
target**:

```python
df[col] = df.groupby("churn")[col].transform(lambda x: x.fillna(x.mean()))
```

Churned and retained customers have different means, so each group received a different
fill value. Those two constants became a perfect churn label for the 13% of rows that had
been missing. Trees split on them immediately.

With imputation moved inside the pipeline and fitted per fold:

| Model | With leakage | Corrected | Inflation |
|---|---|---|---|
| Dummy (stratified) | 0.504 | 0.504 | — |
| Logistic Regression | 0.502 | 0.502 | 0.001 |
| Random Forest | 0.610 | **0.540** | 0.070 |
| Gradient Boosting | 0.646 | **0.527** | **0.119** |

*5-fold stratified cross-validation, ROC-AUC.*

Gradient boosting lost 0.12 AUC. Nothing beats 0.54. **These features do not predict churn** —
and a model shipped from the leaked file would have validated at 0.65 and performed at
roughly 0.50 in production, after the retention budget had been committed.

## Findings

**No segment is bleeding customers.** Churn sits between 28% and 34% in every product,
demographic and tenure band. The widest gap is divorced (34.2%) versus single (28.7%)
customers — 5.5pp on 269 people, inside sampling noise. There is no segment worth targeting.

**The customer snapshot is the wrong data.** Age, income, savings, credit score, loan amount
and tenure describe who a customer *is*, not what they have been *doing*. Churn is a
behavioural event and it shows up in behavioural data: transaction frequency and recency,
balance trend across quarters, declining product usage, complaints, service-channel contacts,
competitor direct debits. None of that is in this table.

**Recommendation:** instrument the behavioural events before modelling again. No amount of
tuning recovers signal that was never collected.

## Method notes

- **Imputation belongs inside the pipeline.** Any transform fitted on the full dataset —
  imputers, scalers, encoders, resamplers — leaks across the CV split. This one leaked the
  target directly, because it was grouped by it.
- **A baseline is a diagnostic, not a formality.** The dummy classifier and the linear model
  are what exposed the boosting score. Reported alone, gradient boosting looked like a win.
- **Interrogate good results as hard as bad ones.** 0.65 was the number I wanted, which is
  exactly why it needed checking.
- ROC-AUC over accuracy: the classes are imbalanced 30/70, and the business need is to
  *rank* customers by risk rather than apply a hard cut-off.

## Repository

```
├── notebooks/churn_analysis.ipynb    # full analysis, outputs included
├── data/                             # cleaned dataset (2,996 customers)
└── requirements.txt
```

## Running it

```bash
git clone https://github.com/mpozz98/bank-customer-churn-analysis.git
cd bank-customer-churn-analysis
pip install -r requirements.txt
jupyter notebook notebooks/churn_analysis.ipynb
```

## Stack

`pandas` · `scikit-learn` · `matplotlib` · `seaborn`

---

Part of a data-analytics portfolio built during an AI/Data Science bootcamp.
