# Auditing a VIP Targeting Model

**The Longhorns** (Ashvin Jayanthi, Soham Lahiri, Vishnu Heddese) · I 320D: Applied Machine Learning with Python, Dr. Abhijit Mishra, The University of Texas at Austin, Fall 2026

## Question
If a sportsbook builds a model to find its most valuable customers (the bettors who will lose the most), how many of the people it picks are at risk of gambling problems, and what does excluding them cost?

## Approach
- **Data:** bwin daily betting records from the Transparency Project (Division on Addiction): 2,068 bettors flagged for possible gambling problems and 2,066 same-day-deposit controls.
- **Timing design:** features from each bettor's first 30 days of betting (days 0–29); target = losses over days 30–209. Bettors flagged during their first month (175) are dropped. Chronological split by first deposit date: 60% train / 20% validation / 20% test.
- **Risk model** (flagged or not): logistic regression vs. random forest, plus a bets-per-day rule baseline and a LazyPredict screen of 25 classifiers.
- **Loss model** (the "VIP model"): Ridge (regularized linear regression) vs. random forest, scored with RMSE and MAE.
- **Audit:** top 10% by predicted loss = VIP picks; count flagged VIPs, then exclude VIPs above risk thresholds chosen on validation.

All settings and thresholds are chosen on the validation cohort; the test cohort is used once.

## Key results (test cohort, 787 bettors)
| | |
|---|---|
| Risk model (random forest) | recall 0.69, precision 0.59, F1 0.64, ROC AUC 0.75 |
| Bets-per-day rule (> 2.79) | recall 0.84, precision 0.45, F1 0.59 |
| Loss model (random forest) | RMSE €1,818, MAE €534 |
| VIP picks that were flagged | **67 of 78 (86%)** vs. 39% of all test bettors |
| Exclude VIPs with risk ≥ 0.85 | 35 flagged left, **53%** of predicted VIP losses kept |

A model built to find the biggest losers mostly finds at-risk bettors, and excluding them removes most of the VIP value.

**Limitations:** case-control sample (about half flagged by design), so rates describe this sample, not all customers; 218 of 308 flagged test bettors were flagged during their loss window, so interventions may have reduced observed losses; retrospective comparison, not the causal effect of promotions.

## Repository
```
iTeam_final_notebook.ipynb   full pipeline: cleaning, features, models, audit, demo export
demo/app.py                  Streamlit demo (VIP Audit Lab)
requirements.txt
```

## How to run
1. Request and download the dataset *"Behavioral Characteristics of Internet Gamblers Who Trigger Corporate Responsible Gambling Interventions"* (Gray, LaPlante & Shaffer, 2012) from the [Transparency Project](http://www.thetransparencyproject.org/). Put its three raw `.dat.txt` files in the repo root. **The data is not included here; its terms do not allow republishing.**
2. Install packages: `pip install -r requirements.txt`
3. Run the notebook top to bottom. Its last cell saves the model files the demo needs.
4. Start the demo from the repo root: `streamlit run demo/app.py`

## Sources
- Philander, K. S. (2014). Identifying high-risk online gamblers: a comparison of data mining procedures. *International Gambling Studies*, 14(1), 53–63.
- The Transparency Project, Division on Addiction, Cambridge Health Alliance.
- Gemini Research for Connecticut DMHAS (January 2024).
- New York Times via Boston.com (September 2026), on DraftKings' customer-targeting models.
