# Classification Robuste en Environnement Critique
## Détection de Fraude Bancaire — Guide Complet

---

## Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn xgboost optuna shap statsmodels
```

## Dataset

Télécharger **creditcard.csv** depuis Kaggle :
→ https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Placer le fichier dans le même dossier que `fraud_classification_project.py`.

## Lancement

```bash
python fraud_classification_project.py
```

---

## Architecture du Projet

```
Étape 1 — EDA & Préparation
  ├── Vue d'ensemble (distribution classes, Amount, Time)
  ├── Feature Engineering (Hour, Amount_log, Amount_sqrt, V_mean, V_std, V_l2)
  ├── Matrice de corrélation
  ├── VIF (Variance Inflation Factor)
  └── SMOTE vs class_weight

Étape 2 — Modèles
  ├── LogReg ElasticNet  (baseline calibrée)
  ├── Random Forest      (+ matrice de proximité + outliers)
  └── XGBoost            (Optuna TPE + scale_pos_weight vs Focal Loss)

Étape 3 — Évaluation & Calibration
  ├── F1-Macro, AUPRC, MCC (pas d'Accuracy)
  ├── Courbes Precision-Recall
  ├── Reliability Diagrams (Isotonic + Platt Scaling)
  └── Matrices de confusion

Étape 4 — SHAP
  ├── Summary plot (global)
  ├── Bar importance
  ├── Waterfall (local — une fraude)
  └── Dependence plots (top 4 features)
```

## Figures Générées (15)

| # | Fichier | Contenu |
|---|---------|---------|
| 01 | `01_eda_overview.png` | Distribution classes, Amount, Time |
| 02 | `02_correlation_matrix.png` | Heatmap corrélations |
| 03 | `03_vif.png` | VIF par feature |
| 04 | `04_lr_coefficients.png` | Coefficients ElasticNet |
| 05 | `05_rf_proximity.png` | Matrice de proximité + outliers |
| 06 | `06_rf_feature_importance.png` | MDI Feature Importance RF |
| 07 | `07_optuna_convergence.png` | Historique Optuna (convergence) |
| 08 | `08_model_comparison.png` | Comparatif F1/AUPRC/MCC |
| 09 | `09_pr_curves.png` | Courbes Precision-Recall |
| 10 | `10_calibration_reliability.png` | Reliability Diagrams |
| 11 | `11_confusion_matrices.png` | Confusion matrices |
| 12 | `12_shap_summary_xgb.png` | SHAP beeswarm global |
| 13 | `13_shap_bar_xgb.png` | SHAP bar importance |
| 14 | `14_shap_waterfall_fraud.png` | SHAP waterfall (fraude locale) |
| 15 | `15_shap_dependence.png` | SHAP dependence top 4 |

---

## Choix Techniques — Justifications Clés

### Pourquoi pas l'Accuracy ?
Sur 284 000 obs. à 0.17% de fraudes, un modèle "naïf" qui prédit toujours Légitime obtient **99.83% d'accuracy** — il est inutile.

### Métriques retenues
- **F1-Macro** : équilibre précision/rappel sur *les deux* classes, sans favoritisme
- **AUPRC** : résiste au déséquilibre car insensible aux vrais négatifs (TN massifs)
- **MCC** : corrélation globale sur les 4 cases de la matrice (TP/TN/FP/FN)

### scale_pos_weight vs Focal Loss
| Critère | scale_pos_weight | Focal Loss |
|---------|-----------------|------------|
| Implémentation | 1 ligne | Custom gradient + hessien |
| Interprétation | Clair | Plus opaque |
| Robustesse | Stable | Sensible à γ |
| Focus exemples durs | Non | Oui (γ > 0) |
| Usage recommandé | Baseline | Données très bruitées |

### Matrice de Proximité RF
Deux observations sont "proches" si elles tombent dans la **même feuille terminale** dans un grand nombre d'arbres.
- **Score d'outlier** = 1 − (proximité moyenne avec les observations du même label)
- Un score élevé signifie que le modèle **hésite** sur ce point → cas ambigus, rares, ou bruités

---

## Résultats Attendus (ordre de grandeur)

| Modèle | F1-Macro | AUPRC | MCC |
|--------|----------|-------|-----|
| LR ElasticNet (cw) | ~0.93 | ~0.75 | ~0.86 |
| Random Forest | ~0.96 | ~0.86 | ~0.92 |
| XGBoost (SPW) | ~0.97 | ~0.87 | ~0.94 |
| XGBoost (Focal) | ~0.96 | ~0.85 | ~0.93 |

*Les valeurs exactes dépendent du split aléatoire.*
