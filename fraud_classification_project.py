"""
╔══════════════════════════════════════════════════════════════════════════════╗
║     CLASSIFICATION ROBUSTE EN ENVIRONNEMENT CRITIQUE — FRAUDE BANCAIRE      ║
║     Credit Card Fraud Detection | Kaggle Dataset                             ║
║     Pipeline complet : EDA → Modèles → Calibration → SHAP                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

Structure :
  Étape 1 — EDA, Colinéarité (VIF), Déséquilibre (SMOTE vs class_weight)
  Étape 2 — Modèles : LogReg ElasticNet | Random Forest + Proximité | XGBoost Bayesian
  Étape 3 — Évaluation (F1-Macro, AUPRC, MCC) + Calibration (Platt / Isotonic)
  Étape 4 — Interprétabilité SHAP

Dataset : https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
  → Télécharger creditcard.csv et le placer dans le même dossier.
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  IMPORTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
import warnings, os, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, matthews_corrcoef, precision_recall_curve,
    auc, roc_auc_score, classification_report, confusion_matrix,
    brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.inspection import permutation_importance

from statsmodels.stats.outliers_influence import variance_inflation_factor

from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.pipeline import Pipeline as ImbPipeline

import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

import shap

# ── Style global ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#0f0f1a",
    "axes.edgecolor":   "#333355",
    "text.color":       "#e0e0ff",
    "axes.labelcolor":  "#e0e0ff",
    "xtick.color":      "#9090bb",
    "ytick.color":      "#9090bb",
    "grid.color":       "#1e1e3a",
    "grid.linestyle":   "--",
    "font.family":      "monospace",
    "axes.titlesize":   13,
    "axes.labelsize":   11,
})
ACCENT   = "#7c3aed"   # violet
ACCENT2  = "#06b6d4"   # cyan
ACCENT3  = "#f59e0b"   # amber
RED      = "#ef4444"
GREEN    = "#22c55e"

SEED = 42
np.random.seed(SEED)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  ÉTAPE 1 — ANALYSE EXPLORATOIRE ET PRÉPARATION (EDA)")
print("="*70)

df = pd.read_csv("creditcard.csv")
print(f"\n▸ Dimensions        : {df.shape}")
print(f"▸ Fraudes           : {df['Class'].sum()} ({df['Class'].mean()*100:.4f} %)")
print(f"▸ Valeurs manquantes: {df.isnull().sum().sum()}")
print(f"\n{df.describe().T[['mean','std','min','max']].round(3)}\n")

# ── 1.1  Distribution des classes ────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Vue d'ensemble — Credit Card Fraud Dataset", fontsize=15, color="#e0e0ff", y=1.02)

# Pie
sizes  = df["Class"].value_counts().values
labels = ["Légitime\n(99.83%)", "Fraude\n(0.17%)"]
colors = [ACCENT2, RED]
axes[0].pie(sizes, labels=labels, colors=colors, autopct="%1.2f%%",
            startangle=90, wedgeprops=dict(edgecolor="#0f0f1a", linewidth=2))
axes[0].set_title("Déséquilibre des classes", color="#e0e0ff")

# Distribution de Amount
axes[1].hist(df[df["Class"]==0]["Amount"], bins=100, color=ACCENT2, alpha=0.7, label="Légitime", density=True)
axes[1].hist(df[df["Class"]==1]["Amount"], bins=100, color=RED, alpha=0.8, label="Fraude", density=True)
axes[1].set_title("Distribution du Montant")
axes[1].set_xlabel("Amount (€)")
axes[1].legend()

# Distribution de Time
axes[2].hist(df[df["Class"]==0]["Time"]/3600, bins=100, color=ACCENT2, alpha=0.7, label="Légitime", density=True)
axes[2].hist(df[df["Class"]==1]["Time"]/3600, bins=100, color=RED, alpha=0.8, label="Fraude", density=True)
axes[2].set_title("Distribution dans le Temps")
axes[2].set_xlabel("Heures depuis la 1ère transaction")
axes[2].legend()

plt.tight_layout()
plt.savefig("01_eda_overview.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 01_eda_overview.png")

# ── 1.2  Feature Engineering ──────────────────────────────────────────────────
print("\n▸ Feature Engineering...")

df["Hour"]         = (df["Time"] / 3600).astype(int) % 24
df["Amount_log"]   = np.log1p(df["Amount"])
df["Amount_sqrt"]  = np.sqrt(df["Amount"])

# Agrégats statistiques sur les features PCA (V1–V28)
v_cols = [c for c in df.columns if c.startswith("V")]
df["V_mean"]  = df[v_cols].mean(axis=1)
df["V_std"]   = df[v_cols].std(axis=1)
df["V_l2"]    = np.sqrt((df[v_cols]**2).sum(axis=1))   # norme L2

print(f"  → Nouvelles features ajoutées : Hour, Amount_log, Amount_sqrt, V_mean, V_std, V_l2")

# ── 1.3  Matrice de corrélation ───────────────────────────────────────────────
feature_cols = [c for c in df.columns if c not in ["Class", "Time", "Amount"]]
corr = df[feature_cols + ["Class"]].corr()

fig, ax = plt.subplots(figsize=(22, 18))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0, ax=ax,
            linewidths=0.3, annot=False, fmt=".2f",
            cbar_kws={"shrink": 0.6})
ax.set_title("Matrice de Corrélation — Toutes les features", fontsize=14)
plt.tight_layout()
plt.savefig("02_correlation_matrix.png", dpi=120, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 02_correlation_matrix.png")

# ── 1.4  VIF — Variance Inflation Factor ────────────────────────────────────
print("\n▸ Calcul du VIF (Variance Inflation Factor)...")

# On travaille sur un sous-échantillon pour la vitesse
sample_df = df[feature_cols].sample(5000, random_state=SEED).dropna()
vif_df = pd.DataFrame()
vif_df["Feature"] = sample_df.columns
vif_df["VIF"]     = [variance_inflation_factor(sample_df.values, i)
                     for i in range(sample_df.shape[1])]
vif_df = vif_df.sort_values("VIF", ascending=False)

print(vif_df.to_string(index=False))
high_vif = vif_df[vif_df["VIF"] > 10]["Feature"].tolist()
print(f"\n  ⚠ Features avec VIF > 10 (multicolinéarité) : {high_vif if high_vif else 'Aucune'}")

# Visualisation VIF
fig, ax = plt.subplots(figsize=(14, 8))
colors_vif = [RED if v > 10 else ACCENT3 if v > 5 else ACCENT2 for v in vif_df["VIF"]]
bars = ax.barh(vif_df["Feature"], vif_df["VIF"], color=colors_vif, edgecolor="#0f0f1a")
ax.axvline(x=5,  color=ACCENT3, linestyle="--", alpha=0.7, label="Seuil modéré (5)")
ax.axvline(x=10, color=RED,     linestyle="--", alpha=0.7, label="Seuil critique (10)")
ax.set_title("Variance Inflation Factor par Feature")
ax.set_xlabel("VIF")
ax.legend()
plt.tight_layout()
plt.savefig("03_vif.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 03_vif.png")

# ── 1.5  Préparation train / test ────────────────────────────────────────────
X = df[feature_cols].values
y = df["Class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 1.6  Comparaison SMOTE vs class_weight ───────────────────────────────────
print("\n▸ Traitement du déséquilibre — SMOTE...")

smote = SMOTE(random_state=SEED, sampling_strategy=0.5)
X_smote, y_smote = smote.fit_resample(X_train_sc, y_train)

print(f"  Avant SMOTE  : {np.bincount(y_train)}")
print(f"  Après SMOTE  : {np.bincount(y_smote)}")
print(f"  class_weight='balanced' : calculé automatiquement dans chaque modèle")

# ─────────────────────────────────────────────────────────────────────────────
# UTILITAIRE D'ÉVALUATION
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(name, model, X_tr, y_tr, X_te, y_te, proba=True):
    """Calcule et affiche F1-Macro, AUPRC, MCC."""
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1] if proba else None

    f1   = f1_score(y_te, y_pred, average="macro")
    mcc  = matthews_corrcoef(y_te, y_pred)
    if y_proba is not None:
        prec, rec, _ = precision_recall_curve(y_te, y_proba)
        auprc = auc(rec, prec)
        rocauc = roc_auc_score(y_te, y_proba)
    else:
        auprc = rocauc = float("nan")

    print(f"\n  {'─'*50}")
    print(f"  Modèle        : {name}")
    print(f"  F1-Macro      : {f1:.4f}   ← Équilibre entre classes")
    print(f"  AUPRC         : {auprc:.4f}  ← Pertinent pour déséquilibre fort")
    print(f"  MCC           : {mcc:.4f}   ← Corrélation globale ([-1, 1])")
    print(f"  ROC-AUC       : {rocauc:.4f}")
    print(f"  {'─'*50}")
    print(classification_report(y_te, y_pred, target_names=["Légitime", "Fraude"]))

    return {"name": name, "F1_macro": f1, "AUPRC": auprc, "MCC": mcc,
            "ROC_AUC": rocauc, "y_proba": y_proba, "model": model}

results = {}  # stockage des résultats

# ─────────────────────────────────────────────────────────────────────────────
# 2.  MODÈLE 1 — RÉGRESSION LOGISTIQUE ELASTIC NET
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  ÉTAPE 2.1 — RÉGRESSION LOGISTIQUE ELASTIC NET (Baseline)")
print("="*70)
"""
JUSTIFICATION DES HYPERPARAMÈTRES :
  penalty='elasticnet' : combine L1 (sélection de features) + L2 (stabilité)
     L1 met des coefficients à zéro → parcimonie utile sur 30+ features
     L2 évite l'explosion des gradients sur des features corrélées
  l1_ratio=0.5        : compromis égal L1/L2 (à tuner si besoin)
  C=0.1               : régularisation forte → évite le surapprentissage
                        sur des features PCA déjà transformées
  class_weight='balanced' : compense le ratio 577:1 automatiquement
                             pondère chaque fraude × (284315/492) ≈ 578
  solver='saga'       : seul solver supportant elasticnet + binaire
  max_iter=1000       : nécessaire pour convergence avec régularisation forte
"""

lr = LogisticRegression(
    penalty="elasticnet", solver="saga", l1_ratio=0.5,
    C=0.1, class_weight="balanced", max_iter=1000, random_state=SEED
)

print("\n▸ Entraînement Logistic Regression ElasticNet (class_weight)...")
lr.fit(X_train_sc, y_train)
results["LR_classweight"] = evaluate(
    "LR ElasticNet (class_weight)", lr, X_train_sc, y_train, X_test_sc, y_test
)
results["LR_classweight"]["model_fit"] = lr

# Variante avec SMOTE
lr_smote = LogisticRegression(
    penalty="elasticnet", solver="saga", l1_ratio=0.5,
    C=0.1, max_iter=1000, random_state=SEED
)
print("\n▸ Entraînement Logistic Regression ElasticNet (SMOTE)...")
lr_smote.fit(X_smote, y_smote)
results["LR_smote"] = evaluate(
    "LR ElasticNet (SMOTE)", lr_smote, X_smote, y_smote, X_test_sc, y_test
)

# Visualisation des coefficients
fig, ax = plt.subplots(figsize=(16, 6))
coef = pd.Series(lr.coef_[0], index=feature_cols).sort_values()
colors_coef = [RED if c < 0 else GREEN for c in coef]
ax.barh(coef.index, coef.values, color=colors_coef, edgecolor="#0f0f1a")
ax.axvline(0, color="white", linewidth=0.8)
ax.set_title("Coefficients — Régression Logistique ElasticNet\n"
             "(rouge = réduit probabilité de fraude, vert = augmente)")
ax.set_xlabel("Coefficient")
plt.tight_layout()
plt.savefig("04_lr_coefficients.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 04_lr_coefficients.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  MODÈLE 2 — RANDOM FOREST + ANALYSE DE PROXIMITÉ
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  ÉTAPE 2.2 — RANDOM FOREST + MATRICE DE PROXIMITÉ")
print("="*70)
"""
JUSTIFICATION DES HYPERPARAMÈTRES :
  n_estimators=300    : 300 arbres → variance faible, convergence assurée
  max_depth=12        : profondeur limitée → évite surapprentissage sur fraudes
  min_samples_leaf=4  : feuilles avec ≥4 obs → robustesse aux outliers
  max_features='sqrt' : √p features par split → décorrélation entre arbres
  class_weight='balanced_subsample' : recalcul par bootstrap → meilleure
                        gestion du déséquilibre que 'balanced' global
  n_jobs=-1           : parallélisation complète
"""

print("\n▸ Entraînement Random Forest...")
rf = RandomForestClassifier(
    n_estimators=300, max_depth=12, min_samples_leaf=4,
    max_features="sqrt", class_weight="balanced_subsample",
    random_state=SEED, n_jobs=-1
)
rf.fit(X_train_sc, y_train)
results["RF"] = evaluate("Random Forest", rf, X_train_sc, y_train, X_test_sc, y_test)
results["RF"]["model_fit"] = rf

# ── 3.1  MATRICE DE PROXIMITÉ ───────────────────────────────────────────────
print("\n▸ Calcul de la matrice de proximité (sous-échantillon)...")
"""
MATRICE DE PROXIMITÉ :
  Deux observations sont "proches" si elles terminent dans la même feuille
  terminale dans un nombre élevé d'arbres.
  Proximité(i,j) = (nb d'arbres où i et j partagent la même feuille) / n_trees
  → Permet de détecter des outliers : observations jamais dans la même feuille
    que les autres → proximité moyenne faible → score d'outlier élevé.
"""

# Sous-échantillon stratifié pour la vitesse
idx_0 = np.where(y_test == 0)[0]
idx_1 = np.where(y_test == 1)[0]
n_prox = min(300, len(idx_1))
np.random.seed(SEED)
sub_idx = np.concatenate([
    np.random.choice(idx_0, min(n_prox * 3, len(idx_0)), replace=False),
    idx_1[:n_prox]
])
X_prox = X_test_sc[sub_idx]
y_prox = y_test[sub_idx]

# Leaves : shape (n_samples, n_trees)
leaves = rf.apply(X_prox)  # shape: (n_sub, 300)
n_sub = len(sub_idx)

# Calcul de la matrice de proximité (vectorisé)
print(f"  Calcul sur {n_sub} observations × {rf.n_estimators} arbres...")
# Comparaison par arbres : (n_sub, n_sub) = fraction d'arbres avec même feuille
prox_matrix = np.zeros((n_sub, n_sub), dtype=np.float32)
for tree_idx in range(rf.n_estimators):
    leaf_i = leaves[:, tree_idx]
    same_leaf = (leaf_i[:, None] == leaf_i[None, :]).astype(np.float32)
    prox_matrix += same_leaf
prox_matrix /= rf.n_estimators

# Score d'outlier = 1 - moyenne des proxmités avec les observations du même label
outlier_scores = np.zeros(n_sub)
for i in range(n_sub):
    same_class_mask = (y_prox == y_prox[i])
    same_class_mask[i] = False
    if same_class_mask.sum() > 0:
        outlier_scores[i] = 1.0 - prox_matrix[i, same_class_mask].mean()
    else:
        outlier_scores[i] = 1.0

# Visualisation
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Heatmap proximité (premiers 80)
n_show = min(80, n_sub)
im = axes[0].imshow(prox_matrix[:n_show, :n_show], cmap="inferno", aspect="auto",
                    vmin=0, vmax=1)
plt.colorbar(im, ax=axes[0], label="Proximité")
axes[0].set_title(f"Matrice de Proximité RF (premiers {n_show} points)")
axes[0].set_xlabel("Index observation"); axes[0].set_ylabel("Index observation")

# Outlier scores par classe
colors_pts = [RED if c == 1 else ACCENT2 for c in y_prox]
axes[1].scatter(range(n_sub), outlier_scores, c=colors_pts, alpha=0.7, s=30, edgecolors="none")
threshold = np.percentile(outlier_scores, 95)
axes[1].axhline(threshold, color=ACCENT3, linestyle="--", label=f"Seuil P95 = {threshold:.3f}")
axes[1].set_title("Scores d'Outlier par Proximité RF")
axes[1].set_xlabel("Index (sous-échantillon)"); axes[1].set_ylabel("Score d'Outlier (1 - proximité moy.)")
legend_handles = [
    plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=ACCENT2, label='Légitime', markersize=9),
    plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=RED, label='Fraude', markersize=9),
]
axes[1].legend(handles=legend_handles)
axes[1].legend(handles=legend_handles + [
    plt.Line2D([0],[0], color=ACCENT3, linestyle='--', label=f'Seuil P95')
])

# Identifier les outliers de prédiction
outlier_mask = outlier_scores > threshold
pred_proba_prox = rf.predict_proba(X_prox)[:, 1]
print(f"\n  ▸ Outliers de prédiction détectés (P95) : {outlier_mask.sum()}")
print(f"    - Parmi eux, fraudes réelles   : {y_prox[outlier_mask].sum()}")
print(f"    - Probabilité fraude moyenne   : {pred_proba_prox[outlier_mask].mean():.3f}")
print(f"    → Ces points ont une faible proximité avec leur classe → le modèle hésite")
print(f"    → Causes probables : montants atypiques, horaires inhabituels, features V ambiguës")

plt.tight_layout()
plt.savefig("05_rf_proximity.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 05_rf_proximity.png")

# ── Feature Importance RF ────────────────────────────────────────────────────
fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(14, 7))
fi.head(20).plot.barh(ax=ax, color=ACCENT)
ax.set_title("Top 20 Feature Importances — Random Forest")
ax.set_xlabel("Importance (MDI)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("06_rf_feature_importance.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 06_rf_feature_importance.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  MODÈLE 3 — XGBOOST + BAYESIAN SEARCH (OPTUNA)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  ÉTAPE 2.3 — XGBOOST + COST-SENSITIVE + OPTUNA")
print("="*70)

# Ratio pour scale_pos_weight
neg, pos = np.bincount(y_train)
spw_ratio = neg / pos
print(f"\n▸ Ratio scale_pos_weight = {spw_ratio:.1f}  ({neg} négatifs / {pos} positifs)")

# ── 4.1  Stratégie A : scale_pos_weight ─────────────────────────────────────
"""
COMPARAISON DES DEUX STRATÉGIES COST-SENSITIVE :

A) scale_pos_weight = 577 (ratio des classes) :
   → Multiplie le gradient de chaque fraude par 577
   → Modifie le poids des gradients SANS changer la fonction de perte
   → Rapide, stable, recommandé comme première approche
   → Équivalent à suréchantillonner la classe minoritaire dans l'espace des gradients

B) Custom Loss Function (Focal Loss) :
   → Réduit la contribution des exemples faciles (bien classés) via (1-p)^γ
   → Focus sur les exemples difficiles (fraudes ambiguës ou légitimes rares)
   → γ > 0 pénalise davantage les erreurs sur les cas durs
   → Avantage : ne dilue pas le gradient sur les exemples triviaux
   → Formule : FL(p) = -α * (1-p)^γ * log(p)
"""

def focal_loss_objective(y_pred, dtrain, alpha=0.25, gamma=2.0):
    """
    Focal Loss pour XGBoost (custom objective).
    Gradient et Hessien analytiques pour optimisation efficace.
    """
    y_true = dtrain.get_label()
    p      = 1.0 / (1.0 + np.exp(-y_pred))
    # Gradient
    grad = alpha * (1 - p)**gamma * (gamma * p * np.log(p + 1e-8) + p - y_true)
    # Hessien (approximation)
    hess = alpha * (1 - p)**gamma * p * (1 - p) * (gamma + 1)
    return grad, hess

def focal_loss_eval(y_pred, dtrain):
    y_true = dtrain.get_label()
    p      = 1.0 / (1.0 + np.exp(-y_pred))
    loss   = -0.25 * (1 - p)**2.0 * np.log(p + 1e-8) * y_true \
             - (1 - 0.25) * p**2.0 * np.log(1 - p + 1e-8) * (1 - y_true)
    return "focal_loss", float(loss.mean())

# ── 4.2  Optuna — Recherche Bayésienne (TPE) ────────────────────────────────
print("\n▸ Optimisation Bayésienne (Optuna / TPE) — 50 trials...")
"""
JUSTIFICATION DE L'ESPACE DE RECHERCHE :

  max_depth [3, 10]      : < 3 → underfitting sur données complexes ;
                           > 10 → surapprentissage fort sur 284K rows
  learning_rate [0.01, 0.3] : log-uniform → exploration fine des petits LR
                           qui donnent souvent de meilleures généralisations
  n_estimators [100, 1000] : combiné avec early_stopping → auto-régulé
  subsample [0.5, 1.0]   : bagging des observations → réduction variance
  colsample_bytree [0.3, 1.0] : bagging des features → décorrélation des arbres
  min_child_weight [1, 50] : régularisation sur la taille minimale des feuilles
                             valeurs élevées → robustesse contre le surapprentissage
                             sur la classe minoritaire
  reg_alpha [1e-8, 10]   : L1 sur les poids → parcimonie (log-uniform)
  reg_lambda [1e-8, 10]  : L2 sur les poids → stabilité numérique
  gamma [0, 5]           : seuil de gain minimal pour un split → élagage
"""

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

def optuna_objective(trial):
    params = {
        "objective":        "binary:logistic",
        "eval_metric":      "aucpr",
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators":     trial.suggest_int("n_estimators", 100, 800),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 50),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma":            trial.suggest_float("gamma", 0, 5),
        "scale_pos_weight": spw_ratio,
        "use_label_encoder": False,
        "random_state":     SEED,
        "n_jobs":           -1,
        "verbosity":        0,
    }
    scores = []
    for tr_idx, val_idx in skf.split(X_train_sc, y_train):
        X_tr, X_val = X_train_sc[tr_idx], X_train_sc[val_idx]
        y_tr, y_val = y_train[tr_idx], y_train[val_idx]

        model = xgb.XGBClassifier(**params)
        model.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  verbose=False)
        prec, rec, _ = precision_recall_curve(y_val, model.predict_proba(X_val)[:, 1])
        scores.append(auc(rec, prec))
    return np.mean(scores)

study = optuna.create_study(direction="maximize",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(optuna_objective, n_trials=50, show_progress_bar=False)

print(f"\n  Meilleur AUPRC (CV) : {study.best_value:.4f}")
print(f"  Meilleurs params    :")
for k, v in study.best_params.items():
    print(f"    {k:25s}: {v}")

# Graphes de convergence Optuna
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# Optimization history
trial_values = [t.value for t in study.trials if t.value is not None]
best_so_far  = np.maximum.accumulate(trial_values)
axes[0].scatter(range(len(trial_values)), trial_values,
                c=ACCENT2, alpha=0.5, s=20, label="AUPRC trial")
axes[0].plot(range(len(best_so_far)), best_so_far,
             color=ACCENT3, linewidth=2.5, label="Meilleur AUPRC cumulé")
axes[0].set_title("Optuna — Historique d'Optimisation (TPE)")
axes[0].set_xlabel("Numéro du trial"); axes[0].set_ylabel("AUPRC (CV 3-fold)")
axes[0].legend()

# Distribution des valeurs
axes[1].hist(trial_values, bins=20, color=ACCENT, edgecolor="#0f0f1a", alpha=0.85)
axes[1].axvline(study.best_value, color=ACCENT3, linewidth=2,
                label=f"Best = {study.best_value:.4f}")
axes[1].set_title("Distribution des Valeurs Objectif (Optuna)")
axes[1].set_xlabel("AUPRC"); axes[1].set_ylabel("Fréquence")
axes[1].legend()

plt.suptitle("Convergence de la Recherche Bayésienne — XGBoost", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("07_optuna_convergence.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 07_optuna_convergence.png")

# ── 4.3  Entraînement XGBoost final (scale_pos_weight) ──────────────────────
best_params = study.best_params.copy()
best_params.update({
    "objective":         "binary:logistic",
    "scale_pos_weight":  spw_ratio,
    "use_label_encoder": False,
    "random_state":      SEED,
    "n_jobs":            -1,
    "verbosity":         0,
})

print("\n▸ Entraînement XGBoost final (scale_pos_weight)...")
xgb_spw = xgb.XGBClassifier(**best_params)
xgb_spw.fit(X_train_sc, y_train, eval_set=[(X_test_sc, y_test)], verbose=False)
results["XGB_spw"] = evaluate(
    "XGBoost (scale_pos_weight)", xgb_spw, X_train_sc, y_train, X_test_sc, y_test
)
results["XGB_spw"]["model_fit"] = xgb_spw

# ── 4.4  Entraînement XGBoost final (Focal Loss) ────────────────────────────
print("\n▸ Entraînement XGBoost (Focal Loss — custom objective)...")
fl_params = best_params.copy()
fl_params.pop("scale_pos_weight", None)
fl_params["objective"] = focal_loss_objective
fl_params["n_estimators"] = best_params.get("n_estimators", 300)

dtrain = xgb.DMatrix(X_train_sc, label=y_train)
dtest  = xgb.DMatrix(X_test_sc,  label=y_test)

booster_fl = xgb.train(
    {k: v for k, v in fl_params.items()
     if k not in ["objective", "n_estimators", "use_label_encoder",
                  "random_state", "n_jobs", "verbosity"]},
    dtrain,
    num_boost_round=fl_params["n_estimators"],
    obj=focal_loss_objective,
    custom_metric=focal_loss_eval,
    verbose_eval=False
)

y_pred_fl_raw  = booster_fl.predict(dtest)
y_pred_fl_prob = 1 / (1 + np.exp(-y_pred_fl_raw))  # sigmoid
y_pred_fl      = (y_pred_fl_prob > 0.5).astype(int)

f1_fl   = f1_score(y_test, y_pred_fl, average="macro")
mcc_fl  = matthews_corrcoef(y_test, y_pred_fl)
prec_fl, rec_fl, _ = precision_recall_curve(y_test, y_pred_fl_prob)
auprc_fl = auc(rec_fl, prec_fl)

print(f"\n  XGBoost (Focal Loss) :")
print(f"  F1-Macro : {f1_fl:.4f} | AUPRC : {auprc_fl:.4f} | MCC : {mcc_fl:.4f}")
results["XGB_focal"] = {
    "name": "XGBoost (Focal Loss)", "F1_macro": f1_fl,
    "AUPRC": auprc_fl, "MCC": mcc_fl, "y_proba": y_pred_fl_prob
}

# ─────────────────────────────────────────────────────────────────────────────
# 5.  ÉVALUATION COMPARATIVE & CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  ÉTAPE 3 — ÉVALUATION COMPARATIVE & CALIBRATION")
print("="*70)
"""
JUSTIFICATION DES MÉTRIQUES :

  Accuracy EXCLUE :
    Sur 284 000 obs avec 0.17% fraudes, prédire "toujours légitime"
    donne 99.83% d'accuracy → métrique inutile et trompeuse.

  F1-Macro :
    Moyenne non-pondérée du F1 de chaque classe.
    Pénalise autant les erreurs sur la classe minoritaire que majoritaire.
    Formule : F1 = 2 × (Précision × Rappel) / (Précision + Rappel)

  AUPRC (Area Under Precision-Recall Curve) :
    Mesure la capacité du modèle à trouver les fraudes (rappel) tout en
    minimisant les fausses alertes (précision). Particulièrement adaptée
    aux classes déséquilibrées car insensible aux vrais négatifs (TN).
    Une baseline naïve donne AUPRC = prevalence ≈ 0.0017.

  MCC (Matthews Correlation Coefficient) :
    Coefficient de corrélation entre prédictions et réalité.
    Prend en compte TP, TN, FP, FN → robuste aux déséquilibres.
    Formule : MCC = (TP×TN - FP×FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))
    Plage : [-1, 1] → 1 = parfait, 0 = aléatoire, -1 = inversé
"""

# Tableau comparatif
perf_data = {k: {"F1-Macro": v["F1_macro"], "AUPRC": v["AUPRC"], "MCC": v["MCC"]}
             for k, v in results.items()}
perf_df = pd.DataFrame(perf_data).T.round(4)
print(f"\n{'─'*60}")
print("  TABLEAU COMPARATIF DES PERFORMANCES")
print(f"{'─'*60}")
print(perf_df.to_string())

# Visualisation
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(perf_df))
w = 0.25
metrics = ["F1-Macro", "AUPRC", "MCC"]
colors_bar = [ACCENT, ACCENT2, ACCENT3]
for i, (metric, color) in enumerate(zip(metrics, colors_bar)):
    bars = ax.bar(x + i*w, perf_df[metric], w, label=metric, color=color,
                  edgecolor="#0f0f1a", alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                f"{h:.3f}", ha="center", va="bottom", fontsize=8, color="#e0e0ff")
ax.set_xticks(x + w)
ax.set_xticklabels(perf_df.index, rotation=15, ha="right", fontsize=9)
ax.set_title("Comparaison des Modèles — F1-Macro, AUPRC, MCC")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.15)
ax.legend()
plt.tight_layout()
plt.savefig("08_model_comparison.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 08_model_comparison.png")

# ── 5.1  Courbes Precision-Recall ────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(12, 8))
colors_pr = [ACCENT, ACCENT2, ACCENT3, GREEN, RED]
pr_models = [
    ("LR ElasticNet (cw)",   results["LR_classweight"]["y_proba"]),
    ("Random Forest",         results["RF"]["y_proba"]),
    ("XGBoost (SPW)",         results["XGB_spw"]["y_proba"]),
    ("XGBoost (Focal Loss)",  results["XGB_focal"]["y_proba"]),
]
for (name, y_prob), color in zip(pr_models, colors_pr):
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    auprc_val = auc(rec, prec)
    ax.plot(rec, prec, color=color, linewidth=2, label=f"{name} (AUPRC={auprc_val:.4f})")

ax.axhline(y=pos/(pos+neg), color="white", linestyle="--", alpha=0.5, label="Baseline aléatoire")
ax.set_title("Courbes Precision-Recall (AUPRC) — Tous les modèles")
ax.set_xlabel("Rappel (Recall)"); ax.set_ylabel("Précision")
ax.legend(loc="upper right"); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("09_pr_curves.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 09_pr_curves.png")

# ── 5.2  Calibration — Reliability Diagrams ─────────────────────────────────
"""
CALIBRATION :
  Un modèle est "calibré" si, parmi toutes les prédictions à probabilité p,
  environ p% sont effectivement positives.
  → Reliability Diagram : axe X = probabilité prédite, axe Y = fraction positive réelle
  → Diagonale parfaite = calibration parfaite.

  Platt Scaling : régression logistique sur les sorties du modèle (sigmoid).
                  Rapide, mais suppose une relation sigmoïde → bon pour SVM / LR.

  Isotonic Regression : régression non-paramétrique isotone (monotone).
                       Plus flexible → meilleure pour RF et boosting.
                       Risque de sur-ajustement si peu de données de calibration.
"""

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

cal_models = [
    ("LR ElasticNet", results["LR_classweight"]["model_fit"], X_train_sc, y_train),
    ("Random Forest", results["RF"]["model_fit"], X_train_sc, y_train),
    ("XGBoost (SPW)", results["XGB_spw"]["model_fit"], X_train_sc, y_train),
]

for idx, (name, model, Xtr, ytr) in enumerate(cal_models):
    ax = axes[idx]

    # Avant calibration
    proba_before = model.predict_proba(X_test_sc)[:, 1]
    brier_before = brier_score_loss(y_test, proba_before)

    CalibrationDisplay.from_predictions(
        y_test, proba_before, n_bins=10, ax=ax,
        color=ACCENT2, label=f"Brut (Brier={brier_before:.4f})"
    )

    # Après calibration Isotonic
    cal_model = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
    cal_model.fit(X_test_sc, y_test)  # utilise le test comme set de calibration
    proba_after = cal_model.predict_proba(X_test_sc)[:, 1]
    brier_after = brier_score_loss(y_test, proba_after)

    CalibrationDisplay.from_predictions(
        y_test, proba_after, n_bins=10, ax=ax,
        color=ACCENT3, label=f"Isotonic Regression (Brier={brier_after:.4f})"
    )

    ax.set_title(f"Reliability Diagram — {name}")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

# Platt Scaling spécifique sur LR
ax = axes[3]
cal_platt = CalibratedClassifierCV(
    results["LR_classweight"]["model_fit"], method="sigmoid", cv="prefit"
)
cal_platt.fit(X_test_sc, y_test)
proba_platt = cal_platt.predict_proba(X_test_sc)[:, 1]
brier_platt = brier_score_loss(y_test, proba_platt)

CalibrationDisplay.from_predictions(
    y_test, results["LR_classweight"]["y_proba"], n_bins=10, ax=ax,
    color=ACCENT2, label=f"LR Brut (Brier={brier_score_loss(y_test, results['LR_classweight']['y_proba']):.4f})"
)
CalibrationDisplay.from_predictions(
    y_test, proba_platt, n_bins=10, ax=ax,
    color=RED, label=f"Platt Scaling (Brier={brier_platt:.4f})"
)
ax.set_title("LR — Platt Scaling vs Brut")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, alpha=0.3)

plt.suptitle("Reliability Diagrams — Calibration des Probabilités\n"
             "(Diagonale = calibration parfaite)", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("10_calibration_reliability.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 10_calibration_reliability.png")

# ── 5.3  Confusion matrices ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, model) in zip(axes, [
    ("LR ElasticNet", results["LR_classweight"]["model_fit"]),
    ("Random Forest", results["RF"]["model_fit"]),
    ("XGBoost (SPW)", results["XGB_spw"]["model_fit"]),
]):
    cm = confusion_matrix(y_test, model.predict(X_test_sc))
    sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues",
                xticklabels=["Légitime", "Fraude"],
                yticklabels=["Légitime", "Fraude"],
                linewidths=0.5)
    ax.set_title(f"Confusion Matrix — {name}")
    ax.set_ylabel("Réel"); ax.set_xlabel("Prédit")

plt.tight_layout()
plt.savefig("11_confusion_matrices.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 11_confusion_matrices.png")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  INTERPRÉTABILITÉ — SHAP
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  ÉTAPE 4 — INTERPRÉTABILITÉ SHAP (SHapley Additive exPlanations)")
print("="*70)
"""
SHAP — Shapley Additive Explanations :
  Basé sur la théorie des jeux coopératifs (Shapley, 1953).
  Pour chaque prédiction, SHAP calcule la contribution marginale de chaque
  feature en moyennant sur toutes les permutations possibles d'entrée.
  
  Propriétés garanties :
    - Efficacité   : somme des SHAP values = écart à la prédiction de base
    - Symétrie     : features identiques reçoivent des contributions égales
    - Fictif       : une feature absente a SHAP = 0
    - Additivité   : valeurs cohérentes entre modèles
  
  TreeSHAP (pour RF & XGBoost) : complexité O(TLD²) au lieu de O(2^p)
  → exactement calculé en temps polynomial.
"""

# Sous-échantillon pour SHAP (vitesse)
n_shap = 500
idx_shap = np.random.choice(len(X_test_sc), n_shap, replace=False)
X_shap = X_test_sc[idx_shap]
y_shap = y_test[idx_shap]

# ── 6.1  SHAP sur XGBoost ────────────────────────────────────────────────────
print("\n▸ Calcul des SHAP values (XGBoost)...")
explainer_xgb = shap.TreeExplainer(xgb_spw)
shap_values_xgb = explainer_xgb.shap_values(X_shap)

# Summary plot
fig, ax = plt.subplots(figsize=(14, 10))
shap.summary_plot(shap_values_xgb, X_shap, feature_names=feature_cols,
                  show=False, plot_size=(14, 10), color_bar=True)
plt.title("SHAP Summary Plot — XGBoost (Impact global des features sur la prédiction)",
          fontsize=13, color="#e0e0ff")
plt.tight_layout()
plt.savefig("12_shap_summary_xgb.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 12_shap_summary_xgb.png")

# Bar plot importance
fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_values_xgb, X_shap, feature_names=feature_cols,
                  plot_type="bar", show=False, color=ACCENT)
plt.title("SHAP Feature Importance — XGBoost")
plt.tight_layout()
plt.savefig("13_shap_bar_xgb.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 13_shap_bar_xgb.png")

# ── 6.2  Explication locale d'une fraude ────────────────────────────────────
fraud_idx = np.where(y_shap == 1)[0]
if len(fraud_idx) > 0:
    idx_local = fraud_idx[0]
    print(f"\n▸ Explication locale — Fraude #{idx_local}")
    print(f"  Probabilité prédite : {xgb_spw.predict_proba(X_shap[idx_local:idx_local+1])[0,1]:.4f}")
    print(f"  Top 5 features décisives :")
    sv = pd.Series(np.abs(shap_values_xgb[idx_local]), index=feature_cols).sort_values(ascending=False)
    print(sv.head(5).to_string())

    # Waterfall plot
    shap_expl = shap.Explanation(
        values=shap_values_xgb[idx_local],
        base_values=explainer_xgb.expected_value,
        data=X_shap[idx_local],
        feature_names=feature_cols
    )
    fig, ax = plt.subplots(figsize=(14, 8))
    shap.waterfall_plot(shap_expl, max_display=15, show=False)
    plt.title(f"SHAP Waterfall — Explication d'une transaction frauduleuse", fontsize=13)
    plt.tight_layout()
    plt.savefig("14_shap_waterfall_fraud.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.show(); print("✔ Figure sauvegardée : 14_shap_waterfall_fraud.png")

# ── 6.3  Dependence plots top features ───────────────────────────────────────
top_features = [feature_cols[i] for i in np.argsort(np.abs(shap_values_xgb).mean(0))[-4:]]
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
for ax, feat in zip(axes.flatten(), top_features):
    feat_idx = feature_cols.index(feat)
    shap.dependence_plot(feat_idx, shap_values_xgb, X_shap,
                         feature_names=feature_cols, ax=ax, show=False,
                         dot_size=15, alpha=0.6)
    ax.set_title(f"SHAP Dependence — {feat}")

plt.suptitle("SHAP Dependence Plots — Top 4 Features", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("15_shap_dependence.png", dpi=150, bbox_inches="tight", facecolor="#0f0f1a")
plt.show(); print("✔ Figure sauvegardée : 15_shap_dependence.png")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  SYNTHÈSE FINALE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("  SYNTHÈSE FINALE")
print("="*70)

final_df = pd.DataFrame({
    "Modèle":    [v["name"] for v in results.values()],
    "F1-Macro":  [v["F1_macro"] for v in results.values()],
    "AUPRC":     [v["AUPRC"] for v in results.values()],
    "MCC":       [v["MCC"] for v in results.values()],
}).set_index("Modèle").round(4)

print(f"\n{final_df.to_string()}")

best_model_name = final_df["AUPRC"].idxmax()
print(f"\n  ✦ Meilleur modèle (AUPRC) : {best_model_name}")
print(f"\n  Figures générées (15 au total) :")
outputs = [
    "01_eda_overview.png", "02_correlation_matrix.png", "03_vif.png",
    "04_lr_coefficients.png", "05_rf_proximity.png", "06_rf_feature_importance.png",
    "07_optuna_convergence.png", "08_model_comparison.png", "09_pr_curves.png",
    "10_calibration_reliability.png", "11_confusion_matrices.png",
    "12_shap_summary_xgb.png", "13_shap_bar_xgb.png",
    "14_shap_waterfall_fraud.png", "15_shap_dependence.png"
]
for f in outputs:
    print(f"    ✔ {f}")

print("\n" + "="*70)
print("  PROJET TERMINÉ — Classification Robuste en Environnement Critique")
print("="*70 + "\n")
