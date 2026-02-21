import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from scipy import stats

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    RFE, SelectKBest, chi2, f_classif, SelectFromModel
)
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, f1_score, roc_auc_score, 
    classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
    precision_score, recall_score
)

try: 
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi":600, "figure.facecolor": "white"})

# place 3 CSV files in the same folder as this altdir.py file

_SCRIPT_DIR = Path(__file__).resolve().parent

DATA_DIR = _SCRIPT_DIR
OUTPUT_DIR = _SCRIPT_DIR / "results and findings"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILES = [
    DATA_DIR / "Trail1_extracted_features_acceleration_m1ai1-1.csv",
    DATA_DIR / "Trail2_extracted_features_acceleration_m1ai1.csv",
    DATA_DIR / "Trail3_extracted_features_acceleration_m2ai0.csv",
]

SELECTED_FEATURE = "rms" # Options :
                         # "mean" "std" "max" "min" "rms" "crest_factor"
                         # "variance" "skewness" "kurtosis" "zero_crossing"

COLUMNS_TO_DROP = ["start_time", "axle", "cluster", "tsne_1", "tsne_2"]
LABEL_COLUMN = "event"
NORMAL_LABEL = "normal"
RANDOM_STATE = 42

# 1. Data Loading & Merging
# -------------------------

def load_and_merge(file_paths: list) -> pd.DataFrame:
    frames = []
    for fp in file_paths:
        df = pd.read_csv(fp)
        df["source_trail"] = fp.stem
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    return combined

# 2. Data Cleaning & Label Mapping
# --------------------------------

def clean_and_prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:

    # Drop irrelevant columns (ignore if absent)
    cols_to_remove = [c for c in COLUMNS_TO_DROP + ["source_trail"] if c in df.columns]
    df = df.drop(columns=cols_to_remove)

    #Binary Label Mapping
    y = df[LABEL_COLUMN].map(lambda x: 0 if str(x).strip().lower() == NORMAL_LABEL else 1)
    X = df.drop(columns=[LABEL_COLUMN])

    # Median Imputation
    imputer = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    return X, y

# 3. Exploratory Data Analysis

def _save_fig(fig: plt.Figure, name: str) -> None:
    path = OUTPUT_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def plot_sample_amplitude(X: pd.DataFrame, feature: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(X.index, X[feature], color="#1e6092", linewidth=1.2, alpha=0.85)
    ax.set(title=f"{feature.upper()} Feature Value Across Samples",
           xlabel="Sample Index",
           ylabel =f"{feature.upper()} Value")
    ax.fill_between(X.index, X[feature], alpha=0.15, color="#2c7bb6")
    _save_fig(fig, "1. Feature Value Across Samples.png")

def plot_original_vs_normalized(X: pd.DataFrame, feature: str) -> None:
    z_scores = (X[feature] - X[feature].mean()) / X[feature].std()
    fig, axes = plt.subplots(2, 1, figsize=(12,6), sharex=True)
    axes[0].plot(X.index, X[feature], color="#d63d96", linewidth=1.0)
    axes[0].set(title=f"Original {feature.upper()} Feature Values", ylabel=f"{feature.upper()} Value")
    axes[1].plot(X.index, z_scores, color= "#1c7c6c", linewidth=1.0)
    axes[1].set(title=f"Z-Score Normalised {feature.upper()} (Illustrative - Full Dataset, Not pipeline Normalisation)",
                xlabel="Sample Index", ylabel="Normalised VAlue (Z-Score)")
    fig.suptitle(f"Original vs. Z-Score Normalised [{feature.upper()}] - EDA Illustration Only",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "2. Original vs Normalised.png")

def plot_amplitude_distribution(X: pd.DataFrame, feature: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(X[feature], kde=True, bins=30, ax=ax,
                color="#153053", edgecolor="white", alpha=0.7)
    ax.set(title=f"Statistical Distribution of [{feature.upper()} Feature]",
           xlabel=f"{feature.upper()} Value", ylabel="Frequency")
    _save_fig(fig, "3. Feature Distribution.png")

def plot_class_imbalance(y_before: pd.Series, y_after: pd.Series) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, y, title in zip(
        axes,
        [y_before, y_after],
        ["Pre-Resampling", "Post-Resampling"]
    ):
        counts = pd.Series(y).value_counts().sort_index()
        bars = ax.bar(["Normal (0)", "Anomaly (1)"], counts.values,
                      color=["#7ce07c", "#e68989"], edgecolor="white", width=0.5)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    str(val), ha="center", va="bottom", fontweight="bold")
            ax.set(title=title, ylabel="count")
            ax.set_ylim(0, counts.max() * 1.25)
    fig.suptitle("Class Imbalance Check", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "4. Class Imbalance.png")

def plot_correlation_heatmap(X: pd.DataFrame) -> None:
    corr = X.corr(method="pearson")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 11))
    sns.heatmap(corr, mask=mask, cmap="RdYlBu_r", center=0,
                vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 7}, linewidths=0.4,
                ax=ax, cbar_kws={"shrink": 0.75})
    ax.set_title("Pearson Correlation Heatmap (Lower Triangle)", 
                 fontsize=13, fontweight=8)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    _save_fig(fig, "5. Correlation Heatmap.png")

def run_eda(X: pd.DataFrame, y: pd.Series) -> None:
    plot_sample_amplitude(X, SELECTED_FEATURE)
    plot_original_vs_normalized(X, SELECTED_FEATURE)
    plot_amplitude_distribution(X, SELECTED_FEATURE)
    plot_correlation_heatmap(X)

# 4. Feature Selection & Engineering
# ----------------------------------

MANDATORY_FEATURES = [
    "mean", "std", "max", "min", "skewness",
    "kurtosis", "rms", "crest_factor", "variance", "zero_crossing",
]

def ensure_mandatory_features(X: pd.DataFrame) -> pd.DataFrame:
    present = [f for f in MANDATORY_FEATURES if f in X.columns]
    missing = [f for f in MANDATORY_FEATURES if f not in X.columns]
    print(f"[Features] Mandatory present: {len(present)}/10 | "
           f"Missing: {missing if missing else 'None'}")
    return X

def drop_highly_correlated(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    corr_matrix = X.corr(method="pearson").abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    cols_to_drop = [c for c in upper_tri.columns if any(upper_tri[c] > threshold)]
    X_filtered = X.drop(columns=cols_to_drop)
    print(f"[Features] Correlation Filter (>{threshold}) : "
          f"dropped {len(cols_to_drop)} columns - {X_filtered.shape[1]} remain.")
    return X_filtered

def apply_statistical_tests(X: pd.DataFrame, y: pd.Series, k_best: int = 10) -> tuple[list[str]]:
    X_nn = X + abs(X.min())

    # Chi Square Test
    chi2_sel = SelectKBest (chi2, k=min(k_best, X.shape[1])).fit(X_nn, y)
    chi2_features = list(X.columns[chi2_sel.get_support()])

    anova_sel = SelectKBest(f_classif, k=min(k_best, X.shape[1])).fit(X, y)
    anova_features = list(X.columns[anova_sel.get_support()])

    print(f"[Features] Chi-Square top-{k_best} : [{chi2_features}")
    print(f"[Features] ANOVA top-{k_best}      : {anova_features} ")
    return chi2_features, anova_features

def apply_rfe(X: pd.DataFrame, y: pd.Series, n_features: int = 8) -> list[str]:
    estimator = LogisticRegression(max_iter=2000, class_weight="balanced",
                                   random_state=RANDOM_STATE)
    rfe = RFE(estimator, n_features_to_select=min(n_features, X.shape[1]))
    rfe.fit(X, y)
    selected = list(X.columns[rfe.support_])
    print(f"[Features] RFE selected ({n_features}: {selected}")
    return selected

def apply_lasso(X: pd.DataFrame, y: pd.Series) -> list[str]:
    scaler_tmp = StandardScaler()
    X_scaled_tmp = scaler_tmp.fit_transform(X)
    Lasso_model = LogisticRegression(
        penalty="l1", solver="liblinear", C=0.5,
        class_weight="balanced", random_state=RANDOM_STATE, max_iter=2000
    )
    sfm = SelectFromModel (Lasso_model)
    sfm.fit(X_scaled_tmp, y)
    selected = list(X.columns[sfm.get_support()])
    if not selected:
        selected = list(X.columns)
    print(f"[Features] LASSO selected ({len(selected)} features) : {selected}")
    return selected

def select_features(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    X = ensure_mandatory_features(X)
    X = drop_highly_correlated(X, threshold=0.95)

    chi2_feats, anova_feats = apply_statistical_tests(X, y, k_best=10)
    rfe_feats = apply_rfe(X, y, n_features=8)
    lasso_feats = apply_lasso(X, y)

    # Union of all selected feature sets
    candidate_sets = [chi2_feats, anova_feats, rfe_feats, lasso_feats]
    union_feats = list(dict.fromkeys(
        f for s in candidate_sets for f in s if f in X.columns
    ))

    # Ensure mandatory features are alwyas retained
    for mf in MANDATORY_FEATURES:
        if mf in X.columns and mf not in union_feats:
           union_feats.append(mf)
    X_selected = X[union_feats]
    print(f"[Features] Final feature set ({len(union_feats)} features): {union_feats}")
    return X_selected

# 5. Data Splitting & Transformation
# ----------------------------------

def split_and_scale(X: pd.DataFrame, y: pd.Series
)-> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
        )
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc = scaler.transform(X_test)
        print(f"\n[Split] Train={len(y_train)} | Test={len(y_test)}")
        return X_train_sc, X_test_sc, y_train.values, y_test.values, scaler

def apply_smote(
        X_train: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    
    if not SMOTE_AVAILABLE:
        return X_train, y_train
    
    y_train_series = pd.Series(y_train)
    print(f"[SMOTE] Pre-resampling - Class Counts : "
          f"{dict(y_train_series.value_counts().sort_index())}")
    
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    y_train_res_series = pd.Series(y_train_res)
    print(f"[SMOTE] Post-resampling - Class Counts : "
          f"{dict(y_train_res_series.value_counts().sort_index())}")
    
    plot_class_imbalance(y_train_series, y_train_res_series)
    return X_train_res, y_train_res

# 6. Model Training
# -----------------

def build_models() -> dict:
    return{
        "SVM": SVC(
            kernel="rbf", probability=True,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),
        "KNN": KNeighborsClassifier(
            n_jobs=-1
        ),
    }

_PARAM_GRIDS = {
    "Random Forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20]
    },
    "SVM": {
        "C": [0.1, 1, 10],
        "gamma": ["scale", "auto", 0.01],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7]
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidian", "manhattan"],
    },
}

# def tune_models() optimizes 4 models using GridSearchCV to maximize F1-score
# to address their best-performing fitted estimators
def train_models(
        models: dict,
        X_train: np.ndarray,
        y_train: np.ndarray,        
) -> dict:
    
    cv_inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    trained = {}

    for name, model in models.items():
        if name in _PARAM_GRIDS:
            print(f"[GridSearchCV] Tuning {name} ...")
            gs = GridSearchCV(
                estimator=model,
                param_grid=_PARAM_GRIDS[name],
                scoring="f1",
                cv=cv_inner,
                refit=True,
                n_jobs=-1,
                verbose=0,
            )
            gs.fit(X_train, y_train)
            trained[name] = gs.best_estimator_
            print(f"[GridSearchCV] {name} best params : {gs.best_params_}"
                  F" (CV F1 = {gs.best_score_:.4f})")
        else:
            model.fit(X_train, y_train)
            trained[name] = model
            print(f"[Train] {name} ... fitted")
    return trained

# 7. Validation, Comparison & Metrics
# -----------------------------------

def evaluate_model(
        name: str, 
        model, 
        X_train: np.ndarray, 
        X_test: np.ndarray,
        y_train: np.ndarray,
        y_test: np.ndarray,
) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)
    auc       = roc_auc_score(y_test, y_prob)

    # 5-Fold CV on Training Data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        model, X_train, y_train, cv=cv,
        scoring=["f1", "roc_auc"], return_train_score=False
    )
    cv_f1_scores = cv_results["test_f1"]
    cv_auc_scores = cv_results["test_roc_auc"]

    cv_f1_mean  = cv_f1_scores.mean()
    cv_f1_std   = cv_f1_scores.std()
    cv_auc_mean = cv_auc_scores.mean()
    cv_auc_std  = cv_auc_scores.std()

    return{
        "name"          : name,
        "model"         : model,
        "y_pred"        : y_pred,
        "y_prob"        : y_prob,
        "precision"     : precision,
        "recall"        : recall,
        "f1"            : f1,
        "auc"           : auc,
        "cv_f1"         : cv_f1_mean,
        "cv_f1_std"     : cv_f1_std,
        "cv_auc"        : cv_auc_mean,
        "cv_auc_std"    : cv_auc_std,
    }

# Error Analysis
def perform_error_analysis(
        y_test: np.ndarray,
        y_pred: np.ndarray,
        X_test: np.ndarray,
        model_name: str = "Model",
        feature_names: list[str] | None = None,
        n_samples: int = 10,
) -> pd.DataFrame:
    
    if isinstance(X_test, pd.DataFrame):
        df_errors = X_test.copy().reset_index(drop=True)
    else:
        cols = feature_names if feature_names else [f"f{i}" for i in range(X_test.shape[1])]
        df_errors = pd.DataFrame(X_test, columns=cols)
    
    df_errors["true_label"] = np.array(y_test)
    df_errors["pred_label"] = np.array(y_pred)

    def _error_type(row):
        if row["true_label"] == 0 and row["pred_label"] == 1:
            return "False Positive"
        elif row["true_label"] == 1 and row["pred_label"] == 0:
            return "False Negative"
        return "Correct"
    
    df_errors["error_type"] = df_errors.apply(_error_type, axis=1)
    df_misclassified = df_errors[df_errors["error_type"] != "Correct"].copy()

    fp_df = df_misclassified[df_misclassified["error_type"] == "False Positive"]
    fn_df = df_misclassified[df_misclassified["error_type"] == "False Negative"]

    print(f"Total Misclassified : {len(df_misclassified)}")
    print(f"False Positives : {len(fp_df)} "
          f"(Normal predicted as Anomaly)")
    print(f"False Negatives : {len(fn_df)} "
          f"(Anomaly predicted as Normal)")
    
    if not fp_df.empty:
        print(f"\n False Positives (sample of up to {n_samples})")
        print(fp_df.head(n_samples).to_string(index=True))

    if not fn_df.empty:
        print(f"\n False Negatives (sample of up to {n_samples})")
        print(fn_df.head(n_samples).to_string(index=True))      

    model_error_file = model_name.replace(" ", "_")
    out_path = OUTPUT_DIR / f"error analysis {model_error_file}.csv"
    df_misclassified.to_csv(out_path, index=False)
    print(f"\n [Output] Error Analysis Saved -> {out_path.name}")

    return df_misclassified

def plot_confusion_matrices(results: list[dict], y_test: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.suptitle("Confusion Matrices - All Models", fontsize=14, fontweight="bold")
    for ax, res in zip(axes.flat, results):
        cm = confusion_matrix(y_test, res["y_pred"])
        disp = ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{res['name']} (f1={res['f1']:.3f})")
    plt.tight_layout()
    _save_fig(fig, "6. Confusion MAtrices.png")

def plot_roc_curves(results: list[dict], y_test: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#ff009d", "#00e1ff", "#00ff22", "#ffee00"]
    for res, color in zip(results, colors):
        RocCurveDisplay.from_predictions(
            y_test, res["y_prob"],
            name=f"{res['name']} (AUC={res['auc']:.3f})",
            ax=ax, color=color
        )
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier")
    ax.set(title="ROC Curves - All Models",
           xlabel="False Positive Rate", ylabel="True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    _save_fig(fig, "7. ROC Curves.png")

def plot_svm_split_vs_cv(svm_res: dict) -> None:
    metrics = ["F1-Score", "ROC-AUC"]
    hold_out = [svm_res["f1"], svm_res["auc"]]
    cv_vals = [svm_res["cv_f1"], svm_res["cv_auc"]]

    x = np.arange(len(metrics))
    width = 0.32
    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width / 2, hold_out, width, label="80/20 Hold-Out",
                   color="#629dca", edgecolor="white")
    bars2 = ax.bar(x + width / 2, cv_vals, width, label="5-Fold CV (mean)",
                   color="#e06e70", edgecolor="white")
    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set(title="SVM: 80/20 Hold-Out vs. 5-Fold Cross Validation",
           xticks=x, xticklabels=metrics, ylabel="score", ylim=(0, 1.13))
    ax.legend()
    _save_fig(fig, "8. SVM Hold-Out vs. CV.png")

def plot_feature_importance(X_selected: pd.DataFrame, y: pd.Series) -> None:
    """Random Forest is chosen because it natively exposes feature importnace
       with no extra computation, is scale-invarient (no normalisation needed),
       and works well on small mixed-type datasets."""
    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1
    )
    # Use the raw (un-scaled) selected features for interpretability
    rf.fit(X_selected, y)
    importances = pd.Series(rf.feature_importances_, index=X_selected.columns)
    importances = importances.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(5, len(importances) * 0.35)))
    importances.plot.barh(ax=ax, color="#5e81ac", edgecolor="white")
    ax.set(title="Feature Importance",
           xlabel="Mean Decrease in Impurity", ylabel="Feature")
    ax.axvline(importances.mean(), color="#bf616a", linestyle="--",
              linewidth=1.2, label=f"Mean = {importances.mean():.4f}")
    ax.legend()
    plt.tight_layout()
    _save_fig(fig, "9. Feature Importance.png")

def plot_anomaly_score_distribution(results: list[dict], y_test: np.ndarray) -> None:

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Anomaly Score Distribution by True Class - All Models",
                 fontsize=14, fontweight="bold")
    for ax, res in zip(axes.flat, results):
        normal_scores   = res["y_prob"][y_test == 0]
        anomaly_scores  = res["y_prob"][y_test == 1]
        sns.kdeplot(normal_scores, ax=ax, fill=True, color="#7ce07c", 
                    label="Normal (0)", alpha=0.6, linewidth=1.5)
        sns.kdeplot(anomaly_scores, ax=ax, fill=True, color="#e68989",
                    label="Anomaly (1)", alpha=0.6, linewidth=1.5)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1.0, label="Threshold = 0.5")
        ax.set(title=res["name"], xlabel="Predicted Anomaly Probability", ylabel="density")
        ax.legend(fontsize=8)
    plt.tight_layout()
    _save_fig(fig, "10. Anomaly Score Distribution.png")

def plot_precision_recall_curves(results: list[dict], y_test: np.ndarray) -> None:

    from sklearn.metrics import precision_recall_curve, average_precision_score
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#ff009d", "#00e1ff", "#00ff22", "#ffee00"]
    for res, color in zip(results, colors):
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, res["y_prob"])
        ap = average_precision_score(y_test, res["y_prob"])
        ax.plot(recall_vals, precision_vals, color=color, linewidth=2.0,
                label=f"{res['name']} (AP = {ap:.3f})")
    # Baeline : random classifier AP = fraction of positives
    baseline = y_test.mean()
    ax.axhline(baseline, color="gray", linestyle="--", linewidth=1.2,
                label=f"Random Baseline (AP = {baseline:.3f})")
    ax.set(title="Precision Recall Curves - All Models",
            xlabel="Recall", ylabel="Precision", xlim=[0, 1], ylim=[0, 1.05])
    ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    _save_fig(fig, "11. Precision Recall Curves.png")

def plot_decision_boundary(results: list[dict], X_test: np.ndarray,
                           y_test: np.ndarray, feature_names: list[str]) -> None:
    # Pick top 2 features by vriance across test set
    variances   = X_test.var(axis=0)
    top2_idx    = np.argsort(variances)[-2:][::-1]
    feat_a, feat_b = top2_idx[0], top2_idx[1]
    fa_name = feature_names[feat_a] if feature_names else f"feature {feat_a}"
    fb_name = feature_names[feat_b] if feature_names else f"feature {feat_b}"

    x_min, x_max = X_test[:, feat_a].min() - 0.5, X_test[:, feat_a].max() + 0.5
    y_min, y_max = X_test[:, feat_b].min() - 0.5, X_test[:, feat_b].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max),
                         np.linspace(y_min, y_max))

    # Build a reduced 2-feature test set for mesh prediction
    mesh_input = np.zeros((xx.ravel().shape[0], X_test.shape[1]))
    for col in range(X_test.shape[1]):
        mesh_input[:, col] = np.median(X_test[:, col])
    mesh_input[:, feat_a] = xx.ravel()
    mesh_input[:, feat_b] = yy.ravel()

    for res in results:
        fig, ax = plt.subplots(figsize=(9, 7))
        Z = res["model"].predict_proba(mesh_input)[:, 1].reshape(xx.shape)
        counter = ax.contourf(xx, yy, Z, levels=50, cmap="RdYlGn_r", alpha=0.75)
        plt.colorbar(counter, ax=ax, label="Anomaly Probability")

        scatter = ax.scatter(
            X_test[:, feat_a], X_test[:, feat_b],
            c=y_test, cmap="bwr", edgecolor="k",
            linewidth=0.4, s=25, alpha=0.85,
            label="Test Points"
        )
        ax.set(title=f"Decision Boundary (2D Projection) - {res['name']}\n"
               f"[{fa_name} vs {fb_name}]; other features fixed at median",
               xlabel=fa_name, ylabel=fb_name)
        handles = [
            plt.Line2D([0], [0], marker="o", color="w",markerfacecolor="blue",
                       markersize=8, label="Normal (0)"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="red",
                       markersize=8, label="Anomaly (1)"),           
        ]
        ax.legend(handles=handles, fontsize=9, loc="upper right")
        plt.tight_layout()
        sname = res["name"].replace(" ", "_")
        _save_fig(fig, f"12. Decision Boundary - {sname}.png")

def plot_feature_vs_anomaly_score(results: list[dict], X_test: np.ndarray,
                                  y_test: np.ndarray, feature_names: list[str]) -> None:
    variances = X_test.var(axis=0)
    top4_idx = np.argsort(variances)[-4:][::-1]

    for res in results:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        fig.suptitle(f"Feature vs. Anomaly Score - {res['name']}", 
                     fontsize=13, fontweight="bold")
        for ax, idx in zip(axes.flat, top4_idx):
            fname = feature_names[idx] if feature_names else f"Feature {idx}"
            normal_mask     = y_test == 0
            anomaly_mask    = y_test == 1
            ax.scatter(X_test[normal_mask, idx], res["y_prob"][normal_mask],
                       color="#7ce07c", alpha=0.6, s=18, label="Normal (0)")
            ax.scatter(X_test[anomaly_mask, idx], res["y_prob"][anomaly_mask],
                       color="#e68989", alpha=0.6, s=18, label="Anomaly (1)")
            ax.axhline(0.5, color="black", linestyle="--", linewidth=0.9, label="Threshold = 0.5")
            ax.set(xlabel=fname, ylabel="Anomaly Probability", title=fname)
            ax.legend(fontsize=7)
        plt.tight_layout()
        sname = res["name"].replace(" ", "_")
        _save_fig(fig, f"13. Feature vs Anomaly Score - {sname}.png")

def print_summary_table(results: list[dict]) -> None:
    print(f"{'Model Performance Summary':^72}")
    header = (
        f"{'Model':<22} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC':>8} "
        f"{'CV-F1 {meanstd}':>20} {'CV-AUC {meanstd}':>20}"
    )
    print(header)

    for res in results:
        cv_f1_str   = f"{res['cv_f1']:.4f}±{res['cv_f1_std']:.4f}"
        cv_auc_str  = f"{res['cv_auc']:.4f}±{res['cv_auc_std']:.4f}"
        row = (
            f"{res['name']:<22} "
            f"{res['precision']:>10.4f} "
            f"{res['recall']:>8.4f} "
            f"{res['f1']:>8.4f} "
            f"{res['auc']:>8.4f} "
            f"{cv_f1_str:>20} "
            f"{cv_auc_str:>20} " 
        )
        print(row)
    
    # Save as .csv
    records = [{
        "Model"     : r["name"],
        "Precision"     : round(r["precision"], 4),
        "Recall"        : round(r["recall"], 4),
        "F1"            : round(r["f1"], 4),
        "AUC"           : round(r["auc"], 4),
        "CV_F1_Mean"    : round(r["cv_f1"], 4),
        "CV_F1_Std"     : round(r["cv_f1_std"], 4),
        "CV_AUC_Mean"   : round(r["cv_auc"], 4),
        "CV_AUC_Std"    : round(r["cv_auc_std"], 4),
    } for r in results]
    summary_df = pd.DataFrame(records)
    out_path = OUTPUT_DIR / "model summary.csv"
    summary_df.to_csv(out_path, index=False)
    print(f"[Output] Summary table saved -> {out_path.name}")

# Main Pipeline
# -------------

def main() -> None:
    print("Railway Track Event Detection - ML Pipeline")

    # 1. Load & Merge
    raw_df = load_and_merge(CSV_FILES)

    # 2. Clean & Prepare
    X, y = clean_and_prepare(raw_df)

    # 3. EDA
    run_eda(X, y)

    # 4. Feature Selection
    X_selected = select_features(X, y)
    plot_feature_importance(X_selected, y)

    # 5. Split & Scale
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X_selected, y)

    X_train, y_train = apply_smote(X_train, y_train, y_test)

    # 6. Train
    models = build_models()
    trained = train_models(models, X_train, y_train)

    # 7. Evaluate
    results = []
    for name, model in trained.items():
        res = evaluate_model (name, model, X_train, X_test, y_train, y_test)
        results.append(res)
        print(f" {name:<22} Precision={res['precision']:.4f} "
              f"Recall={res['recall']:.4f} F1={res['f1']:.4f} "
              f"AUC={res['auc']:.4f} CV-F1={res['cv_f1']:.4f} "
              f"CV-F1={res['cv_f1']:4f}±{res['cv_f1_std']:.4f}"
        )
    # 8. Error Analysis
    best_res = max(results, key=lambda r: r["f1"])
    print(f"\n[Error Analysis] Best Model: {best_res['name']}")
    perform_error_analysis(
        y_test=y_test,
        y_pred=best_res["y_pred"],
        X_test=X_test,
        feature_names=list(X_selected.columns),
        n_samples=10,
    )

    # Optionally run error analysis for every model
    for res in results:
        if res["name"] != best_res["name"]:
            perform_error_analysis(
                y_test=y_test,
                y_pred=res["y_pred"],
                X_test=X_test,
                model_name=res["name"],
                feature_names=list(X_selected.columns),
                n_samples=10,
            )

    # Visualisations
    plot_confusion_matrices(results, y_test)
    plot_roc_curves(results, y_test)
    svm_res = next(r for r in results if r["name"] == "SVM")
    plot_svm_split_vs_cv(svm_res)

    # Anomaly Detection Plots
    feature_names = list(X_selected.columns)
    plot_anomaly_score_distribution(results, y_test)
    plot_precision_recall_curves(results, y_test)
    plot_decision_boundary(results, X_test, y_test, feature_names)
    plot_feature_vs_anomaly_score(results, X_test, y_test, feature_names)

    print_summary_table(results)
    print(f"[Done] All outputs saved to: {OUTPUT_DIR}\n")        

if __name__ == "__main__":
    main()