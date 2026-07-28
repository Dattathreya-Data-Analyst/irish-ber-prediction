"""
Predicting Building Energy Rating (BER) bands of Irish dwellings.

Pipeline: load -> clean -> feature-select -> encode -> train/test split ->
train 3 classifiers -> evaluate -> explain (SHAP) -> save metrics/figures.

Run from the Irish_BER directory:
    python3 src/analysis.py
"""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier

RANDOM_STATE = 42
DATA_PATH = 'data/ber_raw_sample.csv'
N_ROWS = 61783
FIG_DIR = 'figures'
RESULTS_DIR = 'results'

# Raw EnergyRating letter grades collapsed into 3 bands. Two reasons for this
# scope decision: (1) several raw classes (e.g. A1, A2) are almost empty in
# this sample, which would make per-class metrics unstable; (2) a 3-band
# scheme (good / average / poor) mirrors how BER is actually used in policy
# and lending decisions, making the model more directly business-relevant.
BAND_MAP = {
    'A1': 'A-B', 'A2': 'A-B', 'A3': 'A-B', 'B1': 'A-B', 'B2': 'A-B', 'B3': 'A-B',
    'C1': 'C-D', 'C2': 'C-D', 'C3': 'C-D', 'D1': 'C-D', 'D2': 'C-D',
    'E1': 'E-G', 'E2': 'E-G', 'F': 'E-G', 'G': 'E-G',
}

# Physical/building-fabric/geometry/location features only. BerRating and
# CO2Rating are deliberately excluded: they are the near-direct numeric basis
# from which EnergyRating is derived, so including them would leak the
# target and make the task trivial.
NUMERIC_FEATURES = [
    'Year_of_Construction', 'GroundFloorArea(sq m)',
    'UValueWall', 'UValueRoof', 'UValueFloor', 'UValueWindow',
    'WallArea', 'RoofArea', 'FloorArea', 'WindowArea', 'NoStoreys',
]
CATEGORICAL_FEATURES = [
    'CountyName', 'DwellingTypeDescr', 'MainSpaceHeatingFuel', 'MainWaterHeatingFuel',
]


def load_data(path):
    df = pd.read_csv(path, nrows=N_ROWS, low_memory=False, on_bad_lines='skip')
    print(f'Loaded {len(df):,} rows, {df.shape[1]} columns.')

    # Check for exact duplicate rows before doing anything else. Duplicated
    # assessments would otherwise leak near-identical records across the
    # train/test split boundary.
    n_dup = df.duplicated().sum()
    dup_pct = 100 * n_dup / len(df)
    print(f'Exact duplicate rows: {n_dup:,} ({dup_pct:.2f}% of sample).')
    if dup_pct > 1.0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f'Duplication exceeded 1% threshold — dropped to {len(df):,} rows.')
    else:
        print('Duplication negligible (<=1%) — no rows dropped.')
    return df


def prepare_target(df):
    df = df.copy()
    # Raw EnergyRating values have inconsistent trailing whitespace in the
    # source extract (e.g. 'F ' vs 'C1'); strip before mapping to bands.
    df['EnergyRating'] = df['EnergyRating'].astype(str).str.strip()
    df['BerBand'] = df['EnergyRating'].map(BAND_MAP)
    n_before = len(df)
    df = df.dropna(subset=['BerBand'])
    print(f'Dropped {n_before - len(df):,} rows with unmapped EnergyRating.')
    print('Band distribution:\n', df['BerBand'].value_counts())
    return df


def build_feature_matrix(df):
    df = df.copy()

    # Categorical fuel columns in the raw SEAI extract are fixed-width and
    # padded with trailing spaces (e.g. "Mains Gas                     ").
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()
        df.loc[df[col].isin(['', 'nan', 'None']), col] = 'Unknown'
        df[col] = df[col].fillna('Unknown')

    # Median-impute numeric features; mode/'Unknown'-impute categoricals.
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())

    X_numeric = df[NUMERIC_FEATURES]
    X_categorical = pd.get_dummies(df[CATEGORICAL_FEATURES], drop_first=False)
    X = pd.concat([X_numeric, X_categorical], axis=1)
    y = df['BerBand']
    return X, y


def train_models(X_train, y_train, label_encoder):
    models = {
        'LogisticRegression': LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=300, max_depth=None, class_weight='balanced',
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            objective='multi:softprob', eval_metric='mlogloss',
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    # Logistic regression needs scaled inputs to converge sensibly; tree
    # models are scale-invariant so are trained on the raw feature matrix.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    # XGBoost requires integer-encoded labels (0, 1, 2, ...) rather than strings.
    y_train_enc = label_encoder.transform(y_train)

    fitted = {}
    for name, model in models.items():
        print(f'Training {name}...')
        if name == 'LogisticRegression':
            model.fit(X_train_scaled, y_train)
        elif name == 'XGBoost':
            model.fit(X_train, y_train_enc)
        else:
            model.fit(X_train, y_train)
        fitted[name] = model
    return fitted, scaler


def evaluate_models(fitted, scaler, X_test, y_test, classes, label_encoder):
    rows = []
    predictions = {}
    for name, model in fitted.items():
        X_eval = scaler.transform(X_test) if name == 'LogisticRegression' else X_test
        y_pred = model.predict(X_eval)
        y_proba = model.predict_proba(X_eval)
        if name == 'XGBoost':
            # Decode integer predictions back to string band labels, and
            # reorder probability columns to match `classes` (alphabetical),
            # since XGBoost's internal class order follows the label encoder.
            y_pred = label_encoder.inverse_transform(y_pred)
            proba_order = [list(label_encoder.classes_).index(c) for c in classes]
            y_proba = y_proba[:, proba_order]
        predictions[name] = (y_pred, y_proba)

        rows.append({
            'model': name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision_macro': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_test, y_pred, average='macro', zero_division=0),
            'roc_auc_ovr': roc_auc_score(
                y_test, y_proba, multi_class='ovr', average='macro', labels=classes
            ),
        })
    metrics_df = pd.DataFrame(rows).set_index('model')
    return metrics_df, predictions


def cross_validate_models(X, y, n_splits=5):
    # Stratified 5-fold CV on the full feature matrix, reported alongside
    # (not instead of) the single 80/20 split, to check that the held-out
    # metrics above are not an artefact of one particular split.
    models = {
        'LogisticRegression': LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=300, max_depth=None, class_weight='balanced',
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            objective='multi:softprob', eval_metric='mlogloss',
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    # sklearn's built-in 'f1_macro' scorer string is used rather than a
    # make_scorer(f1_score, ...) wrapper: with multi-class string labels,
    # make_scorer's response-value inference incorrectly treats the task as
    # binary and errors on pos_label. The built-in string scorer does not
    # have this problem.

    label_encoder = LabelEncoder().fit(sorted(y.unique()))
    y_enc = pd.Series(label_encoder.transform(y), index=y.index)

    rows = []
    for name, model in models.items():
        print(f'Cross-validating {name}...')
        if name == 'LogisticRegression':
            X_cv = StandardScaler().fit_transform(X)
            scores = cross_val_score(model, X_cv, y, cv=skf, scoring='f1_macro', n_jobs=-1)
        elif name == 'XGBoost':
            scores = cross_val_score(model, X, y_enc, cv=skf, scoring='f1_macro', n_jobs=-1)
        else:
            scores = cross_val_score(model, X, y, cv=skf, scoring='f1_macro', n_jobs=-1)
        rows.append({'model': name, 'cv_f1_macro_mean': scores.mean(), 'cv_f1_macro_std': scores.std()})
        print(f'  {name}: {scores.mean():.4f} +/- {scores.std():.4f}')
    return pd.DataFrame(rows).set_index('model')


def bootstrap_f1_ci(y_test, predictions, model_names, n_boot=1000, ci=95):
    # Non-parametric bootstrap: resample the test set with replacement
    # n_boot times, recompute macro-F1 each time, and take percentiles of
    # the resulting distribution as a confidence interval. Pure numpy, no
    # extra dependency, so it is easy to check by hand.
    rng = np.random.RandomState(RANDOM_STATE)
    y_test_arr = np.asarray(y_test)
    n = len(y_test_arr)
    lo_pct, hi_pct = (100 - ci) / 2, 100 - (100 - ci) / 2

    results = {}
    for name in model_names:
        y_pred = np.asarray(predictions[name][0])
        boot_scores = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.randint(0, n, size=n)
            boot_scores[b] = f1_score(y_test_arr[idx], y_pred[idx], average='macro', zero_division=0)
        lo, hi = np.percentile(boot_scores, [lo_pct, hi_pct])
        results[name] = (boot_scores.mean(), lo, hi)
        print(f'  {name}: bootstrap macro-F1 mean={boot_scores.mean():.4f}, {ci}% CI=[{lo:.4f}, {hi:.4f}]')
    return results


def plot_confusion_matrix(y_test, y_pred, classes, best_model_name):
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp.plot(ax=ax, cmap='Blues', colorbar=True, values_format='d')
    ax.set_title(f'Confusion Matrix — {best_model_name}')
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/confusion_matrix.png', dpi=150)
    plt.close()


def plot_class_distribution(y):
    fig, ax = plt.subplots(figsize=(5, 4))
    order = ['A-B', 'C-D', 'E-G']
    counts = y.value_counts().reindex(order)
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette='viridis', ax=ax, legend=False)
    ax.set_xlabel('BER Band')
    ax.set_ylabel('Number of dwellings')
    ax.set_title('Distribution of BER Bands in Sample')
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/class_distribution.png', dpi=150)
    plt.close()


def plot_metrics_comparison(metrics_df):
    fig, ax = plt.subplots(figsize=(6, 4))
    metrics_df[['accuracy', 'f1_macro', 'roc_auc_ovr']].plot(kind='bar', ax=ax)
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison')
    ax.set_xticklabels(metrics_df.index, rotation=0)
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/model_comparison.png', dpi=150)
    plt.close()


def plot_shap_summary(model, X_test, feature_names, classes, sample_size=1500):
    rng = np.random.RandomState(RANDOM_STATE)
    n = min(sample_size, len(X_test))
    idx = rng.choice(len(X_test), size=n, replace=False)
    X_sample = X_test.iloc[idx]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    fig = plt.figure(figsize=(9, 5.5))
    # shap_values is a 3D array (n_samples, n_features, n_classes) for
    # multi-class XGBoost in recent shap versions; average |SHAP| across
    # classes to get one overall importance ranking per feature.
    if isinstance(shap_values, list):
        vals = np.mean([np.abs(v) for v in shap_values], axis=0)
    elif shap_values.ndim == 3:
        vals = np.abs(shap_values).mean(axis=2)
    else:
        vals = shap_values
    shap.summary_plot(vals, X_sample, feature_names=feature_names, show=False, plot_size=(9, 5.5))
    # Short title (fits within the widened figure) to avoid clipping at the
    # right edge; font size kept modest for the same reason.
    plt.title('SHAP Feature Importance', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{FIG_DIR}/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()

    mean_abs_shap = pd.Series(np.abs(vals).mean(axis=0), index=feature_names)
    top_features = mean_abs_shap.sort_values(ascending=False).head(5)
    return top_features


def main():
    df = load_data(DATA_PATH)
    df = prepare_target(df)
    X, y = build_feature_matrix(df)
    classes = sorted(y.unique())
    label_encoder = LabelEncoder().fit(classes)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f'Train: {len(X_train):,} rows | Test: {len(X_test):,} rows | Features: {X.shape[1]}')

    fitted, scaler = train_models(X_train, y_train, label_encoder)
    metrics_df, predictions = evaluate_models(fitted, scaler, X_test, y_test, classes, label_encoder)
    metrics_df = metrics_df.sort_values('f1_macro', ascending=False)
    print('\nMetrics:\n', metrics_df)

    best_model_name = metrics_df.index[0]
    best_pred, _ = predictions[best_model_name]
    print(f'\nBest model by macro F1: {best_model_name}')

    print('\nStratified 5-fold cross-validation (macro F1):')
    cv_df = cross_validate_models(X, y)

    print('\nBootstrap 95% CI for macro F1 (top 2 models by single-split F1):')
    top2 = list(metrics_df.index[:2])
    boot_results = bootstrap_f1_ci(y_test, predictions, top2)

    plot_class_distribution(y)
    plot_confusion_matrix(y_test, best_pred, classes, best_model_name)
    plot_metrics_comparison(metrics_df)

    # SHAP explainability on the best tree-based model (RandomForest or XGBoost).
    tree_models = {n: m for n, m in fitted.items() if n in ('RandomForest', 'XGBoost')}
    best_tree_name = max(tree_models, key=lambda n: metrics_df.loc[n, 'f1_macro'])
    top_features = plot_shap_summary(tree_models[best_tree_name], X_test, list(X.columns), classes)

    metrics_df.to_csv(f'{RESULTS_DIR}/metrics.csv')
    cv_df.to_csv(f'{RESULTS_DIR}/cv_metrics.csv')

    with open(f'{RESULTS_DIR}/summary.txt', 'w') as f:
        f.write('BER Band Prediction — Summary of Results\n')
        f.write('=' * 45 + '\n\n')
        f.write(f'Sample size: {len(df):,} dwellings (3-band target: A-B, C-D, E-G)\n')
        f.write(f'Train/test split: {len(X_train):,} / {len(X_test):,} (80/20, stratified, random_state=42)\n')
        f.write(f'Number of features after one-hot encoding: {X.shape[1]}\n\n')
        f.write('Class distribution (full sample):\n')
        f.write(y.value_counts().to_string() + '\n\n')
        f.write('Model performance (single 80/20 test split):\n')
        f.write(metrics_df.round(4).to_string() + '\n\n')
        f.write(f'Best model (by macro F1): {best_model_name}\n')
        best_row = metrics_df.loc[best_model_name]
        f.write(f'  Accuracy: {best_row["accuracy"]:.4f}\n')
        f.write(f'  Precision (macro): {best_row["precision_macro"]:.4f}\n')
        f.write(f'  Recall (macro): {best_row["recall_macro"]:.4f}\n')
        f.write(f'  F1 (macro): {best_row["f1_macro"]:.4f}\n')
        f.write(f'  ROC-AUC (OvR macro): {best_row["roc_auc_ovr"]:.4f}\n\n')
        f.write('Stratified 5-fold cross-validation (macro F1, mean +/- std):\n')
        f.write(cv_df.round(4).to_string() + '\n\n')
        f.write('Bootstrap 95% CI for macro F1 (1000 resamples), top 2 models:\n')
        for name in top2:
            mean_b, lo, hi = boot_results[name]
            f.write(f'  {name}: mean={mean_b:.4f}, 95% CI=[{lo:.4f}, {hi:.4f}]\n')
        f.write('\n')
        f.write(f'SHAP explainability computed on: {best_tree_name}\n')
        f.write('Top 5 features by mean |SHAP| value (across all 3 BER bands):\n')
        for feat, val in top_features.items():
            f.write(f'  {feat}: {val:.4f}\n')

    print('\nSaved results/metrics.csv and results/summary.txt')
    print('Saved figures to figures/')


if __name__ == '__main__':
    main()
