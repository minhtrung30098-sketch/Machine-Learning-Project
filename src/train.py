"""Xây dựng pipeline, baseline, huấn luyện & tinh chỉnh mô hình cho ML02."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.evaluate import CLASSES, compute_metrics, summarize_fold_metrics
from src.features import FeatureEngineer, get_feature_columns_after_engineering
from src.preprocessing import make_preprocessor

MODEL_LABELS = {
    'baseline_majority': 'Baseline (Lớp đa số)',
    'baseline_rule': 'Baseline (Luật <50% TC kỳ 1)',
    'logistic_regression': 'Logistic Regression',
    'random_forest': 'Random Forest',
    'hist_gradient_boosting': 'HistGradientBoosting',
}

MODEL_NAMES = ['logistic_regression', 'random_forest', 'hist_gradient_boosting']


class AcademicRuleBaseline(BaseEstimator, ClassifierMixin):
    """Mô hình cơ sở (Baseline) cho T0, T1, T2 tương thích sklearn."""

    def __init__(self, strategy='academic_rule', threshold=0.50):
        self.strategy = strategy
        self.threshold = threshold

    def fit(self, X, y):
        y_arr = np.asarray(y)
        self.classes_ = np.array(sorted(np.unique(y_arr)))
        counts = pd.Series(y_arr).value_counts()
        self.majority_class_ = counts.index[0]
        self.class_prior_ = np.array(
            [counts.get(c, 0) / len(y_arr) for c in self.classes_],
            dtype=float,
        )
        non_dropout = [c for c in counts.index if c != 'Dropout']
        self.safe_class_ = non_dropout[0] if non_dropout else self.majority_class_

        if self.strategy == 'academic_rule':
            self.enrolled_col_ = 'Curricular units 1st sem (enrolled)'
            self.approved_col_ = 'Curricular units 1st sem (approved)'
            if self.enrolled_col_ not in X.columns or self.approved_col_ not in X.columns:
                raise ValueError(
                    'academic_rule cần 2 cột enrolled và approved của học kỳ 1.'
                )
        elif self.strategy != 'majority':
            raise ValueError(f'strategy không hợp lệ: {self.strategy}')
        return self

    def _pass_rate_1st(self, X):
        enrolled = X[self.enrolled_col_].to_numpy(dtype=float)
        approved = X[self.approved_col_].to_numpy(dtype=float)
        rate = np.zeros(len(X), dtype=float)
        pos = np.isfinite(enrolled) & np.isfinite(approved) & (enrolled > 0)
        rate[pos] = approved[pos] / enrolled[pos]
        return rate, enrolled

    def predict(self, X):
        if self.strategy == 'majority':
            return np.full(len(X), self.majority_class_, dtype=object)
        rate, enrolled = self._pass_rate_1st(X)
        is_risk = (~np.isfinite(enrolled)) | (enrolled <= 0) | (rate < self.threshold)
        return np.where(is_risk, 'Dropout', self.safe_class_)

    def predict_proba(self, X):
        n = len(X)
        if self.strategy == 'majority':
            return np.tile(self.class_prior_, (n, 1))
        rate, enrolled = self._pass_rate_1st(X)
        risk = np.where(
            (~np.isfinite(enrolled)) | (enrolled <= 0),
            1.0,
            np.clip(1.0 - rate, 0.0, 1.0),
        )
        proba = np.zeros((n, len(self.classes_)), dtype=float)
        classes_list = list(self.classes_)
        d_i = classes_list.index('Dropout')
        s_i = classes_list.index(self.safe_class_)
        proba[:, d_i] = risk
        proba[:, s_i] = 1.0 - risk
        return proba


def build_pipeline(raw_cols, model_name, model_params=None,
                   use_engineered=True, class_weight=None,
                   min_frequency=30, random_state=42, rf_n_jobs=1):
    """Tạo sklearn Pipeline khép kín: FeatureEngineer -> Preprocessor -> Model."""
    params = dict(model_params or {})
    if class_weight is not None and 'class_weight' not in params:
        params['class_weight'] = class_weight

    post_cols = get_feature_columns_after_engineering(
        raw_cols, use_engineered=use_engineered
    )

    if model_name == 'logistic_regression':
        prep = make_preprocessor(
            post_cols, scale_numeric=True,
            min_frequency=min_frequency, sparse_output=True,
        )
        estimator = LogisticRegression(
            max_iter=2000, random_state=random_state, **params
        )
    elif model_name == 'random_forest':
        prep = make_preprocessor(
            post_cols, scale_numeric=False,
            min_frequency=min_frequency, sparse_output=True,
        )
        n_est = params.pop('n_estimators', 250)
        estimator = RandomForestClassifier(
            n_estimators=n_est,
            random_state=random_state,
            n_jobs=rf_n_jobs,
            **params,
        )
    elif model_name == 'hist_gradient_boosting':
        prep = make_preprocessor(
            post_cols, scale_numeric=False,
            min_frequency=min_frequency, sparse_output=False,
        )
        estimator = HistGradientBoostingClassifier(
            random_state=random_state, **params
        )
    else:
        raise ValueError(f'model_name không hỗ trợ: {model_name}')

    return Pipeline([
        ('features', FeatureEngineer(use_engineered=use_engineered)),
        ('prep', prep),
        ('model', estimator),
    ])


def get_param_grid(model_name):
    """Lưới tham số 8 tổ hợp/mô hình — CÙNG ngân sách tìm kiếm cho T0/T1/T2."""
    grids = {
        'logistic_regression': {
            'model__C': [0.03, 0.1, 0.3, 1.0],
            'model__class_weight': [None, 'balanced'],
        },
        'random_forest': {
            'model__max_depth': [None, 16],
            'model__min_samples_leaf': [2, 5],
            'model__class_weight': [None, 'balanced'],
        },
        'hist_gradient_boosting': {
            'model__learning_rate': [0.03, 0.08],
            'model__max_depth': [4, 7],
            'model__class_weight': [None, 'balanced'],
        },
    }
    if model_name not in grids:
        raise ValueError(f'Không có grid cho mô hình: {model_name}')
    return grids[model_name]


def _align_proba(proba, estimator_classes, target_classes=CLASSES):
    est_list = list(estimator_classes)
    out = np.zeros((proba.shape[0], len(target_classes)), dtype=float)
    for j, c in enumerate(target_classes):
        if c in est_list:
            out[:, j] = proba[:, est_list.index(c)]
    return out


def evaluate_cv(estimator, X_train, y_train, folds_pos, classes=CLASSES):
    """Chạy 5-fold CV theo đúng các chỉ số cố định và thu dự đoán OOF."""
    y_arr = np.asarray(y_train)
    n = len(X_train)
    oof_pred = np.empty(n, dtype=object)
    oof_proba = np.zeros((n, len(classes)), dtype=float)
    fold_metrics = []

    for fold_idx, (tr_pos, va_pos) in enumerate(folds_pos):
        est = clone(estimator)
        X_tr, y_tr = X_train.iloc[tr_pos], y_arr[tr_pos]
        X_va, y_va = X_train.iloc[va_pos], y_arr[va_pos]
        est.fit(X_tr, y_tr)

        y_pred = est.predict(X_va)
        raw_proba = est.predict_proba(X_va)
        y_proba = _align_proba(raw_proba, est.classes_, classes)

        oof_pred[va_pos] = y_pred
        oof_proba[va_pos] = y_proba

        m = compute_metrics(y_va, y_pred, y_proba, classes=classes)
        m['fold'] = fold_idx + 1
        fold_metrics.append(m)

    fold_df = pd.DataFrame(fold_metrics)
    metric_cols = [c for c in fold_df.columns if c != 'fold']
    summary_df = summarize_fold_metrics(fold_df[metric_cols].to_dict('records'))
    oof_metrics = compute_metrics(y_arr, oof_pred, oof_proba, classes=classes)

    return {
        'fold_metrics': fold_df,
        'summary': summary_df,
        'oof_pred': oof_pred,
        'oof_proba': oof_proba,
        'oof_metrics': oof_metrics,
    }


def run_grid_search(raw_cols, model_name, X_train, y_train, folds_pos,
                    use_engineered=True, min_frequency=30, random_state=42,
                    scoring='f1_macro', n_jobs=1, rf_n_jobs=-1, refit=True):
    """Tinh chỉnh siêu tham số bằng GridSearchCV với đúng 5 fold cố định."""
    pipe = build_pipeline(
        raw_cols, model_name,
        use_engineered=use_engineered,
        min_frequency=min_frequency,
        random_state=random_state,
        rf_n_jobs=rf_n_jobs if n_jobs == 1 else 1,
    )
    param_grid = get_param_grid(model_name)

    gs = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=folds_pos,
        scoring=scoring,
        n_jobs=n_jobs,
        refit=refit,
        return_train_score=True,
    )
    gs.fit(X_train, np.asarray(y_train))

    cv_eval = evaluate_cv(
        gs.best_estimator_, X_train, y_train, folds_pos, classes=CLASSES
    )

    cv_results_df = pd.DataFrame(gs.cv_results_).sort_values('rank_test_score')
    return {
        'grid_search': gs,
        'best_params': gs.best_params_,
        'best_score': float(gs.best_score_),
        'best_estimator': gs.best_estimator_,
        'cv_results': cv_results_df,
        'cv_eval': cv_eval,
    }
