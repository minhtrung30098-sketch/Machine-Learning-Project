"""Phân nhóm đặc trưng theo thời điểm (T0/T1/T2) và tạo đặc trưng mới cho ML02."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.preprocessing import add_flags

# 6 biến chưa xác định rõ thời điểm ghi nhận (tương thích hoàn toàn Tuần 2)
UNCERTAIN = [
    'Debtor',
    'Tuition fees up to date',
    'Scholarship holder',
    'Unemployment rate',
    'Inflation rate',
    'GDP',
]

# 2 biến tài chính cần kiểm chứng rò rỉ riêng ở T0 (theo Đề xuất Tuần 1)
FINANCE_UNCERTAIN = [
    'Debtor',
    'Tuition fees up to date',
]


def feature_groups(columns, include_uncertain=False, include_finance=False):
    """Phân nhóm đặc trưng gốc theo thời điểm dự đoán T0/T1/T2."""
    excluded = {'Target'}
    if not include_uncertain:
        for col in UNCERTAIN:
            if include_finance and col in FINANCE_UNCERTAIN:
                continue
            excluded.add(col)

    base = [
        c for c in columns
        if c not in excluded
        and not c.startswith('Curricular units')
        and not c.endswith('_no_evaluation')
        and not c.endswith('_zero_grade_with_eval')
        and not c.endswith('_pass_rate')
        and not c.endswith('_eval_per_unit')
        and not c.endswith('_without_eval_ratio')
        and not c.startswith('delta_')
    ]
    s1 = [c for c in columns if c.startswith('Curricular units 1st sem')]
    s2 = [c for c in columns if c.startswith('Curricular units 2nd sem')]

    groups = {
        'T0': base,
        'T1': base + s1,
        'T2': base + s1 + s2,
    }

    assert set(groups['T0']).issubset(groups['T1'])
    assert set(groups['T1']).issubset(groups['T2'])
    for _, features in groups.items():
        assert 'Target' not in features
        assert len(features) == len(set(features))

    return groups


def _safe_divide(num, den):
    """Chia an toàn theo từng dòng: den <= 0 -> 0.0; giữ NaN nếu đầu vào thiếu."""
    num_s = pd.Series(num, dtype=float)
    den_s = pd.Series(den, dtype=float)
    result = np.zeros(len(num_s), dtype=float)
    valid_mask = num_s.notna() & den_s.notna()
    pos_mask = valid_mask & (den_s > 0)
    result[pos_mask.to_numpy()] = (
        num_s[pos_mask].to_numpy() / den_s[pos_mask].to_numpy()
    )
    result[~valid_mask.to_numpy()] = np.nan
    return pd.Series(result, index=num_s.index, dtype=float)


def add_engineered_features(X, add_no_eval_flag=True):
    """Tạo đặc trưng tiến độ học tập theo từng dòng (không rò rỉ tương lai)."""
    if 'Target' in X.columns:
        raise ValueError('Không được truyền cột Target vào add_engineered_features.')

    out = add_flags(X) if add_no_eval_flag else X.copy()

    for sem in ['1st', '2nd']:
        enrolled_col = f'Curricular units {sem} sem (enrolled)'
        approved_col = f'Curricular units {sem} sem (approved)'
        eval_col = f'Curricular units {sem} sem (evaluations)'
        grade_col = f'Curricular units {sem} sem (grade)'
        without_col = f'Curricular units {sem} sem (without evaluations)'

        if enrolled_col in out.columns and approved_col in out.columns:
            out[f'{sem}_pass_rate'] = _safe_divide(
                out[approved_col], out[enrolled_col]
            )

        if enrolled_col in out.columns and eval_col in out.columns:
            out[f'{sem}_eval_per_unit'] = _safe_divide(
                out[eval_col], out[enrolled_col]
            )

        if enrolled_col in out.columns and without_col in out.columns:
            out[f'{sem}_without_eval_ratio'] = _safe_divide(
                out[without_col], out[enrolled_col]
            )

        if grade_col in out.columns and eval_col in out.columns:
            both_valid = out[grade_col].notna() & out[eval_col].notna()
            flag = ((out[grade_col] == 0) & (out[eval_col] > 0)).astype(float)
            out[f'{sem}_zero_grade_with_eval'] = flag.where(both_valid, np.nan)

    # Biến chênh lệch giữa kỳ 2 và kỳ 1: CHỈ tạo khi cả 2 học kỳ có mặt (T2)
    g1, g2 = 'Curricular units 1st sem (grade)', 'Curricular units 2nd sem (grade)'
    if g1 in out.columns and g2 in out.columns:
        out['delta_grade_2nd_1st'] = out[g2] - out[g1]

    if '1st_pass_rate' in out.columns and '2nd_pass_rate' in out.columns:
        out['delta_pass_rate_2nd_1st'] = out['2nd_pass_rate'] - out['1st_pass_rate']

    a1, a2 = 'Curricular units 1st sem (approved)', 'Curricular units 2nd sem (approved)'
    if a1 in out.columns and a2 in out.columns:
        out['delta_approved_2nd_1st'] = out[a2] - out[a1]

    return out


def get_feature_columns_after_engineering(raw_columns, use_engineered=True):
    """Trả về danh sách tên cột sau bước FeatureEngineer mà không cần fit."""
    raw_columns = list(raw_columns)
    dummy = pd.DataFrame(
        np.zeros((1, len(raw_columns)), dtype=float),
        columns=raw_columns,
    )
    if use_engineered:
        return list(add_engineered_features(dummy, add_no_eval_flag=True).columns)
    return list(add_flags(dummy).columns)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformer sklearn không trạng thái bọc bước tạo đặc trưng."""

    def __init__(self, use_engineered=True, add_no_eval_flag=True):
        self.use_engineered = use_engineered
        self.add_no_eval_flag = add_no_eval_flag

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame) and 'Target' in X.columns:
            raise ValueError('Target không được phép nằm trong tập đặc trưng.')
        self.feature_names_in_ = np.asarray(
            list(X.columns) if isinstance(X, pd.DataFrame) else []
        )
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_names_in_)
        if self.use_engineered:
            return add_engineered_features(X, add_no_eval_flag=self.add_no_eval_flag)
        if self.add_no_eval_flag:
            return add_flags(X)
        return X.copy()
