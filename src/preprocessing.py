from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Danh sách 17 biến danh mục gốc (giữ nguyên tương thích Tuần 2)
CATEGORICAL = [
    'Marital status',
    'Application mode',
    'Course',
    'Daytime/evening attendance',
    'Previous qualification',
    'Nacionality',
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    'Displaced',
    'Educational special needs',
    'Debtor',
    'Tuition fees up to date',
    'Gender',
    'Scholarship holder',
    'International',
]


def add_flags(X):
    """Tạo cờ nhị phân không có lượt đánh giá theo từng học kỳ có mặt."""
    X = X.copy()
    for sem in ['1st', '2nd']:
        col = f'Curricular units {sem} sem (evaluations)'
        if col in X.columns:
            X[f'{sem}_no_evaluation'] = (
                X[col].eq(0)
                .where(X[col].notna())
                .astype(float)
            )
    return X


def split_feature_types(columns):
    """Tách danh sách cột thành (danh_mục_và_cờ, biến_số)."""
    columns = list(columns)
    cat = [
        c for c in columns
        if c in CATEGORICAL
        or c.endswith('_no_evaluation')
        or c.endswith('_zero_grade_with_eval')
    ]
    num = [c for c in columns if c not in cat]
    return cat, num


def make_preprocessor(columns, scale_numeric=True, min_frequency=30,
                      sparse_output=True):
    """Tạo bộ tiền xử lý ColumnTransformer dùng chung cho các mô hình.

    Lưu ý: đặt sparse_output=False khi dùng với HistGradientBoostingClassifier.
    """
    columns = list(columns)

    if 'Target' in columns:
        raise ValueError('Target không được dùng làm đặc trưng.')

    if len(columns) != len(set(columns)):
        raise ValueError('Danh sách đặc trưng bị trùng lặp.')

    cat, num = split_feature_types(columns)

    transformers = []
    if cat:
        cat_pipeline = Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent')),
            ('encode', OneHotEncoder(
                min_frequency=min_frequency,
                handle_unknown='infrequent_if_exist',
                sparse_output=sparse_output,
            )),
        ])
        transformers.append(('cat', cat_pipeline, cat))

    if num:
        num_steps = [('impute', SimpleImputer(strategy='median'))]
        if scale_numeric:
            num_steps.append(('scale', StandardScaler()))
        num_pipeline = Pipeline(num_steps)
        transformers.append(('num', num_pipeline, num))

    return ColumnTransformer(transformers, remainder='drop')
