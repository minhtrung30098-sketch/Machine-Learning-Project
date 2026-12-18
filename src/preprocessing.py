
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# Danh sách biến danh mục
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
    'International'
]


def add_flags(X):
    """Tạo đặc trưng không có lượt đánh giá."""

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


def make_preprocessor(columns, scale_numeric=True,
                      min_frequency=30):
    """Tạo bộ tiền xử lý dùng chung cho các mô hình."""

    columns = list(columns)

    if 'Target' in columns:
        raise ValueError('Target không được dùng làm đặc trưng.')

    if len(columns) != len(set(columns)):
        raise ValueError('Danh sách đặc trưng bị trùng lặp.')

    # Phân loại đặc trưng
    cat = [
        c for c in columns
        if c in CATEGORICAL
        or c.endswith('_no_evaluation')
    ]

    num = [c for c in columns if c not in cat]

    # Tiền xử lý biến danh mục
    cat_pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('encode', OneHotEncoder(
            min_frequency=min_frequency,
            handle_unknown='infrequent_if_exist'
        ))
    ])

    # Tiền xử lý biến số
    num_steps = [
        ('impute', SimpleImputer(strategy='median'))
    ]

    if scale_numeric:
        num_steps.append(('scale', StandardScaler()))

    num_pipeline = Pipeline(num_steps)

    return ColumnTransformer([
        ('cat', cat_pipeline, cat),
        ('num', num_pipeline, num)
    ], remainder='drop')
