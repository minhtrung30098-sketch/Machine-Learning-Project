
# Các biến chưa xác định rõ thời điểm ghi nhận
UNCERTAIN = [
    'Debtor',
    'Tuition fees up to date',
    'Scholarship holder',
    'Unemployment rate',
    'Inflation rate',
    'GDP'
]


def feature_groups(columns, include_uncertain=False):
    """Phân nhóm đặc trưng theo thời điểm dự đoán."""

    excluded = ['Target']

    if not include_uncertain:
        excluded += UNCERTAIN

    # Thông tin tại thời điểm nhập học
    base = [
        c for c in columns
        if c not in excluded
        and not c.startswith('Curricular units')
    ]

    # Thông tin học kỳ 1
    s1 = [
        c for c in columns
        if c.startswith('Curricular units 1st sem')
    ]

    # Thông tin học kỳ 2
    s2 = [
        c for c in columns
        if c.startswith('Curricular units 2nd sem')
    ]

    groups = {
        'T0': base,
        'T1': base + s1,
        'T2': base + s1 + s2
    }

    # Kiểm tra tính nhất quán
    assert set(groups['T0']).issubset(groups['T1'])
    assert set(groups['T1']).issubset(groups['T2'])

    for name, features in groups.items():
        assert 'Target' not in features
        assert len(features) == len(set(features))

    return groups
