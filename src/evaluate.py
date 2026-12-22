"""Đọc dữ liệu, kiểm tra SHA-256 chỉ số chia tập và tính toán độ đo cho ML02."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

CLASSES = ['Dropout', 'Enrolled', 'Graduate']
DROPOUT_IDX = CLASSES.index('Dropout')


def sha256_file(path):
    """Tính mã băm SHA-256 của một file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(data_path):
    """Đọc data/raw/data.csv theo đúng quy ước Mốc 2."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f'Không tìm thấy {data_path}. Hãy chạy: python data/download_data.py'
        )
    df = pd.read_csv(data_path, sep=',', encoding='utf-8-sig')
    df.columns = df.columns.str.strip()
    df = df.rename(columns={df.columns[0]: 'Marital status'})
    if 'Target' not in df.columns:
        raise ValueError("Thiếu cột nhãn 'Target' trong dữ liệu.")
    return df


def load_splits(npz_path, data_path=None, verify_sha256=True, n_splits=5):
    """Tải và kiểm tra toàn vẹn chỉ số chia Train/Test và 5-fold CV từ Mốc 2."""
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    stored_sha = str(data['data_sha256'].item())

    if data_path is not None and verify_sha256:
        actual_sha = sha256_file(data_path)
        if actual_sha != stored_sha:
            raise ValueError(
                'SHA-256 của data.csv KHÔNG khớp với split_indices.npz!\n'
                f'  Lưu trong npz: {stored_sha}\n'
                f'  Thực tế:       {actual_sha}'
            )

    train_idx = data['train'].astype(int)
    test_idx = data['test'].astype(int)
    assert len(set(train_idx) & set(test_idx)) == 0, 'Train và Test bị trùng dòng!'

    pos_map = {int(idx): pos for pos, idx in enumerate(train_idx)}

    folds = []
    folds_pos = []
    seen_val = []
    for i in range(n_splits):
        f_tr = data[f'fold_{i}_train'].astype(int)
        f_va = data[f'fold_{i}_val'].astype(int)
        assert len(set(f_tr) & set(f_va)) == 0, f'Fold {i}: train/val trùng dòng!'
        assert len(set(f_tr) & set(test_idx)) == 0, f'Fold {i}: train lẫn test!'
        assert len(set(f_va) & set(test_idx)) == 0, f'Fold {i}: val lẫn test!'
        assert set(f_tr) | set(f_va) == set(train_idx), f'Fold {i}: thiếu mẫu train!'
        folds.append((f_tr, f_va))
        folds_pos.append((
            np.array([pos_map[int(x)] for x in f_tr], dtype=int),
            np.array([pos_map[int(x)] for x in f_va], dtype=int),
        ))
        seen_val.extend(f_va.tolist())

    assert len(seen_val) == len(train_idx) and set(seen_val) == set(train_idx), (
        'Tập validation qua 5 fold không phủ đúng 1 lần mỗi mẫu train!'
    )

    return {
        'train': train_idx,
        'test': test_idx,
        'folds': folds,
        'folds_pos': folds_pos,
        'data_sha256': stored_sha,
    }


def precision_at_k(y_true, dropout_proba, k_frac=0.10, positive_label='Dropout'):
    """Tỷ lệ Dropout thực tế trong top k_frac (làm tròn lên) có xác suất cao nhất."""
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(dropout_proba, dtype=float)
    if len(y_arr) != len(p_arr):
        raise ValueError('y_true và dropout_proba phải cùng độ dài.')
    if len(y_arr) == 0:
        return 0.0
    k = int(np.ceil(k_frac * len(y_arr)))
    k = max(1, min(k, len(y_arr)))
    order = np.argsort(-p_arr, kind='mergesort')
    top_k = order[:k]
    return float(np.mean(y_arr[top_k] == positive_label))


def compute_metrics(y_true, y_pred, y_proba=None, classes=CLASSES, k_frac=0.10):
    """Tính đầy đủ bộ chỉ số đánh giá cho phân loại 3 lớp ML02."""
    classes = list(classes)
    per_class_f1 = f1_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    per_class_rec = recall_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    per_class_prec = precision_score(
        y_true, y_pred, labels=classes, average=None, zero_division=0
    )
    d_i = classes.index('Dropout')
    e_i = classes.index('Enrolled')
    g_i = classes.index('Graduate')

    metrics = {
        'macro_f1': float(np.mean(per_class_f1)),
        'recall_dropout': float(per_class_rec[d_i]),
        'precision_dropout': float(per_class_prec[d_i]),
        'f1_dropout': float(per_class_f1[d_i]),
        'recall_enrolled': float(per_class_rec[e_i]),
        'f1_enrolled': float(per_class_f1[e_i]),
        'recall_graduate': float(per_class_rec[g_i]),
        'f1_graduate': float(per_class_f1[g_i]),
        'accuracy': float(accuracy_score(y_true, y_pred)),
    }

    if y_proba is not None:
        proba_arr = np.asarray(y_proba, dtype=float)
        dropout_p = proba_arr[:, d_i] if proba_arr.ndim == 2 else proba_arr
        metrics['precision_at_10'] = precision_at_k(
            y_true, dropout_p, k_frac=k_frac, positive_label='Dropout'
        )
    else:
        metrics['precision_at_10'] = np.nan

    return metrics


def summarize_fold_metrics(fold_metrics_list):
    """Tổng hợp danh sách dict chỉ số theo từng fold thành bảng mean ± std."""
    df_folds = pd.DataFrame(fold_metrics_list)
    rows = []
    for col in df_folds.columns:
        vals = df_folds[col].dropna()
        mean_v = float(vals.mean()) if len(vals) else np.nan
        std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append({
            'metric': col,
            'mean': mean_v,
            'std': std_v,
            'mean_pm_std': f'{mean_v:.4f} ± {std_v:.4f}' if not np.isnan(mean_v) else 'N/A',
        })
    return pd.DataFrame(rows)


def confusion_matrix_df(y_true, y_pred, classes=CLASSES):
    """Trả về ma trận nhầm lẫn dạng DataFrame có gắn nhãn hàng/cột rõ ràng."""
    cm = confusion_matrix(y_true, y_pred, labels=list(classes))
    return pd.DataFrame(
        cm,
        index=[f'Thật: {c}' for c in classes],
        columns=[f'Dự đoán: {c}' for c in classes],
    )
