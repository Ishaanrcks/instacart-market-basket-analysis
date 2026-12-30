"""Honest model evaluation: customer-level splits, tuned thresholds and basket-level F1."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit

from src import config


def split_by_customer(df, valid_size=0.2, test_size=0.2, group='user_id'):
    """Train / validation / test split where each customer lands in exactly one part."""
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config.RANDOM_STATE)
    rest_idx, test_idx = next(outer.split(df, groups=df[group]))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=valid_size / (1 - test_size), random_state=config.RANDOM_STATE)
    train_idx, valid_idx = next(inner.split(rest, groups=rest[group]))
    train, valid = rest.iloc[train_idx], rest.iloc[valid_idx]
    assert not set(train[group]) & set(test[group]) and not set(valid[group]) & set(test[group])
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def best_f1_threshold(y_true, prob):
    """Cut-off that maximises F1 (instead of the arbitrary 0.5)."""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    return float(thresholds[np.argmax(f1[:-1])])


def score(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {'ROC AUC': roc_auc_score(y_true, prob),
            'PR AUC': average_precision_score(y_true, prob),
            'F1': f1_score(y_true, pred),
            'Precision': precision_score(y_true, pred, zero_division=0),
            'Recall': recall_score(y_true, pred),
            'Threshold': threshold}


def basket_f1(df, prob_col='prob', threshold=0.2, none_threshold=None):
    """
    Kaggle-style score: for every order, compare the predicted basket of reorders with the real one,
    compute F1, then average over orders. 'None' counts as an item: it is correct when the customer
    reordered nothing. We predict 'None' when no product passes the threshold, or when the chance of
    no reorders at all, prod(1 - p), is above none_threshold.
    """
    prob = df[prob_col].to_numpy()
    pred = prob >= threshold
    label = df.label.to_numpy() == 1
    per_user = pd.DataFrame({'user_id': df.user_id.to_numpy(), 'n_pred': pred, 'n_true': label,
                             'hits': pred & label, 'log_none': np.log(np.clip(1 - prob, 1e-12, None))}
                            ).groupby('user_id').sum()
    none_true = per_user.n_true == 0
    none_pred = per_user.n_pred == 0
    if none_threshold is not None:
        none_pred |= np.exp(per_user.log_none) >= none_threshold
    hits = per_user.hits + (none_true & none_pred)
    n_true = per_user.n_true + none_true
    n_pred = per_user.n_pred + none_pred
    return float((2 * hits / (n_true + n_pred)).mean())


def tune_basket_threshold(df, prob_col='prob', thresholds=np.arange(0.05, 0.55, 0.025),
                          none_thresholds=(None, 0.3, 0.5, 0.7)):
    """Grid-search the product cut-off and the 'None' cut-off for the best average basket F1."""
    results = [(t, n, basket_f1(df, prob_col, t, n)) for t in thresholds for n in none_thresholds]
    res = pd.DataFrame(results, columns=['threshold', 'none_threshold', 'basket_f1'])
    return res.sort_values('basket_f1', ascending=False).reset_index(drop=True)


def results_table(rows):
    """rows: {model name: score dict} -> tidy DataFrame sorted by PR AUC."""
    return pd.DataFrame(rows).T.sort_values('PR AUC', ascending=False).round(4)
