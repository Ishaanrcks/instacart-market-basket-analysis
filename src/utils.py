"""Data loading and small helpers shared by the notebooks."""
import contextlib
import sys

import numpy as np
import pandas as pd

from src import config

ORDER_DTYPES = {'order_id': np.int32, 'user_id': np.int32, 'eval_set': 'category',
                'order_number': np.int16, 'order_dow': np.int8, 'order_hour_of_day': np.int8,
                'days_since_prior_order': np.float32}
ORDER_PRODUCT_DTYPES = {'order_id': np.int32, 'product_id': np.int32,
                        'add_to_cart_order': np.int16, 'reordered': np.int8}


def reduce_memory(df):
    """
    This function reduce the dataframe memory usage by converting it's type for easier handling.

    Parameters: Dataframe
    Return: Dataframe
    """

    start_mem_usg = df.memory_usage().sum() / 1024**2
    print("Memory usage of properties dataframe is :",start_mem_usg," MB")

    for col in df.columns:
        if df[col].dtypes in ["int64", "int32", "int16"]:

            cmin = df[col].min()
            cmax = df[col].max()

            if cmin > np.iinfo(np.int8).min and cmax < np.iinfo(np.int8).max:
                df[col] = df[col].astype(np.int8)

            elif cmin > np.iinfo(np.int16).min and cmax < np.iinfo(np.int16).max:
                df[col] = df[col].astype(np.int16)

            elif cmin > np.iinfo(np.int32).min and cmax < np.iinfo(np.int32).max:
                df[col] = df[col].astype(np.int32)

        if df[col].dtypes in ["float64", "float32"]:

            cmin = df[col].min()
            cmax = df[col].max()

            # float32 is the smallest float kept: float16 loses precision and is not supported by xgboost/sklearn
            if cmin > np.finfo(np.float32).min and cmax < np.finfo(np.float32).max:
                df[col] = df[col].astype(np.float32)

    print("")
    print("___MEMORY USAGE AFTER COMPLETION:___")
    mem_usg = df.memory_usage().sum() / 1024**2
    print("Memory usage is: ",mem_usg," MB")
    print("This is ",100*mem_usg/start_mem_usg,"% of the initial size")

    return df


def in_sample(user_ids, frac):
    """Deterministic per-user sampling, so every notebook keeps the same customers."""
    if frac >= 1:
        return np.ones(len(user_ids), dtype=bool)
    hashed = (np.asarray(user_ids, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(2**32)
    return hashed / 2**32 < frac


def csv(name):
    """Path to a Kaggle file, which may be plain .csv or zipped .csv.zip (pandas reads both)."""
    path = config.DATA_DIR / name
    return path if path.exists() else path.with_name(name + '.zip')


def load_raw(sample_frac=None):
    """Read the Kaggle CSVs, keeping only a sample of customers. Returns a dict of DataFrames."""
    frac = config.SAMPLE_FRAC if sample_frac is None else sample_frac
    orders = pd.read_csv(csv('orders.csv'), dtype=ORDER_DTYPES)
    orders = orders[in_sample(orders.user_id, frac)].reset_index(drop=True)
    keep = set(orders.order_id)

    def read_order_products(name):
        df = pd.read_csv(csv(name), dtype=ORDER_PRODUCT_DTYPES)
        return df[df.order_id.isin(keep)].reset_index(drop=True)

    raw = {
        'orders': add_timeline(orders),
        'prior': read_order_products('order_products__prior.csv'),
        'train': read_order_products('order_products__train.csv'),
        'products': pd.read_csv(csv('products.csv'), dtype={'product_id': np.int32, 'aisle_id': np.int16,
                                                             'department_id': np.int8}),
        'aisles': pd.read_csv(csv('aisles.csv'), dtype={'aisle_id': np.int16}),
        'departments': pd.read_csv(csv('departments.csv'), dtype={'department_id': np.int8}),
    }
    raw['products'] = (raw['products'].merge(raw['aisles'], on='aisle_id', how='left')
                       .merge(raw['departments'], on='department_id', how='left'))
    print(f"Loaded {orders.user_id.nunique():,} customers ({frac:.0%} sample), "
          f"{len(orders):,} orders, {len(raw['prior']):,} prior order lines")
    return raw


def add_timeline(orders):
    """
    The data has no calendar dates, so rebuild each customer's own timeline:
    days_since_first_order = running total of days_since_prior_order.
    """
    orders = orders.sort_values(['user_id', 'order_number']).reset_index(drop=True)
    gaps = orders.days_since_prior_order.fillna(0)
    orders['days_since_first_order'] = gaps.groupby(orders.user_id).cumsum().astype(np.float32)
    return orders


def prior_lines(raw):
    """Prior order lines joined with order info and product names/aisles/departments."""
    df = raw['prior'].merge(raw['orders'].drop(columns='eval_set'), on='order_id', how='inner')
    return df.merge(raw['products'], on='product_id', how='left')


def save(df, name):
    path = config.OUTPUT_DIR / f'{name}.parquet'
    df.to_parquet(path, index=False)
    return path


def load(name):
    return pd.read_parquet(config.OUTPUT_DIR / f'{name}.parquet')


def lgb_eval(X, y):
    """Validation-set arguments for LightGBM's .fit(): 'eval_X/eval_y' on 4.7+, 'eval_set' on older versions."""
    import inspect
    import lightgbm as lgb
    if 'eval_X' in inspect.signature(lgb.LGBMModel.fit).parameters:
        return {'eval_X': (X,), 'eval_y': (y,)}
    return {'eval_set': [(X, y)]}


def savefig(fig, name):
    fig.savefig(config.PLOTS_DIR / f'{name}.png', bbox_inches='tight', dpi=120)


class _DropLines:
    """Wraps stderr and drops whole lines containing `text` (a line can arrive in several pieces)."""
    def __init__(self, stream, text):
        self.stream, self.text, self.buffer = stream, text, ''

    def write(self, s):
        self.buffer += s
        *lines, self.buffer = self.buffer.split('\n')
        for line in lines:
            if self.text not in line:
                self.stream.write(line + '\n')
        return len(s)

    def flush_rest(self):
        if self.buffer and self.text not in self.buffer:
            self.stream.write(self.buffer)

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextlib.contextmanager
def hide_stderr_lines(text):
    """Hide stderr lines containing `text` inside a `with` block; everything else is still shown."""
    old, sys.stderr = sys.stderr, _DropLines(sys.stderr, text)
    try:
        yield
    finally:
        sys.stderr.flush_rest()
        sys.stderr = old
