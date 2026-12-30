"""
Feature building for the reorder model.

One row per (customer, product the customer bought before). The label says whether
that product is in the customer's next ("train") order.
"""
import numpy as np
import pandas as pd

from src.utils import prior_lines


def target_orders(orders):
    """Each customer's final order (train or test): the order we are predicting."""
    t = orders[orders.eval_set.isin(['train', 'test'])]
    return t[['user_id', 'order_id', 'eval_set', 'order_number', 'order_dow', 'order_hour_of_day',
              'days_since_prior_order', 'days_since_first_order']].rename(columns={
        'order_id': 'target_order_id', 'order_number': 'target_order_number', 'order_dow': 'target_dow',
        'order_hour_of_day': 'target_hour', 'days_since_prior_order': 'target_days_since_prior',
        'days_since_first_order': 'target_day'})


def user_features(prior, orders):
    prior_orders = orders[orders.eval_set == 'prior'].assign(
        gap_is_30=lambda o: (o.days_since_prior_order == 30).astype(np.float32))
    per_order = prior.groupby(['user_id', 'order_number']).agg(basket_size=('product_id', 'size'),
                                                               basket_reorder_rate=('reordered', 'mean'))
    u = prior_orders.groupby('user_id').agg(
        user_orders=('order_number', 'max'),
        user_mean_gap=('days_since_prior_order', 'mean'),
        user_std_gap=('days_since_prior_order', 'std'),
        user_share_30_gaps=('gap_is_30', 'mean'),
        user_avg_dow=('order_dow', 'mean'),
        user_avg_hour=('order_hour_of_day', 'mean'),
        user_last_gap=('days_since_prior_order', 'last'),
    )
    u = u.join(per_order.groupby('user_id').agg(user_avg_basket=('basket_size', 'mean'),
                                                user_std_basket=('basket_size', 'std'),
                                                user_last_basket=('basket_size', 'last'),
                                                user_avg_basket_reorder_rate=('basket_reorder_rate', 'mean')))
    u = u.join(prior.groupby('user_id').agg(user_total_items=('product_id', 'size'),
                                           user_distinct_products=('product_id', 'nunique'),
                                           user_reorder_rate=('reordered', 'mean')))
    u['user_distinct_share'] = u.user_distinct_products / u.user_total_items
    return u.reset_index()


def product_features(prior):
    p = prior.groupby('product_id').agg(
        prod_orders=('order_id', 'size'),
        prod_reorder_rate=('reordered', 'mean'),
        prod_users=('user_id', 'nunique'),
        prod_avg_cart_pos=('add_to_cart_order', 'mean'),
        aisle_id=('aisle_id', 'first'),
        department_id=('department_id', 'first'),
        product_name=('product_name', 'first'),
    )
    p['prod_is_organic'] = p.pop('product_name').str.contains('organic', case=False).astype(np.int8)
    # share of buyers who came back for it at least once more
    times_bought = prior.groupby(['product_id', 'user_id']).size()
    p['prod_repeat_buyer_rate'] = (times_bought > 1).groupby('product_id').mean()

    aisle_orders = prior.groupby('aisle_id').size()
    p['prod_aisle_share'] = p.prod_orders / p.aisle_id.map(aisle_orders)
    p['aisle_reorder_rate'] = p.aisle_id.map(prior.groupby('aisle_id')['reordered'].mean())
    p['dept_reorder_rate'] = p.department_id.map(prior.groupby('department_id')['reordered'].mean())

    # typical repurchase cycle: median days between two purchases of the product by the same customer
    p['prod_median_cycle'] = repurchase_gaps(prior).groupby('product_id')['gap_days'].median()
    return p.reset_index()


def repurchase_gaps(prior):
    """Days between consecutive purchases of the same product by the same customer."""
    s = prior[['user_id', 'product_id', 'order_number', 'days_since_first_order']].sort_values(
        ['user_id', 'product_id', 'order_number'])
    s['gap_days'] = s.groupby(['user_id', 'product_id'])['days_since_first_order'].diff()
    s['gap_orders'] = s.groupby(['user_id', 'product_id'])['order_number'].diff()
    return s.dropna(subset=['gap_days'])


def user_product_features(prior, users, targets):
    up = prior.groupby(['user_id', 'product_id']).agg(
        up_orders=('order_id', 'size'),
        up_first_order=('order_number', 'min'),
        up_last_order=('order_number', 'max'),
        up_avg_cart_pos=('add_to_cart_order', 'mean'),
        up_last_day=('days_since_first_order', 'max'),
    ).reset_index()
    up = up.merge(users[['user_id', 'user_orders']], on='user_id', how='left')
    up = up.merge(targets[['user_id', 'target_day']], on='user_id', how='left')

    up['up_order_rate'] = up.up_orders / up.user_orders
    up['up_order_rate_since_first'] = up.up_orders / (up.user_orders - up.up_first_order + 1)
    up['up_orders_since_last'] = up.user_orders - up.up_last_order

    # timing: how long since the customer last bought it, compared with their usual gap for it
    gaps = repurchase_gaps(prior).groupby(['user_id', 'product_id'])['gap_days'].agg(
        up_mean_gap_days='mean', up_std_gap_days='std').reset_index()
    up = up.merge(gaps, on=['user_id', 'product_id'], how='left')
    up['up_days_since_last'] = up.target_day - up.up_last_day
    up['up_gap_ratio'] = up.up_days_since_last / up.up_mean_gap_days.replace(0, np.nan)

    # recent behaviour: streak = bought in each of the last N orders, plus counts in last 3/5 orders
    recent = prior[['user_id', 'product_id', 'order_number']].merge(users[['user_id', 'user_orders']], on='user_id')
    recent['orders_ago'] = recent.user_orders - recent.order_number
    recent = recent.sort_values(['user_id', 'product_id', 'orders_ago'])
    recent['rank'] = recent.groupby(['user_id', 'product_id']).cumcount()
    recent['on_streak'] = recent.orders_ago == recent['rank']
    recent['in_last_3'] = recent.orders_ago < 3
    recent['in_last_5'] = recent.orders_ago < 5
    recent['in_last_order'] = recent.orders_ago == 0
    agg = recent.groupby(['user_id', 'product_id']).agg(
        up_streak=('on_streak', 'sum'),
        up_in_last_3=('in_last_3', 'sum'),
        up_in_last_5=('in_last_5', 'sum'),
        up_in_last_order=('in_last_order', 'max'),
    ).reset_index()
    agg['up_in_last_order'] = agg.up_in_last_order.astype(np.int8)
    up = up.merge(agg, on=['user_id', 'product_id'], how='left')
    return up.drop(columns=['user_orders', 'target_day', 'up_last_day'])


def user_category_features(prior):
    """How much of each customer's shopping is in this aisle/department, and how often they reorder there."""
    ua = prior.groupby(['user_id', 'aisle_id']).agg(ua_items=('product_id', 'size'),
                                                     ua_reorder_rate=('reordered', 'mean')).reset_index()
    ua['ua_share'] = ua.ua_items / ua.groupby('user_id')['ua_items'].transform('sum')
    ud = prior.groupby(['user_id', 'department_id']).agg(ud_items=('product_id', 'size'),
                                                          ud_reorder_rate=('reordered', 'mean')).reset_index()
    ud['ud_share'] = ud.ud_items / ud.groupby('user_id')['ud_items'].transform('sum')
    return ua.drop(columns='ua_items'), ud.drop(columns='ud_items')


def build_reorder_dataset(raw):
    """Full modelling table: features for every (customer, previously bought product), with labels for train customers."""
    orders = raw['orders']
    prior = prior_lines(raw)
    targets = target_orders(orders)
    users = user_features(prior, orders)
    products = product_features(prior)
    up = user_product_features(prior, users, targets)
    ua, ud = user_category_features(prior)

    df = up.merge(products, on='product_id', how='left')
    df = df.merge(users, on='user_id', how='left')
    df = df.merge(targets, on='user_id', how='inner')
    df = df.merge(ua, on=['user_id', 'aisle_id'], how='left')
    df = df.merge(ud, on=['user_id', 'department_id'], how='left')

    train_items = raw['train'][['order_id', 'product_id']].assign(label=1)
    df = df.merge(train_items, left_on=['target_order_id', 'product_id'],
                  right_on=['order_id', 'product_id'], how='left').drop(columns='order_id')
    df['label'] = df.label.fillna(0).astype(np.int8)
    df.loc[df.eval_set == 'test', 'label'] = -1  # Kaggle test orders have no answers

    float_cols = df.select_dtypes('float64').columns
    df[float_cols] = df[float_cols].astype(np.float32)
    df['eval_set'] = df.eval_set.astype(str)
    return df


FEATURE_DESCRIPTIONS = {
    'up_orders': 'times the customer bought this product',
    'up_order_rate': "share of the customer's orders containing this product",
    'up_order_rate_since_first': 'share of orders containing it since they first bought it',
    'up_orders_since_last': 'orders since they last bought it',
    'up_days_since_last': 'days since they last bought it',
    'up_mean_gap_days': 'their usual days between buying it',
    'up_gap_ratio': "days since last bought ÷ usual gap ('due-ness')",
    'up_streak': 'bought in each of the last N orders',
    'up_in_last_order': 'was in their last order',
    'up_in_last_3': 'times in their last 3 orders',
    'up_in_last_5': 'times in their last 5 orders',
    'up_avg_cart_pos': 'how early they usually add it to the cart',
    'up_first_order': 'order number when they first bought it',
    'up_last_order': 'order number when they last bought it',
    'prod_reorder_rate': 'how often anyone reorders this product',
    'prod_repeat_buyer_rate': 'share of buyers who bought it again',
    'prod_orders': 'product popularity (total orders)',
    'prod_median_cycle': 'typical repurchase cycle of the product (days)',
    'prod_aisle_share': "product's share of its aisle",
    'user_orders': 'number of past orders by the customer',
    'user_reorder_rate': 'how often the customer reorders in general',
    'user_avg_basket': "customer's average basket size",
    'user_mean_gap': "customer's average days between orders",
    'target_days_since_prior': 'days since the previous order (for the order being predicted)',
    'target_order_number': 'order number being predicted',
    'ua_share': "customer's share of items from this aisle",
    'ua_reorder_rate': 'how often the customer reorders in this aisle',
    'ud_share': "customer's share of items from this department",
    'ud_reorder_rate': 'how often the customer reorders in this department',
}


def describe_feature(name):
    return FEATURE_DESCRIPTIONS.get(name, name.replace('_', ' '))


# columns that identify rows or would leak the answer; everything else is a model feature
NON_FEATURES = ['user_id', 'product_id', 'target_order_id', 'eval_set', 'label', 'aisle_id', 'department_id']


def feature_columns(df):
    return [c for c in df.columns if c not in NON_FEATURES]
