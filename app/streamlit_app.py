"""
Instacart analytics dashboard: business overview, customer segments, market baskets, churn,
model performance and a per-customer explorer.

Reads the result files written by notebooks 01-12 from data/outputs/ (from a Kaggle run: unzip
dashboard_data.zip there). If that folder is empty it falls back to the small demo set in app/demo_data/.
Run from the project folder:
    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

st.set_page_config(page_title='Instacart Analytics', layout='wide')

BLUE, LIGHT_BLUE, GRAY = '#2a78d6', '#86b6ef', '#8a8984'
DAY_NOTE = "Kaggle doesn't name the days; days 0 and 1 are by far the busiest, so they are treated as the weekend."


# ---------------------------------------------------------------- data
# full results from your own run if present, otherwise the demo set that ships with the repo
DEMO_DIR = Path(__file__).resolve().parent / 'demo_data'
DEMO = not (config.OUTPUT_DIR / 'dashboard_kpis.json').exists() and DEMO_DIR.exists()
DATA_DIR = DEMO_DIR if DEMO else config.OUTPUT_DIR


@st.cache_data
def load(name):
    path = DATA_DIR / f'{name}.parquet'
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data
def load_json(name):
    path = DATA_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


def need(df, notebook):
    """Show a hint and return False when a notebook's results are missing."""
    if df is None:
        st.info(f'Run notebook {notebook} to fill this section (its results are not in {DATA_DIR}).')
        return False
    return True


def pct(x):
    return f'{x:.0%}'


def download(df, label, file_name):
    st.download_button(label, df.to_csv(index=False).encode(), file_name=file_name, mime='text/csv')


def nice_columns(df):
    """'model' -> 'Model', 'hit rate@10' -> 'Hit rate@10' for display."""
    return df.rename(columns=lambda c: c[:1].upper() + c[1:])


def bar(df, x, y, x_title, y_title=None, fmt=',.0f', sort='-x', tooltip=None, label_limit=340):
    """Horizontal bar chart with one series and a full-length label on every bar."""
    chart = alt.Chart(df).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
        x=alt.X(x, title=x_title, axis=alt.Axis(format=fmt, tickCount=6)),
        y=alt.Y(y, title=y_title, sort=sort, axis=alt.Axis(labelLimit=label_limit)),
        tooltip=tooltip or [y, alt.Tooltip(x, format=fmt)])
    return chart.properties(height=alt.Step(24))


products = load('products')
names = products.set_index('product_id') if products is not None else None
segments, rfm, timing = load('user_segments'), load('rfm'), load('next_order_predictions')

customers = None
if rfm is not None or segments is not None or timing is not None:
    parts = [d.set_index('user_id') for d in [segments, rfm, timing] if d is not None]
    customers = pd.concat(parts, axis=1).reset_index()


# ---------------------------------------------------------------- pages
def overview():
    st.title('Business overview')
    kpis = load_json('dashboard_kpis.json')
    if not kpis:
        need(None, '12')
        return
    st.caption(f"Based on a {kpis['sample_frac']:.0%} sample of customers, picked the same way in every notebook. "
               'The data has no prices or calendar dates.')
    c = st.columns(3)
    c[0].metric('Customers', f"{kpis['customers']:,}")
    c[1].metric('Orders', f"{kpis['orders']:,}")
    c[2].metric('Items ordered', f"{kpis['order_lines']:,}")
    c = st.columns(3)
    c[0].metric('Average basket', f"{kpis['avg_basket']:.1f} items")
    c[1].metric('Reorder rate', pct(kpis['reorder_rate']), help='Share of items the customer had bought before')
    c[2].metric('Typical gap between orders', f"{kpis['median_days_between_orders']:.0f} days", help='Median')

    left, right = st.columns(2)
    with left:
        st.subheader('When do customers order?')
        by_time = load('dashboard_orders_by_time')
        if need(by_time, '12'):
            by_time = by_time.assign(day='Day ' + by_time.order_dow.astype(str))
            st.altair_chart(alt.Chart(by_time).mark_rect().encode(
                x=alt.X('order_hour_of_day:O', title='Hour of day'),
                y=alt.Y('day:O', title=None),
                color=alt.Color('orders:Q', title='Orders', scale=alt.Scale(scheme='blues')),
                tooltip=[alt.Tooltip('day', title='Day'), alt.Tooltip('order_hour_of_day', title='Hour'),
                         alt.Tooltip('orders', format=',')]).properties(height=260), width='stretch')
            st.caption(DAY_NOTE)
    with right:
        st.subheader('Habits form fast')
        habit = load('dashboard_habit_curve')
        if need(habit, '12'):
            st.altair_chart(alt.Chart(habit).mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
                x=alt.X('order_number:Q', title="Customer's order number"),
                y=alt.Y('reorder_rate:Q', title='Share of items reordered', axis=alt.Axis(format='%')),
                tooltip=[alt.Tooltip('order_number', title='Order #'),
                         alt.Tooltip('reorder_rate', title='Reorder rate', format='.0%')]).properties(height=260),
                width='stretch')
            first, tenth = habit.reorder_rate.iloc[0], habit.set_index('order_number').reorder_rate.get(10)
            if tenth is not None:
                st.caption(f'{first:.0%} of items are reorders on the 2nd order, {tenth:.0%} by the 10th: '
                           'the first few orders decide the habit.')

    left, right = st.columns(2)
    with left:
        st.subheader('Departments')
        dept = load('dashboard_departments')
        if need(dept, '12'):
            st.altair_chart(bar(dept, 'share_of_lines:Q', 'department:N', 'Share of all items', fmt='.0%',
                                tooltip=['department', alt.Tooltip('share_of_lines', title='Share', format='.1%'),
                                         alt.Tooltip('reorder_rate', title='Reorder rate', format='.0%'),
                                         alt.Tooltip('weekend_share', title='Bought at weekend', format='.0%')]),
                            width='stretch')
    with right:
        st.subheader('Days between orders')
        gaps = load('dashboard_order_gaps')
        if need(gaps, '12'):
            st.altair_chart(alt.Chart(gaps).mark_bar(color=BLUE, cornerRadiusEnd=3).encode(
                x=alt.X('days:O', title='Days since previous order'),
                y=alt.Y('orders:Q', title='Orders', axis=alt.Axis(format=',.0f')),
                tooltip=['days', alt.Tooltip('orders', format=',')]).properties(height=300), width='stretch')
            peak = gaps[gaps.days < 30].sort_values('orders').days.iloc[-1]
            capped = gaps.set_index('days').orders.get(30, 0) / gaps.orders.sum()
            st.caption(f'Most common gap: {peak} days. {capped:.0%} of gaps show as 30 days, because the data '
                       'caps every longer wait at 30.')

    st.subheader('Top products')
    top = load('dashboard_top_products')
    if need(top, '12'):
        pick = st.multiselect('Department', sorted(top.department.unique()), placeholder='All departments')
        view = top[top.department.isin(pick)] if pick else top
        st.dataframe(view[['product_name', 'aisle', 'department', 'order_lines', 'customers', 'reorder_rate']].head(50),
                     column_config={
                         'product_name': 'Product', 'aisle': 'Aisle', 'department': 'Department', 'order_lines': st.column_config.NumberColumn('Times bought', format='localized'),
                         'customers': st.column_config.NumberColumn('Customers', format='localized'),
                         'reorder_rate': st.column_config.ProgressColumn('Reorder rate', min_value=0, max_value=1, format='percent')},
                     hide_index=True, width='stretch')


def segments_page():
    st.title('Customer segments')
    profiles = load('segment_profiles')
    if need(profiles, '03'):
        st.caption('K-Means clusters on what each customer buys (aisle mix) and how they shop. '
                   'Names and actions are generated from the data.')
        profiles = profiles.sort_values('customers', ascending=False)
        st.altair_chart(bar(profiles, 'share:Q', 'name:N', 'Share of customers', fmt='.0%',
                            tooltip=[alt.Tooltip('name', title='Segment'), alt.Tooltip('customers', format=','),
                                     alt.Tooltip('share', format='.0%')]), width='stretch')
        st.dataframe(profiles[['name', 'customers', 'days_between_orders', 'basket_size', 'reorder_rate',
                               'distinctive aisles', 'action']],
                     column_config={'name': 'Segment', 'customers': st.column_config.NumberColumn('Customers', format='localized'),
                                    'days_between_orders': st.column_config.NumberColumn('Days between orders', format='%.0f'),
                                    'basket_size': st.column_config.NumberColumn('Basket size', format='%.1f'),
                                    'reorder_rate': st.column_config.NumberColumn('Reorder rate', format='percent'),
                                    'distinctive aisles': 'Buys more than average', 'action': 'Suggested action'},
                     hide_index=True, width='stretch')

    st.subheader('RFM groups')
    if need(rfm, '01'):
        st.caption('Recency (days since last order), Frequency (orders) and basket size in place of Monetary, '
                   'since the data has no prices.')
        groups = rfm.groupby('rfm_segment').agg(customers=('user_id', 'size'), recency_days=('recency_days', 'mean'),
                                                orders=('frequency', 'mean'), avg_basket=('avg_basket', 'mean'))
        groups['share'] = groups.customers / groups.customers.sum()
        groups = groups.sort_values('customers', ascending=False).reset_index()
        left, right = st.columns([2, 3])
        left.altair_chart(bar(groups, 'share:Q', 'rfm_segment:N', 'Share of customers', fmt='.0%',
                              tooltip=[alt.Tooltip('rfm_segment', title='Group'), alt.Tooltip('customers', format=','),
                                       alt.Tooltip('share', format='.0%')]), width='stretch')
        right.dataframe(groups.drop(columns='share'), column_config={
            'rfm_segment': 'Group', 'customers': st.column_config.NumberColumn('Customers', format='localized'),
            'recency_days': st.column_config.NumberColumn('Days since last order', format='%.1f'),
            'orders': st.column_config.NumberColumn('Orders', format='%.1f'),
            'avg_basket': st.column_config.NumberColumn('Basket size', format='%.1f')}, hide_index=True, width='stretch')

    if segments is not None and rfm is not None:
        st.subheader('Segment x RFM group')
        both = segments.merge(rfm[['user_id', 'rfm_segment']], on='user_id')
        mix = pd.crosstab(both.segment_name, both.rfm_segment, normalize='index').stack().rename('share').reset_index()
        st.altair_chart(alt.Chart(mix).mark_rect().encode(
            x=alt.X('rfm_segment:N', title='RFM group', axis=alt.Axis(labelAngle=0)),
            y=alt.Y('segment_name:N', title=None, axis=alt.Axis(labelLimit=340)),
            color=alt.Color('share:Q', title='Share of segment', scale=alt.Scale(scheme='blues'), legend=alt.Legend(format='%')),
            tooltip=[alt.Tooltip('segment_name', title='Segment'), alt.Tooltip('rfm_segment', title='RFM group'),
                     alt.Tooltip('share', format='.0%')]).properties(height=40 * mix.segment_name.nunique() + 60),
            width='stretch')
        st.caption('Read across a row: how each segment splits into loyal, at-risk and new customers.')

    if customers is not None:
        st.subheader('Export a customer list')
        cols = st.columns(2)
        seg_pick = cols[0].multiselect('Segment', sorted(customers.segment_name.dropna().unique())
                                       if 'segment_name' in customers else [], placeholder='All')
        rfm_pick = cols[1].multiselect('RFM group', sorted(customers.rfm_segment.dropna().unique())
                                       if 'rfm_segment' in customers else [], placeholder='All')
        view = customers
        if seg_pick:
            view = view[view.segment_name.isin(seg_pick)]
        if rfm_pick:
            view = view[view.rfm_segment.isin(rfm_pick)]
        st.write(f'{len(view):,} customers')
        download(view, 'Download as CSV', 'customer_list.csv')


def basket_page():
    st.title('Market basket')
    st.caption('**Lift** = how many times more likely the second item is when the first is in the basket '
               '(1 = no link). **Confidence** = share of baskets with the first item that also have the second.')
    level = st.radio('Level', ['product', 'aisle', 'department'], horizontal=True, format_func=str.title)
    rules = load(f'basket_rules_{level}')
    if need(rules, '02'):
        cols = st.columns([2, 1, 1])
        search = cols[0].text_input('Search', placeholder=f'Type a {level} name')
        min_lift = cols[1].slider('Minimum lift', 1.0, float(max(1.5, np.ceil(rules.lift.max()))), 1.0, 0.5)
        min_conf = cols[2].slider('Minimum confidence', 0.0, 1.0, 0.0, 0.05)
        view = rules[(rules.lift >= min_lift) & (rules.confidence >= min_conf)]
        if search:
            hit = view.antecedents.str.contains(search, case=False) | view.consequents.str.contains(search, case=False)
            view = view[hit]
        view = view.sort_values('lift', ascending=False)
        st.write(f'{len(view):,} rules')
        if len(view):
            top = view.head(15).assign(rule=lambda d: d.antecedents + '  →  ' + d.consequents)
            st.altair_chart(bar(top, 'lift:Q', 'rule:N', 'Lift', fmt='.1f',
                                tooltip=['rule', alt.Tooltip('lift', format='.1f'), alt.Tooltip('confidence', format='.0%'),
                                         alt.Tooltip('support', title='Share of all baskets', format='.2%')]),
                            width='stretch')
            st.dataframe(view, column_config={
                'antecedents': 'If the basket has', 'consequents': 'it also tends to have',
                'support': st.column_config.NumberColumn('Share of baskets', format='%.3f'),
                'confidence': st.column_config.NumberColumn('Confidence', format='percent'),
                'lift': st.column_config.NumberColumn('Lift', format='%.1f')}, hide_index=True, width='stretch')
            download(view, 'Download rules as CSV', f'basket_rules_{level}.csv')

    st.subheader('Similar products')
    emb = load('product_embeddings')
    if need(emb, '04') and names is not None:
        st.caption('From product embeddings (Word2Vec on baskets): products that appear in similar baskets. '
                   'Useful for "you might also like" and "out of stock? try this".')
        vectors = emb.set_index('product_id')
        vectors = vectors[vectors.index.isin(names.index)]
        top = load('dashboard_top_products')
        popular = [p for p in (top.product_id if top is not None else []) if p in vectors.index]
        options = popular + sorted(set(vectors.index) - set(popular), key=lambda p: names.product_name[p])
        pick = st.selectbox('Product', options, format_func=lambda p: names.product_name[p])
        unit = vectors.to_numpy() / np.linalg.norm(vectors.to_numpy(), axis=1, keepdims=True)
        sims = unit @ unit[vectors.index.get_loc(pick)]
        best = np.argsort(-sims)[1:11]
        similar = pd.DataFrame({'product': names.product_name[vectors.index[best]].values,
                                'aisle': names.aisle[vectors.index[best]].values, 'similarity': sims[best]})
        st.dataframe(similar, column_config={'product': 'Product', 'aisle': 'Aisle', 'similarity': st.column_config.ProgressColumn(
            'Similarity', min_value=0, max_value=1, format='%.2f')}, hide_index=True, width='stretch')


def churn_page():
    st.title('Churn and retention')
    if not need(timing, '05'):
        return
    st.caption('**At risk** = waits 30+ days before the next order (the longest gap the data records). '
               'Every customer is scored by a LightGBM model that never saw them (5-fold cross-validation).')
    results = load('timing_churn_results')
    high = timing.churn_risk >= 0.5
    c = st.columns(3)
    c[0].metric('High-risk customers', f'{high.sum():,} ({high.mean():.0%})',
                help='Predicted chance of lapsing is 50% or more')
    c[1].metric('Average churn risk', pct(timing.churn_risk.mean()))
    c[2].metric('Predicted days to next order', f'{timing.predicted_days_to_next_order.median():.0f}', help='Median')

    left, right = st.columns(2)
    with left:
        st.subheader('Does the model find the right customers?')
        deciles = load('churn_deciles')
        if need(deciles, '05'):
            base = alt.Chart(deciles)
            chart = base.mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                x=alt.X('decile:O', title='Risk group (10 = highest predicted risk)', axis=alt.Axis(labelAngle=0)),
                y=alt.Y('lapse_rate:Q', title='Actually lapsed', axis=alt.Axis(format='%')),
                tooltip=[alt.Tooltip('decile', title='Risk group'), alt.Tooltip('lapse_rate', title='Lapsed', format='.0%')])
            rule = base.mark_rule(color=GRAY, strokeDash=[4, 4]).encode(y='mean(average):Q')
            st.altair_chart((chart + rule).properties(height=280), width='stretch')
            top_rate, avg = deciles.lapse_rate.iloc[-1], deciles.average.iloc[0]
            st.caption(f'In the riskiest 10%, {top_rate:.0%} lapsed, against {avg:.0%} on average (dashed line): '
                       f'{top_rate / avg:.1f}x. Win-back offers go furthest here.')
    with right:
        st.subheader('Risk by segment')
        if customers is not None and 'segment_name' in customers:
            by_seg = (customers.assign(high=customers.churn_risk >= 0.5).groupby('segment_name')
                      .agg(customers=('user_id', 'size'), high_risk_share=('high', 'mean')).reset_index())
            st.altair_chart(bar(by_seg, 'high_risk_share:Q', 'segment_name:N', 'Share at high risk',
                                fmt='.0%', label_limit=200, tooltip=[alt.Tooltip('segment_name', title='Segment'),
                                                    alt.Tooltip('high_risk_share', title='High risk', format='.0%'),
                                                    alt.Tooltip('customers', format=',')]), width='stretch')
        else:
            need(None, '03')

    if results is not None:
        st.subheader('Model vs simple rules')
        cols = st.columns(2)
        for col, (task, g) in zip(cols, results.groupby('task', sort=False)):
            col.markdown(f'**{task}**')
            col.dataframe(g[['model', 'value']].rename(columns={'model': 'Method', 'value': g.metric.iloc[0]}),
                          hide_index=True, width='stretch')
        st.caption('MAE: average error in days (lower is better). PR AUC: how well at-risk customers are ranked '
                   '(higher is better).')

    st.subheader('Win-back list')
    cols = st.columns(2)
    n = cols[0].slider('Customers', 100, 5000, 1000, 100)
    seg_pick = (cols[1].multiselect('Segment', sorted(customers.segment_name.dropna().unique()), placeholder='All')
                if customers is not None and 'segment_name' in customers else [])
    view = customers if customers is not None else timing
    if seg_pick:
        view = view[view.segment_name.isin(seg_pick)]
    view = view.sort_values('churn_risk', ascending=False).head(n)
    show = [c for c in ['user_id', 'segment_name', 'rfm_segment', 'churn_risk', 'predicted_days_to_next_order',
                        'recency_days', 'frequency'] if c in view]
    st.dataframe(view[show].head(200), column_config={
        'user_id': st.column_config.NumberColumn('Customer', format='%d'), 'segment_name': 'Segment', 'rfm_segment': 'RFM group',
        'churn_risk': st.column_config.ProgressColumn('Churn risk', min_value=0, max_value=1, format='percent'),
        'predicted_days_to_next_order': st.column_config.NumberColumn('Predicted days to next order', format='%.0f'),
        'recency_days': st.column_config.NumberColumn('Days since last order', format='%.0f'),
        'frequency': st.column_config.NumberColumn('Orders', format='%d')}, hide_index=True, width='stretch')
    download(view[show], f'Download all {len(view):,} as CSV', 'win_back_list.csv')


def models_page():
    st.title('Model performance')
    st.caption('All scores are on **test customers** the models never saw. Each model is compared with a simple rule, '
               'so you can see what it adds.')
    results = load('reorder_model_results')
    st.subheader('Which products will a customer reorder?')
    if need(results, '07'):
        results = results.assign(kind=np.where(results.model.str.startswith('Rule'), 'Simple rule', 'Model'))
        st.altair_chart(alt.Chart(results).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X('PR AUC:Q', title='PR AUC (higher = better)', axis=alt.Axis(tickCount=6)),
            y=alt.Y('model:N', title=None, sort='-x', axis=alt.Axis(labelLimit=340)),
            color=alt.Color('kind:N', title=None, scale=alt.Scale(domain=['Model', 'Simple rule'], range=[BLUE, GRAY]),
                            legend=alt.Legend(orient='bottom')),
            tooltip=['model', alt.Tooltip('PR AUC', format='.3f'), alt.Tooltip('ROC AUC', format='.3f'),
                     alt.Tooltip('F1', format='.3f')]).properties(height=alt.Step(24)), width='stretch')
        best, rule = results[results.kind == 'Model'].iloc[0], results[results.kind == 'Simple rule']['PR AUC'].max()
        st.caption(f"Best: {best.model}, PR AUC {best['PR AUC']:.3f} vs {rule:.3f} for the best rule "
                   f"({best['PR AUC'] / rule - 1:+.0%}). ROC AUC {best['ROC AUC']:.3f}. "
                   'PR AUC is used because only about 1 in 10 candidate products is reordered.')
        st.dataframe(results.drop(columns='kind').rename(columns={'model': 'Model'}), hide_index=True, width='stretch')

    shap_imp = load('shap_importance')
    st.subheader('What drives a reorder? (SHAP)')
    if need(shap_imp, '08'):
        top = shap_imp.head(12)
        st.altair_chart(bar(top, 'average_impact:Q', 'meaning:N', 'Average impact on the prediction', fmt='.2f',
                            tooltip=[alt.Tooltip('meaning', title='Feature'), alt.Tooltip('feature', title='Column'),
                                     alt.Tooltip('average_impact', format='.3f'),
                                     alt.Tooltip('higher_value_means', title='Higher value means')]), width='stretch')

    left, right = st.columns(2)
    with left:
        st.subheader('Recommending new products')
        rec = load('recommender_results')
        if need(rec, '10'):
            st.dataframe(nice_columns(rec), hide_index=True, width='stretch')
            st.caption('Hit rate@10: share of customers who bought at least one of the 10 suggested new products.')
    with right:
        st.subheader('Next basket from order sequences')
        seq = load('sequence_results')
        if need(seq, '09'):
            st.dataframe(nice_columns(seq), hide_index=True, width='stretch')
            st.caption('A GRU neural network against simple "buy your usual" rules.')
    other = load('other_predictions')
    st.subheader('Other next-order predictions')
    if need(other, '11'):
        st.dataframe(other, hide_index=True, width='stretch')


def explorer_page():
    st.title('Customer explorer')
    predictions = load('basket_predictions')
    if not need(predictions, '07') or names is None:
        return
    cfg = load_json('models/reorder_config.json')
    history, recs = load('user_history'), load('recommendations')

    cols = st.columns([2, 2, 3])
    pool_choice = cols[0].radio('Customers', ['Test customers', 'All customers'],
                                help="Test customers were never seen by the model, so their predictions are honest.")
    pool = predictions if pool_choice == 'All customers' else predictions[predictions.split == 'test']
    user_ids = sorted(pool.user_id.unique())
    if not user_ids:
        st.warning('No customers in this group.')
        return
    user_id = cols[1].selectbox('Customer ID', user_ids)
    threshold = cols[2].slider('Basket cut-off (chance needed to include a product)', 0.05, 0.9,
                               float(cfg.get('basket_threshold', 0.2)), 0.05,
                               help='Tuned in notebook 07 for the best basket F1. Lower = bigger, riskier baskets.')

    row = customers[customers.user_id == user_id] if customers is not None else pd.DataFrame()

    def value(col):
        return row[col].iloc[0] if col in row and len(row) else None

    # segment names are long, so they get their own line instead of a metric tile
    st.markdown(f"**Segment:** {value('segment_name') or '-'}")
    c = st.columns(3)
    c[0].metric('RFM group', value('rfm_segment') or '-')
    days, risk = value('predicted_days_to_next_order'), value('churn_risk')
    c[1].metric('Predicted days to next order', '-' if days is None else f'{days:.0f}')
    c[2].metric('Churn risk', '-' if risk is None else pct(risk), help='Chance of waiting 30+ days')

    tab_basket, tab_new, tab_history = st.tabs(['Predicted next basket', 'New products to try', 'Recent orders'])
    with tab_basket:
        mine = predictions[predictions.user_id == user_id].sort_values('prob', ascending=False)
        mine = mine.assign(product=mine.product_id.map(names.product_name), aisle=mine.product_id.map(names.aisle),
                           in_basket=mine.prob >= threshold)
        n_in = int(mine.in_basket.sum())
        st.subheader(f'{n_in} products predicted' if n_in else "Predicted: 'None' (no reorders expected)")
        st.dataframe(mine[['product', 'aisle', 'prob', 'in_basket']],
                     column_config={'product': 'Product', 'aisle': 'Aisle','prob': st.column_config.ProgressColumn('Chance of reorder', min_value=0, max_value=1,
                                                                            format='percent'),
                                    'in_basket': 'In basket?'}, hide_index=True, width='stretch')
        if mine.split.iloc[0] != 'test':
            st.caption('This customer was used to train the model, so these predictions are optimistic.')
    with tab_new:
        if need(recs, '10'):
            r = recs[recs.user_id == user_id].sort_values('rank')
            r = r.assign(product=r.product_id.map(names.product_name), aisle=r.product_id.map(names.aisle),
                         department=r.product_id.map(names.department))
            st.subheader('Never bought before, but likely to be liked')
            st.dataframe(r[['rank', 'product', 'aisle', 'department']], hide_index=True, width='stretch',
                         column_config={'rank': 'Rank', 'product': 'Product', 'aisle': 'Aisle', 'department': 'Department'})
    with tab_history:
        if need(history, '06'):
            h = history[history.user_id == user_id].sort_values(['order_number', 'add_to_cart_order'],
                                                                ascending=[False, True])
            for n, g in h.groupby('order_number', sort=False):
                with st.expander(f'Order #{n} (day {g.days_since_first_order.iloc[0]:.0f} of their timeline): '
                                 f'{len(g)} items', expanded=n == h.order_number.max()):
                    st.dataframe(g[['product_name', 'aisle', 'department', 'reordered']],
                                 column_config={'product_name': 'Product', 'aisle': 'Aisle', 'department': 'Department',
                                                'reordered': st.column_config.CheckboxColumn('Reorder?')},
                                 hide_index=True, width='stretch')


pages = [
    st.Page(overview, title='Business overview', icon=':material/dashboard:', default=True),
    st.Page(segments_page, title='Customer segments', icon=':material/groups:', url_path='segments'),
    st.Page(basket_page, title='Market basket', icon=':material/shopping_basket:', url_path='basket'),
    st.Page(churn_page, title='Churn and retention', icon=':material/person_remove:', url_path='churn'),
    st.Page(models_page, title='Model performance', icon=':material/insights:', url_path='models'),
    st.Page(explorer_page, title='Customer explorer', icon=':material/person_search:', url_path='explorer'),
]
st.sidebar.caption('**Instacart Market Basket Analysis**  \nResults from notebooks 01 to 12.')
if DEMO:
    st.sidebar.caption('Demo data: every chart and table uses the full results, and the customer explorer '
                       'includes a sample of customers.')
if products is None:
    st.error(f'No results found in {config.OUTPUT_DIR}. Run the notebooks (or unzip dashboard_data.zip from the '
             'Kaggle run into data/outputs/) first.')
    st.stop()
st.navigation(pages).run()
