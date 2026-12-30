# Instacart Market Basket Analysis

Customer analytics and machine learning on 16 million grocery order lines from Instacart. I wanted to answer the
questions a grocery delivery business actually cares about: what people buy, when they come back, which products
they will reorder, which customers are drifting away, and what to do about each of these.

**Live dashboard:** [instacart-market-basket-analysis.streamlit.app](https://instacart-market-basket-analysis.streamlit.app)

**Full write-up of every result:** [ANALYSIS.md](ANALYSIS.md)

![Business overview page of the dashboard](images/dashboard_overview.png)

---

## The problem

Instacart is a grocery delivery app. A customer opens it, fills a basket, and a shopper picks and delivers the
order. Groceries are a habit business: most of what people buy this week is what they bought last week. In this
data, **59% of all items in a basket are reorders** of something the customer has bought before.

That habit is both the opportunity and the risk:

- If the app knows what you are about to rebuy, it can put those items in front of you, remind you at the right
  time and make reordering take seconds. Faster checkouts mean more orders.
- If a regular customer quietly stops ordering, the business loses a stream of future baskets. Winning someone
  back is cheaper when you notice early, but discounts sent to everyone are wasted money.
- Growth also needs people to try new things, so the app has to suggest products a customer has never bought
  but is likely to like.

So the project turns one big question, *"how do our customers shop, and how do we use that?"*, into concrete
questions a business team could act on:

| Question | Why it matters | Where it is answered |
|---|---|---|
| When do people order, how often, and how big are their baskets? | Staffing shoppers, timing promotions and delivery slots | Part 1 |
| Which products are bought together? | "Frequently bought together" prompts, bundles, product placement | Part 2 |
| What kinds of customers do we have? | One message for everyone wastes money; segments allow targeted campaigns | Parts 1 and 3 |
| Which products are similar or interchangeable? | "You might also like" and "out of stock? try this" | Part 4 |
| When will each customer order next, and who is about to lapse? | Reminder timing and win-back campaigns | Part 5 |
| Which products will a customer put in their next basket? | A personalised "buy again" list | Parts 6, 7 and 8 |
| Can a neural network that reads order history do better? | Testing whether a more complex model is worth it | Part 9 |
| Which new products should we suggest? | Discovery and bigger baskets | Part 10 |
| How big will the next order be, at what time, and will it have any reorders? | Planning and notification timing | Part 11 |

### What makes it tricky

- **There are no prices.** I cannot measure revenue, so I use basket size as a stand-in for spend.
- **There are no calendar dates.** Each order only says how many days passed since the previous one, so I
  rebuilt every customer's timeline from those gaps.
- **Gaps are capped at 30 days.** A "30" really means "30 or more", which matters a lot for churn.
- **Reorders are rare at the product level.** Out of all the products a customer has bought before, only about
  1 in 10 shows up in their next order. Accuracy is a misleading score here, so I use PR AUC and F1.
- **It is easy to fool yourself.** If the same customer appears in training and testing, a model looks much better
  than it really is. I split by customer and compared every model against a simple common-sense rule.

---

## The data

The [Instacart Market Basket Analysis](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis)
dataset on Kaggle: about 3.4 million orders from more than 200,000 customers, with 49,688 products in 134 aisles and
21 departments. For each customer it has between 4 and 100 orders, the products in each order, the order in which they
were added to the cart, whether each one was a reorder, the day of the week, the hour, and the days since the
previous order.

I used a random **50% of customers**, picked the same way in every notebook, so everything fits in Kaggle's memory:

| | |
|---|---|
| Customers | 103,102 |
| Past orders | 1,607,049 |
| Items ordered | 16,193,816 |
| Products bought at least once | 49,146 |
| Average basket | 10.1 items |
| Share of items that are reorders | 59% |
| Typical gap between orders | 7 days |

The data itself is not in this repo (it is large, and it belongs to Instacart). The notebooks load it straight from
Kaggle.

---

## What I found

| Area | Result |
|---|---|
| Reorder prediction | A stacking ensemble of XGBoost, LightGBM, CatBoost and a neural network scores **PR AUC 0.437** on customers it never saw, **35% better** than the best simple rule (0.324). Basket F1 0.385 vs 0.328 |
| Churn | In the 10% of customers the model rates riskiest, **64% really lapse**, against 31% on average (**2.1x**) |
| Habits | Only 27% of items are reorders on a customer's 2nd order, but **64% by the 10th**. The first few orders decide the habit |
| Segments | **7 customer segments** from what and how people buy, from "Weekly baby food formula lovers" (18% of customers, almost no churn) to small-basket groups where nearly a third are at high risk |
| Basket rules | Products bought together up to **66x more often than chance** (two skyr yogurts) |
| Organic | Organic items are reordered **63.5%** of the time vs 56.9% for the rest, a real difference (p < 0.001) |
| What drives a reorder | SHAP shows **61%** of the model's decisions come from the customer's own history with the product |
| Recommendations | An ALS recommender gets at least one new product right for **19.8%** of customers, vs 17.7% for "most popular" |
| An honest negative | A GRU neural network that reads order sequences did **not** beat "suggest their usual items" (0.239 vs 0.246 precision@10) |

### What I would recommend to the business

1. **Spend win-back money on the riskiest 10%**, not on everyone. They lapse at twice the average rate.
2. **Invest in the first 10 orders.** That is where the reorder habit forms, so onboarding offers and a good
   "buy again" experience matter most early on.
3. **Time reminders to each customer's own rhythm.** The median wait ranges from 7 days for frequent shoppers to
   29 days for occasional ones.
4. **Make the "buy again" list personal.** Customer history explains far more than what is popular overall.
5. **Use basket rules for bundles and "frequently bought together"**, and aisle-level rules to introduce whole
   categories.
6. **Keep models simple where simple works.** For basket size, time of day and weekend vs weekday, the simple rule
   was about as good as the model.

Every one of these, with the charts and numbers behind it, is in [ANALYSIS.md](ANALYSIS.md).

---

## The dashboard

A six-page Streamlit app built on the saved results. It is live
[here](https://instacart-market-basket-analysis.streamlit.app), and also runs locally.

| Page | What it shows |
|---|---|
| Business overview | Headline numbers, when people order (day by hour heatmap), the habit curve, departments, gaps between orders, top products with a department filter |
| Customer segments | The 7 segments with size, behaviour and suggested action, RFM groups, how the two overlap, and a downloadable customer list for any segment |
| Market basket | Product, aisle and department rules with search and lift and confidence filters, plus a similar-product finder based on product embeddings |
| Churn and retention | Whether the model finds the right customers, risk by segment, model vs simple rules, and a downloadable win-back list |
| Model performance | Every reorder model against the simple rules, SHAP feature importance, the recommender and sequence model results |
| Customer explorer | Pick a customer and see their segment, churn risk, predicted next basket, suggested new products and recent orders |

| | |
|---|---|
| ![Customer segments](images/dashboard_segments.png) | ![Churn and retention](images/dashboard_churn.png) |
| ![Market basket](images/dashboard_basket.png) | ![Customer explorer](images/dashboard_explorer.png) |

The live version uses a small demo copy of the results in `app/demo_data/` (14 MB). Every chart and table is
built on the full results; the customer explorer includes a sample of 4,000 customers.

---

## How the project is organised

```
instacart-market-basket-analysis/
├── README.md
├── ANALYSIS.md              the full write-up
├── requirements.txt         everything needed for the notebooks
├── notebooks/               the analysis, in 12 parts (run in order)
├── src/                     shared code: settings, data loading, features, evaluation
├── kaggle/
│   └── instacart_full_analysis.ipynb   all 12 parts in one notebook, with the outputs of my run
├── tools/
│   └── build_kaggle_notebook.py        rebuilds the Kaggle notebook from notebooks/ and src/
├── app/
│   ├── streamlit_app.py     the dashboard
│   ├── requirements.txt     the dashboard's own (much smaller) requirements
│   └── demo_data/           results used by the live dashboard
└── images/                  charts and screenshots used in the docs
```

| Part | Notebook | What it does |
|---|---|---|
| 1 | Customer and Product Behaviour | RFM groups, repurchase cycles, the habit curve, weekday vs weekend, first items in the cart, statistical tests |
| 2 | Market Basket Analysis | FP-Growth rules at product, aisle and department level, with network graphs |
| 3 | Customer Segmentation | K-Means, Gaussian Mixture and HDBSCAN compared; segments named and profiled |
| 4 | Product Embeddings | Word2Vec on baskets (prod2vec) to find related products |
| 5 | Next Order Timing and Churn | Predicting days to the next order, survival analysis, churn model |
| 6 | Reorder Features | 49 features for every customer and product pair |
| 7 | Reorder Models | Logistic regression, XGBoost, LightGBM (plus Optuna tuning), CatBoost, a neural network and two ensembles |
| 8 | Explaining the Model with SHAP | Which features drive predictions, overall and for one customer |
| 9 | Sequence Model | A GRU that reads each customer's last 10 baskets |
| 10 | Recommender System | ALS and item-item similarity for products a customer has never bought |
| 11 | Other Predictions | Basket size, time of day, weekend vs weekday, and whether the next order has any reorders |
| 12 | Dashboard Data | Summary tables for the dashboard |

---

## How to run it

### Option 1: the whole analysis on Kaggle (recommended)

The full run needs more memory than a typical laptop, so I ran it on Kaggle's free CPU machines.

1. Create a new notebook on Kaggle and import `kaggle/instacart_full_analysis.ipynb` (File, Import Notebook).
2. Add Input, then Datasets, then search for **Instacart Market Basket Analysis** (by psparks).
3. In Settings, turn Internet on (to install a few libraries). A CPU is enough.
4. Save Version, then Save & Run All. It takes about 2 hours with half the customers.
5. When it finishes, the version's Output tab has every chart, result table and model, plus `dashboard_data.zip`.

To use a different share of customers, change `SAMPLE_FRAC` in the settings cell (1.0 means everyone).

### Option 2: the notebooks on your own machine

```bash
git clone https://github.com/Ishaanrcks/instacart-market-basket-analysis.git
cd instacart-market-basket-analysis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the CSV files from the Kaggle dataset into `data/`, then run the notebooks in `notebooks/` in order.
Locally the default is 15% of customers so that it fits in 8 GB of memory. Set the environment variable
`INSTACART_SAMPLE_FRAC` to change it.

### Option 3: just the dashboard

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

It opens with the demo data. To see your own full results, unzip `dashboard_data.zip` from a Kaggle run into
`data/outputs/` and restart it.

---

## Tools

- **Data:** pandas, NumPy, SciPy, PyArrow
- **Statistics:** SciPy tests, lifelines (Kaplan-Meier and Cox survival models)
- **Machine learning:** scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, Keras and TensorFlow
- **Explainability:** SHAP
- **Market basket and recommendations:** mlxtend (FP-Growth), gensim (Word2Vec), implicit (ALS)
- **Charts and dashboard:** Matplotlib, Seaborn, NetworkX, Altair, Streamlit

---

## Limitations

- Results come from half of the customers. The full data would give slightly more reliable numbers.
- There are no prices or dates, so revenue and seasonality are out of reach.
- Days 0 and 1 are assumed to be the weekend because they are by far the busiest; Kaggle does not name the days.
- All results are offline. The real test of a reminder or win-back campaign is an A/B test with live customers.

More on each of these in [ANALYSIS.md](ANALYSIS.md#limitations-and-what-i-would-do-next).
