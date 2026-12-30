# Instacart Market Basket Analysis: Full Write-up

This is the detailed companion to the [README](README.md). It walks through every part of the project in order:
the question, how I approached it, what came out, and what I think a business should do with it. All numbers come
from my final Kaggle run (`kaggle/instacart_full_analysis.ipynb`, which keeps all its outputs), on a random 50% of
customers.

## Contents

1. [Summary](#1-summary)
2. [The data and how I prepared it](#2-the-data-and-how-i-prepared-it)
3. [Shopping behaviour](#3-shopping-behaviour)
4. [Are the differences real? Statistical tests](#4-are-the-differences-real-statistical-tests)
5. [Market basket analysis](#5-market-basket-analysis)
6. [Customer segmentation](#6-customer-segmentation)
7. [Product embeddings](#7-product-embeddings)
8. [Next-order timing and churn](#8-next-order-timing-and-churn)
9. [Reorder prediction: features](#9-reorder-prediction-features)
10. [Reorder prediction: models and honest evaluation](#10-reorder-prediction-models-and-honest-evaluation)
11. [Why the model predicts what it does (SHAP)](#11-why-the-model-predicts-what-it-does-shap)
12. [A sequence model for the next basket](#12-a-sequence-model-for-the-next-basket)
13. [Recommending products a customer has never bought](#13-recommending-products-a-customer-has-never-bought)
14. [Other predictions about the next order](#14-other-predictions-about-the-next-order)
15. [Recommendations for the business](#15-recommendations-for-the-business)
16. [Limitations and what I would do next](#limitations-and-what-i-would-do-next)
17. [Glossary](#glossary)

---

## 1. Summary

Grocery shopping on Instacart is extremely habitual. 59% of all items are reorders, half of all orders come within
a week of the previous one, and by a customer's 10th order almost two thirds of their basket is things they have
bought before. Almost everything useful in this project comes back to that habit.

The main findings:

- **Reorders can be predicted well.** A stacking ensemble reaches a PR AUC of 0.437 on customers it never saw,
  35% better than the best common-sense rule, and lifts basket-level F1 from 0.328 to 0.385.
- **The signal is personal.** 61% of what the model relies on is the customer's own history with each product.
  What is popular overall matters much less.
- **Churn risk can be ranked.** In the riskiest 10% of customers, 64% go 30 or more days without ordering, against
  31% overall. That is where win-back offers belong.
- **Customers fall into clear groups.** Seven segments, from very loyal weekly baby-food shoppers (18% of customers,
  almost none at risk) to small-basket drinks shoppers where about a third are at high risk.
- **Some products are strongly linked.** Product pairs appear together up to 66 times more often than chance, and
  departments such as canned goods and dry pasta go together 1.8 times more than chance.
- **Simple often wins.** For next-basket prediction, a GRU neural network did not beat "suggest the customer's usual
  items". For basket size, order time and weekend vs weekday, the model was only marginally better than a simple
  rule. I report these openly because knowing when not to use a complex model is part of the job.

---

## 2. The data and how I prepared it

### The dataset

The [Instacart Market Basket Analysis](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis)
data has six tables:

| Table | What is in it |
|---|---|
| `orders` | One row per order: customer, order number, day of week, hour of day, days since the previous order, and which set it belongs to (prior, train or test) |
| `order_products__prior` | The products in every past order, with the position each was added to the cart and whether it was a reorder |
| `order_products__train` | The products in each customer's final order, for customers in the "train" set |
| `products`, `aisles`, `departments` | Product names and the aisle and department each one belongs to |

Every customer has between 4 and 100 orders. All but the last are "prior" orders. The last one is either "train"
(we know what was in it) or "test" (Kaggle kept it hidden for the original competition).

### Sampling

The full data is about 3.4 million orders and 32 million order lines. Building features for every customer and
product pair on all of it needs more memory than a free Kaggle machine has, so I took a random **50% of customers**.
The sample is drawn with a fixed random seed and is the same in every notebook, so all parts describe the same
people.

| | Value |
|---|---|
| Customers | 103,102 |
| Orders (all) | 1,710,151 |
| Past (prior) orders | 1,607,049 |
| Items in past orders | 16,193,816 |
| Products bought at least once | 49,146 |
| Average past orders per customer | 15.6 |
| Average basket | 10.1 items |
| Share of items that are reorders | 59.0% |
| Median days between orders | 7 |

### Rebuilding timelines

There are no dates, only "days since the previous order". I turned those gaps into a running total per customer
(`days_since_first_order`), so every order has a position on that customer's own timeline. Day 0 is their first
order. This is what makes the timing, churn and "due for a restock" features possible.

### Two quirks worth knowing

- **The 30-day cap.** 10% of all gaps are exactly 30 days. That is not a real peak: the data records every wait of
  30 days or longer as 30. I treat those values as "at least 30" (censored) in the survival analysis and use them to
  define churn.
- **Unnamed weekdays.** Days are numbered 0 to 6 with no names. Days 0 and 1 together get 35% of all orders, much
  more than any other day, so like most analyses of this data I treat them as the weekend.

![Days between orders, with the spike at 30](images/order_gaps.png)

---

## 3. Shopping behaviour

### When people order

Orders are spread across the day but concentrated in normal waking hours. 72% of orders are placed between 9am and
5pm, and only 3% between midnight and 7am. The busiest hours are 10am and 11am, closely followed by 1pm to 3pm. The
single busiest slot is day 1 at 10am.

Days 0 and 1 each carry about 17% of orders, against 12.5% to 13.7% on the other five days.

**What this means:** promotions, push notifications and shopper staffing should follow this pattern, with extra
capacity on the two weekend days and late morning.

### How often and how much

Half of all gaps between orders are 7 days or less, and the most common gap is exactly one week. Basket sizes are
skewed: the most common basket has 5 items, 31% of baskets have 5 items or fewer, and 11% have 20 or more. The
average is 10.1.

### What people buy

Produce dominates. Fresh fruits and fresh vegetables alone account for more than a fifth of all items.

| Department | Share of items | Reorder rate |
|---|---|---|
| produce | 29.1% | 64.9% |
| dairy eggs | 16.7% | 67.0% |
| snacks | 8.9% | 57.5% |
| beverages | 8.3% | 65.4% |
| frozen | 6.9% | 54.2% |
| pantry | 5.8% | 34.7% |
| bakery | 3.6% | 62.9% |

The top 10 products are 7% of everything sold, and the top 200 are 31%. Bananas lead by a wide margin:

| Product | Times bought | Customers | Reorder rate |
|---|---|---|---|
| Banana | 234,773 | 36,822 | 84.3% |
| Bag of Organic Bananas | 190,530 | 31,805 | 83.3% |
| Organic Strawberries | 132,011 | 29,297 | 77.8% |
| Organic Baby Spinach | 119,706 | 27,432 | 77.1% |
| Organic Hass Avocado | 106,704 | 21,636 | 79.7% |

The most reordered aisles are milk (78%), sparkling water (73%), fresh fruits (72%) and eggs (71%). The least
reordered are spices and seasonings (15%), food storage (25%) and cleaning products (29%). That makes sense: people
rebuy perishables constantly, and a jar of cumin lasts months.

### RFM groups

RFM is a standard way to group customers by **R**ecency, **F**requency and **M**onetary value. With no prices, I
used basket size in place of spend. Each customer gets a score from 1 to 5 on each, based on where they rank, and
the combination gives a group.

![RFM groups](images/rfm_groups.png)

| Group | Customers | Share | Days since last order | Orders | Basket |
|---|---|---|---|---|---|
| Champions | 23,515 | 23% | 5.7 | 35.3 | 10.3 |
| Hibernating | 22,674 | 22% | 29.1 | 4.5 | 9.4 |
| At risk | 18,567 | 18% | 28.6 | 15.0 | 9.9 |
| Promising | 12,592 | 12% | 6.1 | 7.8 | 10.0 |
| Needs attention | 12,134 | 12% | 16.0 | 6.5 | 10.1 |
| Loyal | 8,486 | 8% | 15.6 | 24.0 | 10.3 |
| New | 5,134 | 5% | 6.2 | 3.4 | 9.7 |

The groups that matter most for action are **Champions** (reward and keep them), **At risk** (18% of customers who
used to order often but have now waited about a month: the classic win-back target), and **Promising and New**
(17% together, who need help building the habit).

### Repurchase cycles

For every customer who bought a product more than once, I measured the days between purchases. The median gap for
each product is its repurchase cycle. 3,111 products had enough repeat purchases to measure reliably.

![Fastest and slowest repurchase cycles](images/repurchase_cycles.png)

The fastest cycles belong to everyday staples such as Enlighten Mint Organic, Ultra-Purified Water and Organic Whole
Milk, rebought within about a week. The slowest are long-lasting goods like spices, foil, mustard and toothpaste.
By department, perishables (dairy, beverages, bakery, produce) cycle in about two weeks, while personal care,
pantry and household goods take about a month.

**What this means:** a "time to restock?" reminder is most useful for fast-cycle products, and it should be timed to
the product's cycle, not sent on a fixed schedule.

### The habit curve

On a customer's first order, nothing can be a reorder. The question is how quickly baskets fill up with repeat
items.

![Habit curve](images/habit_curve.png)

| Order number | Share of items that are reorders |
|---|---|
| 2nd | 27% |
| 3rd | 39% |
| 5th | 51% |
| 10th | 64% |
| 20th | 74% |
| 50th | 82% |

The curve rises steeply over the first 10 orders and then flattens. At the same time, the dashed line in the chart
shows the share of customers who are still around at each order number falling quickly.

**What this means:** the habit forms in the first handful of orders. That is where onboarding offers, good
recommendations and a smooth "buy again" experience pay off most. A customer who reaches 10 orders is already
largely on autopilot.

### Weekday vs weekend

Weekend baskets are bigger: 10.6 items on average against 9.8 on weekdays (medians 9 vs 8). The reorder rate is the
same (60%). The mix shifts slightly: produce gains the most share at the weekend, and beverages and snacks lose the
most.

![Departments that gain or lose share at the weekend](images/weekend_departments.png)

**What this means:** weekends look like bigger, fresher "proper shop" trips. Fresh produce promotions fit the weekend,
and drinks and snacks promotions fit weekdays.

### The first item in the cart

The first thing someone adds is often the reason they opened the app. Bananas, organic bananas and organic whole
milk are the most common first items. Looking at the **anchor rate** (how often a product is added first when it
is in the basket), the top products are water, paper towels and lactose-free milk: people who buy these tend to
open the app specifically for them.

![Most common first items and highest anchor rates](images/first_items.png)

**What this means:** anchor products are the best place for "you might also need" prompts, because the customer
is just starting their basket.

---

## 4. Are the differences real? Statistical tests

A difference in a chart can be a coincidence, so I tested the main ones. One caution up front: with millions of
rows, even tiny differences come out as "statistically significant". So for each test I also report the size of
the difference, which is what matters for a decision.

| Question | What I compared | Size of difference | Test | p-value | Real? |
|---|---|---|---|---|---|
| Are organic products reordered more? | 63.5% vs 56.9% reorder rate | +6.6 percentage points | Two-proportion z-test | < 0.001 | Yes, and meaningful |
| Are weekend baskets bigger? | 10.6 vs 9.8 items | +0.9 items | Mann-Whitney U | < 0.001 | Yes, modest |
| Does the department mix change at the weekend? | Department shares | Cramer's V = 0.036 | Chi-square | < 0.001 | Yes, but very small |
| Do customers with bigger baskets reorder more? | Basket size vs reorder rate | Correlation +0.10 | Spearman correlation | < 0.001 | Yes, but weak |

The organic result is the one with real business weight: organic shoppers come back for the same products more
often, which makes them good targets for subscriptions and "buy again" features. The weekend mix shift is real but
too small to drive decisions on its own.

---

## 5. Market basket analysis

### The question

Which products, aisles and departments are bought together more often than chance? These links power "frequently
bought together" prompts, bundles and product placement.

### Approach

I used **FP-Growth** (it finds the same rules as the older Apriori algorithm, much faster) on a sample of 300,000
orders (3.0 million items), at three levels:

| Level | Items considered | Minimum support | Frequent item sets | Rules |
|---|---|---|---|---|
| Product | Top 500 products | 0.2% of orders | 1,245 | 1,474 |
| Aisle | All 134 aisles | 2% of orders | 723 | 2,232 |
| Department | All 21 departments | 5% of orders | 91 | 144 |

How to read a rule "A then B":

- **Support:** share of all orders that contain both A and B.
- **Confidence:** of the orders with A, the share that also contain B.
- **Lift:** how many times more likely B is when A is in the basket, compared with chance. Above 1 means they go
  together.

### Results

**Products.** The strongest links are between flavours of the same product line:

| If the basket has | It also tends to have | Confidence | Lift |
|---|---|---|---|
| Non Fat Raspberry Yogurt | Icelandic Style Skyr Blueberry Non-fat Yogurt | 44% | 66.5 |
| Icelandic Style Skyr Blueberry Non-fat Yogurt | Vanilla Skyr Nonfat Yogurt | 34% | 53.7 |
| Total 2% Lowfat Greek Strained Yogurt With Blueberry | Total 2% Lowfat Greek Strained Yogurt with Peach | 30% | 43.4 |
| Total 2% Lowfat Greek Strained Yogurt With Blueberry | Total 2% with Strawberry Lowfat Greek Strained Yogurt | 44% | 42.0 |
| Yellow Bell Pepper | Orange Bell Pepper | 27% | 20.1 |
| Frozen Organic Wild Blueberries | Organic Whole Strawberries | 22% | 19.8 |

People who like one yogurt flavour from a brand tend to buy several at once. Bell peppers of different colours are
another clear pair.

**Aisles.** Links here describe meals and occasions:

| If the basket has | It also tends to have | Confidence | Lift |
|---|---|---|---|
| chips pretzels + fresh fruits | fresh dips tapenades | 23% | 2.4 |
| fresh vegetables + packaged cheese | dry pasta | 16% | 2.3 |
| canned jarred vegetables | fresh vegetables + packaged cheese | 30% | 2.2 |
| lunch meat + yogurt | packaged cheese | 50% | 2.2 |
| fresh herbs | fresh vegetables + packaged vegetables fruits | 51% | 2.2 |

Chips with dip, vegetables and cheese with pasta, lunch meat with cheese: these are recognisable shopping missions.

![Aisles that are bought together](images/aisle_network.png)

**Departments.** Links between broad departments are weaker but still clear. Canned goods and dry goods and pasta
are bought together 1.8 times more than chance, meat and seafood with dry pasta 1.6 times, and deli with bakery 1.5
times. These are "cooking a meal at home" baskets.

### What to do with it

- Put strongly linked products next to each other in the app ("frequently bought together").
- Bundle flavours of the same product line, since customers already buy them together.
- Use aisle-level rules to suggest whole categories a customer has not tried, for example dips to someone who
  buys chips and fruit.
- Build meal-based promotions (pasta night, sandwich lunches) around the department and aisle links.

---

## 6. Customer segmentation

### The question

RFM groups say how engaged a customer is, but not what kind of shopper they are. I wanted segments that combine
**what** people buy with **how** they shop, each with a name and an action a marketing team could run.

### Features

- **What they buy:** each customer's share of items in each of the 134 aisles. That is too many numbers to cluster
  well, so I compressed them with PCA into 10 "taste" components, which keep 54% of the information.
- **How they shop:** number of orders, average days between orders, basket size, reorder rate, usual hour of day,
  weekend share and organic share.

That gives 17 features per customer, all scaled to be comparable.

### Choosing the method and the number of segments

I tried K-Means for 2 to 10 segments and scored each with the **silhouette score** (from -1 to 1; higher means
customers sit clearly inside their own group).

![Elbow chart and silhouette scores](images/choosing_k.png)

The silhouette peaks at **k = 7** (0.099). That is a low value in absolute terms, which is normal for customer
data: shoppers sit on a continuum rather than in tidy clumps. The segments are still useful because they differ
clearly in behaviour, as the profiles below show.

I compared K-Means with two other methods:

| Method | Segments | Silhouette | Customers left unassigned |
|---|---|---|---|
| K-Means | 7 | 0.099 | 0% |
| Gaussian Mixture | 7 | -0.014 | 0% |
| HDBSCAN (on a sample) | 0 | not defined | 100% |

The Gaussian Mixture groups overlap badly (negative silhouette) and agree with K-Means only weakly (adjusted Rand
index 0.20). HDBSCAN, which looks for dense clumps, found none at all and labelled everyone as noise. That
confirms the point above: there are no natural clusters here, so a method that simply splits the space sensibly is
the right choice. I kept **K-Means**: it assigns every customer, is easy to explain and is fast to re-run.

### The seven segments

Each segment is named automatically from its data: how often they order (weekly, fortnightly or monthly), whether
their baskets are unusually small or big, and the aisle they over-index on most compared with everyone else.

![Segment profiles](images/segment_profiles.png)

| Segment | Share | Days between orders | Basket | Reorder rate | Organic share | Buys more than average |
|---|---|---|---|---|---|---|
| Fortnightly paper goods lovers | 35% | 17 | 9.1 | 33% | 12% | paper goods, frozen meals, ice cream |
| Fortnightly fresh herbs lovers | 32% | 17 | 11.8 | 38% | 43% | fresh herbs, fresh vegetables, packaged vegetables and fruits |
| Weekly baby food formula lovers | 18% | 8 | 10.8 | 68% | 35% | baby food and formula, milk, fresh fruits |
| Fortnightly yogurt lovers | 7% | 15 | 9.9 | 45% | 25% | yogurt, energy and granola bars, milk |
| Fortnightly small-basket packaged produce lovers | 4% | 18 | 4.5 | 50% | 22% | packaged produce, frozen meat and seafood, oils and vinegars |
| Fortnightly small-basket sparkling water lovers | 2% | 17 | 4.2 | 51% | 13% | sparkling water, paper goods, coffee |
| Fortnightly small-basket soft drinks lovers | 2% | 17 | 4.2 | 48% | 7% | soft drinks, energy and sports drinks, candy |

A few things stand out:

- **Weekly baby food formula lovers** are the heart of the business. They order every 8 days, average 41.6 orders
  each, and reorder 68% of their items. 71% of them are RFM Champions and none are Hibernating.
- **Fresh herbs lovers** are the big-basket, organic-leaning cooks (43% organic, 11.8 items per order).
- **Paper goods lovers** are the largest group, with the lowest reorder rate (33%). They look like stock-up
  shoppers who use Instacart for bulky household items.
- **The three small-basket segments** place quick top-up orders of about 4 items. They make up 8% of customers.

### Segments and churn risk

Joining the segments with the churn model from part 8 shows a striking difference:

| Segment | Average churn risk | Share at high risk (50%+) |
|---|---|---|
| Weekly baby food formula lovers | 7% | 0.1% |
| Fortnightly yogurt lovers | 32% | 20% |
| Fortnightly fresh herbs lovers | 35% | 22% |
| Fortnightly paper goods lovers | 38% | 28% |
| Small-basket packaged produce lovers | 36% | 31% |
| Small-basket sparkling water lovers | 37% | 31% |
| Small-basket soft drinks lovers | 37% | 32% |

### Suggested actions

| Segment | Action |
|---|---|
| Weekly baby food formula lovers | Protect and reward: subscriptions, loyalty perks, early access. Weekly restock reminders |
| Fresh herbs lovers | Recipe content and fresh produce bundles, organic ranges, weekend promotions |
| Paper goods lovers | Bulk deals and "running low?" reminders roughly every 17 days; cross-sell fresh items to grow the basket |
| Yogurt lovers | Breakfast and snack bundles (yogurt, granola bars, milk), new flavour launches |
| Small-basket segments | Basket-building offers such as a free delivery threshold, and early win-back offers, since about a third are at high risk |

Each segment also has a preferred day and hour in the data, which the dashboard shows next to its action.

---

## 7. Product embeddings

### The idea

Word2Vec learns that words used in similar sentences have similar meanings. If every **order is a sentence** and
every **product is a word**, the same algorithm learns which products play similar roles in people's shopping.
This idea is often called prod2vec. Each product becomes a list of 64 numbers (an embedding), and products with
similar numbers are related.

### Setup

- 1,000,000 baskets used for training.
- The items in each basket are shuffled, because the order in the cart should not matter, and the context window
  covers the whole basket.
- Products seen fewer than 50 times were dropped, leaving embeddings for 16,089 products.
- Skip-gram with negative sampling, 5 passes over the data.

Related products come in two kinds. **Complements** are bought together (pasta and sauce). **Substitutes** appear in
similar baskets but rarely together, because people pick one or the other. I told them apart with lift: above 1
means they are bought together more than chance.

### Does it work?

The embeddings were never told which department a product belongs to. Even so, a product's 5 nearest neighbours
are in the same department **72%** of the time, against **8%** if they were picked at random. The model has learned
real structure from baskets alone.

![Product map from embeddings](images/product_map.png)

Examples of nearest neighbours:

| Product | Most similar products |
|---|---|
| Banana | Organic Fuji Apple (similarity 0.84, lift 2.6), Cucumber Kirby, Unsweetened Almond Breeze Almond Milk, Honeycrisp Apple |
| Organic Strawberries | Organic Green Seedless Grapes (0.85, lift 3.4), Bag of Organic Bananas, Organic Baby Spinach, Organic Blueberries |
| Organic Hass Avocado | Organic Lemon (0.90, lift 3.6), Organic Cucumber, Organic Large Green Asparagus, Organic Tomato Cluster |

All the top neighbours for these popular items turned out to be complements. One clear pattern: organic products
sit close to other organic products, so organic shoppers form their own corner of the product space.

### What to do with it

- "You might also like" suggestions and bundles from complements.
- "Out of stock? Try this instead" from substitutes, which also show which brands compete for the same customers.
- The dashboard's Market basket page has a similar-product finder built on these embeddings.

---

## 8. Next-order timing and churn

### The questions

1. When will each customer place their next order?
2. How long do customers usually wait, properly accounting for the 30-day cap?
3. Who is about to lapse?

The target is the gap before each customer's final order, which is known for every customer.

![Order timelines rebuilt for 15 random customers](images/customer_timelines.png)

### Features

One row per customer, using only their history before the final order: their average and median gap, how regular
they are, their last three gaps, the trend in their gaps (getting longer or shorter), how long they have been active,
the share of past gaps that hit 30 days, basket size and reorder habit. 21 features in total.

### Predicting days to the next order

I compared LightGBM with two simple rules. The score is MAE: on average, how many days off the prediction is.

| Method | MAE (days) |
|---|---|
| Rule A: same as their average gap | 7.75 |
| Rule B: same as their last gap | 8.50 |
| LightGBM | 7.55 |

The model is only 3% better than the average-gap rule. The honest conclusion: individual timing is noisy, and a
customer's own average gap already captures most of what can be known. The most useful signals for the model were
how long the customer has been active, the trend in their gaps and their average gap.

### Survival analysis

A gap of "30" really means "30 or more", so a normal average would understate long waits. Survival analysis is
built for exactly this. I split customers into three equal groups by their usual gap and drew a **Kaplan-Meier
curve** for each, showing the share who have not ordered yet after a given number of days.

![Kaplan-Meier curves: share of customers who have not ordered yet](images/time_to_next_order.png)

| Group | Median days until next order |
|---|---|
| Frequent shoppers | 7 |
| Regular shoppers | 16 |
| Occasional shoppers | 29 |

A **Cox model** then shows which traits make the next order come sooner or later. Each number is the change in the
"chance of ordering today" for a one standard deviation increase in that trait (1 means no effect):

| Trait | Effect | Meaning |
|---|---|---|
| Number of past orders | 1.33 | Orders sooner |
| Average basket | 1.03 | Orders slightly sooner |
| Reorder rate | 1.03 | Orders slightly sooner |
| Gap variability | 0.92 | Orders later |
| Gaps getting longer | 0.91 | Orders later |
| Average gap | 0.63 | Orders much later |

The trend in gaps is the most actionable one: a customer whose gaps are stretching out is already slipping, even
if their average still looks healthy.

### Churn

I define a customer as **at risk** if they wait 30 or more days before their next order. 31% of customers fall into
this group. The simple rule is "the share of their past gaps that were already 30 or more days".

| Method | ROC AUC | PR AUC |
|---|---|---|
| Rule: share of past 30-day gaps | 0.691 | 0.478 |
| LightGBM | 0.770 | 0.558 |

A random guess would give a PR AUC of 0.31, so both are far better than chance, and the model adds a clear 17% on
top of the rule.

The most useful view for a business is the decile chart. I ranked test customers by predicted risk, split them into
10 equal groups, and checked how many in each group really lapsed:

![Actual lapse rate by predicted risk decile](images/churn_deciles.png)

The lowest-risk 10% almost never lapse (0.4%). The highest-risk 10% lapse **64%** of the time, against 31% on
average: **2.1 times** the base rate. The rate climbs steadily through every decile, so the ranking is reliable all
the way through, not just at the top.

To give every customer a fair score for the dashboard, I used 5-fold cross-validation: each customer's churn risk
and predicted next-order day comes from a model that never saw them. 21% of customers have a churn risk of 50% or
more.

### What to do with it

- **Win-back offers go to the top risk decile first.** The same budget reaches twice as many real lapsers.
- **Watch for stretching gaps**, which signal risk before a customer reaches 30 days.
- **Time reminders with the customer's own average gap.** The model barely beats it, so the simple version is fine
  in production.

---

## 9. Reorder prediction: features

### The task

For each customer, predict which of the products they have bought before will be in their next order. This was the
original Kaggle competition, and it is what a personalised "buy again" list needs.

Each row is one customer and product pair. The label is 1 if the product is in that customer's next order.

| | |
|---|---|
| Rows | 6,647,405 |
| Rows with a known label (train set) | 4,227,105 |
| Rows for Kaggle's hidden test orders | 2,420,300 |
| Features | 49 |
| Share of labelled rows that are reorders | 9.8% |

Only about 1 in 10 candidates is actually reordered, so the classes are imbalanced. That shapes the evaluation in
the next part.

### The features

The 49 features come in five families:

| Family | Examples |
|---|---|
| Customer and product history | How many times they bought it, share of their orders containing it, orders and days since they last bought it, their usual gap for this product, a "due-ness" ratio (days since last purchase divided by usual gap), purchase streak, appearances in their last 3 and last 5 orders |
| Product | How often anyone reorders it, how many customers buy it, share of buyers who come back for it, typical repurchase cycle, average cart position, whether it is organic, its share of its aisle |
| Aisle and department | Reorder rates of the product's aisle and department |
| Customer | Number of orders, average and variability of their gaps, share of 30-day gaps, usual day and hour, basket size, overall reorder rate, how many distinct products they buy |
| The order being predicted | Its order number, day, hour and days since the previous order |
| Customer in this aisle and department | How much of their shopping is in the product's aisle and department, and how often they reorder there |

### Do the new features carry signal?

![Reorder rate against four of the new features](images/feature_signal.png)

- **Due-ness** has a clear peak. Products are most likely to be reordered when the time since the last purchase is
  close to the customer's usual gap, and much less likely when it is far past it (they have probably stopped buying
  it).
- **Streak** rises steadily: a product bought in each of the last 10 orders is reordered about 80% of the time.
- **Orders since last bought** falls sharply. A product skipped in the last few orders is rarely picked up again.
- **The customer's share of spending in the aisle** rises steadily: people reorder more in the aisles they use most.

---

## 10. Reorder prediction: models and honest evaluation

### How I evaluated

Getting the evaluation right mattered more to me than squeezing out the last decimal point:

1. **Split by customer.** Each customer is in exactly one of train (60%), validation (20%) or test (20%). If the
   same customer appears in training and testing, the model has effectively seen the answers and the score is
   inflated. Test: 13,109 customers and 841,496 rows the models never saw.
2. **Simple rules first.** A model is only worth deploying if it clearly beats common sense:
   - Rule A: "they will reorder it if it was in their last order".
   - Rule B: score each product by the share of the customer's orders that contained it.
3. **PR AUC as the main score.** With only 10% positives, ROC AUC can look good even when the model is weak on the
   rare class. PR AUC focuses on how well the real reorders are found and ranked.
4. **Cut-offs tuned on validation only.** The probability cut-off that gives the best F1 is chosen on the validation
   customers and then applied unchanged to test.
5. **Basket F1, as in the Kaggle competition.** For every order, compare the predicted basket with the real one,
   including predicting "None" when no reorders are expected.

### Models

- Logistic regression (a straight-line baseline model).
- XGBoost, LightGBM and CatBoost (gradient-boosted trees), each with early stopping on the validation set.
- LightGBM tuned with Optuna (12 trials searching learning rate, tree size, sampling and regularisation).
- A neural network: two dense layers (128 and 64 units) with dropout.
- Two ensembles of the four strongest models: a simple average, and stacking, where a small logistic regression
  learns how much to trust each model.

### Results on test customers

| Model | ROC AUC | PR AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| **Ensemble: stacking** | **0.836** | **0.437** | **0.448** | 0.411 | 0.493 |
| Ensemble: average | 0.836 | 0.437 | 0.448 | 0.411 | 0.492 |
| LightGBM (Optuna-tuned) | 0.836 | 0.436 | 0.448 | 0.403 | 0.504 |
| CatBoost | 0.835 | 0.435 | 0.447 | 0.410 | 0.491 |
| LightGBM | 0.835 | 0.435 | 0.447 | 0.404 | 0.500 |
| XGBoost | 0.835 | 0.434 | 0.447 | 0.405 | 0.498 |
| Neural network | 0.833 | 0.428 | 0.443 | 0.400 | 0.495 |
| Logistic regression | 0.825 | 0.413 | 0.434 | 0.394 | 0.483 |
| Rule B: purchase frequency | 0.770 | 0.324 | 0.376 | 0.387 | 0.365 |
| Rule A: in last order | 0.664 | 0.181 | 0.346 | 0.279 | 0.458 |

![PR AUC by model and precision-recall curves](images/reorder_models.png)

What I take from this:

- **Every model clearly beats both rules.** The best model improves PR AUC by 35% over the best rule (0.437 vs
  0.324).
- **The tree models are almost tied.** XGBoost, LightGBM and CatBoost are within 0.001 of each other. With good
  features, the choice of boosting library barely matters.
- **Tuning and ensembling add little.** Optuna moved LightGBM from 0.4346 to 0.4357, and the ensembles reach
  0.4367. The stacking weights came out almost equal across the four models, which says they make very similar
  mistakes. Most of the gain comes from the features, not the model.
- **Even logistic regression gets most of the way** (0.413), which again points to the features doing the work.

### Basket F1

I tuned two cut-offs on validation customers: one for including a product, and one for adding "None" when the chance
of no reorders at all is high.

| Method | Product cut-off | "None" cut-off | Test basket F1 |
|---|---|---|---|
| Rule B: purchase frequency | 0.25 | 0.30 | 0.328 |
| Ensemble: stacking | 0.125 | 0.30 | 0.385 |

The low product cut-off (12.5%) is expected: with F1 it pays to include a product even when it is fairly unlikely,
because missing a real reorder costs as much as including a wrong one.

### What I saved

The Optuna-tuned LightGBM is saved as the production model: it scores within 0.001 of the ensemble, is much faster,
and can be explained with SHAP. The predicted probabilities for every customer (top 30 products each) feed the
dashboard's customer explorer. The notebook also writes a Kaggle submission file, which is only meaningful when run on
all customers.

---

## 11. Why the model predicts what it does (SHAP)

A prediction is easier to trust, and to act on, when you can say why it was made. SHAP splits every prediction into
contributions from each feature: positive values push the reorder chance up, negative values push it down, and they
add up to the final prediction. I explained the tuned LightGBM model on 5,000 test rows.

![Average impact of each feature](images/shap_importance.png)

| Rank | Feature | Average impact | Higher value means |
|---|---|---|---|
| 1 | Orders since they last bought it | 0.265 | Less likely |
| 2 | Share of orders containing it since they first bought it | 0.199 | More likely |
| 3 | Times in their last 5 orders | 0.160 | More likely |
| 4 | Days since they last bought it | 0.159 | Less likely |
| 5 | Share of the customer's orders containing it | 0.150 | More likely |
| 6 | Due-ness (days since last bought divided by usual gap) | 0.129 | Less likely |
| 7 | Share of buyers who bought it again | 0.123 | More likely |
| 8 | Days since the previous order | 0.089 | More likely |
| 9 | How often anyone reorders it | 0.085 | More likely |
| 10 | Times in their last 3 orders | 0.059 | More likely |

![How each feature pushes predictions up or down](images/shap_beeswarm.png)

The big picture:

- **Recency and consistency dominate.** Did they buy it recently, and do they buy it every time? The single most
  important feature is how many orders have passed since they last bought it, and its effect drops off steeply after
  the first few orders.
- **It is personal.** Customer and product history features account for **61%** of the total impact, against 18%
  for product-level features. A "buy again" list should be built from each customer's own habits, not from top
  sellers.
- **Timing matters.** The best timing feature (days since last bought) ranks 4th of 49, which supports timing
  restock reminders to each customer's own cycle.
- **Days since the previous order** pushes predictions up: the longer since their last order, the more of their
  regulars they are likely to need.

### One customer, explained

For test customer 29269, who had bought 94 different products before and reordered 4 of them, the model's top
prediction was a Bag of Organic Bananas at 78%, which was correct.

![Why bananas are predicted for this customer](images/shap_one_customer.png)

In plain English: they bought it in all of their last 5 orders, it is in 80% of their orders overall, they bought it
in their most recent order, and it has been in 84% of their orders since they first tried it. Explanations like this
could appear in the app ("because you buy this almost every week"), which makes suggestions feel less random.

---

## 12. A sequence model for the next basket

### The question

The reorder model summarises a customer's history into numbers. A sequence model reads their baskets in order,
like reading a sentence word by word, and could in principle pick up patterns such as "buys coffee every other
order". Is it worth the extra complexity?

### Setup

- The 1,000 most popular products, which cover 54% of all purchases.
- For each of 65,541 customers, their last 10 baskets as rows of 0/1 flags.
- A GRU (a recurrent neural network with memory) reads the 10 baskets, plus a shortcut that feeds the customer's own
  purchase frequency and last basket straight to the output. Without that shortcut, the GRU mostly learned to
  recommend top sellers. 356,203 parameters in total.
- Each method recommends 10 products per test customer, scored by precision, recall and hit rate.

### Results on test customers

| Method | Precision@10 | Recall@10 | Hit rate@10 |
|---|---|---|---|
| Personal favourites (their most bought products) | 0.246 | 0.472 | 84.8% |
| Repeat last basket | 0.241 | 0.467 | 84.3% |
| GRU sequence model | 0.239 | 0.448 | 83.3% |
| Global top sellers | 0.081 | 0.131 | 50.8% |

![Next-basket prediction results](images/sequence_model.png)

The GRU is far better than global top sellers, but it does **not** beat the simple "personal favourites" rule.

### Why I still think this part is valuable

It is a useful negative result. Grocery habits are so repetitive that "suggest what they usually buy" is very hard to
beat, and a recurrent network does not find much extra structure in the order of baskets. The feature-based model
from part 10, which already includes these habits along with timing and product information, is the better
production choice. If I pushed this further I would try more products, longer histories, a Transformer instead of a
GRU, or feeding the reorder features into the sequence model.

---

## 13. Recommending products a customer has never bought

### The question

The reorder model handles repeat purchases. Growth also needs discovery: suggesting new products a customer is
likely to enjoy.

### Approach

Collaborative filtering, or "customers who shop like you also bought". I compared:

- **ALS (Alternating Least Squares):** learns a short list of hidden taste numbers for every customer and product,
  with BM25 weighting so that huge sellers like bananas do not drown out everything else. I tried 32, 64 and 128
  taste numbers.
- **Item-item similarity:** recommends products similar to the ones the customer already buys.
- **Baseline:** the most popular products the customer has not bought yet.

The test is strict. The models only learn from past orders. A recommendation counts as correct only if the customer
bought it for the **first time** in their next order, which the models never saw. 53,484 customers tried at least one
new product in their next order, and they form the test group. The data covers 103,102 customers, 49,146 products
and 6.6 million customer and product pairs.

### Results

| Model | Precision@10 | Recall@10 | Hit rate@10 |
|---|---|---|---|
| ALS (32 factors) | 0.0241 | 0.0532 | 19.8% |
| ALS (64 factors) | 0.0235 | 0.0527 | 19.6% |
| ALS (128 factors) | 0.0223 | 0.0510 | 18.8% |
| Item-item cosine | 0.0221 | 0.0479 | 17.8% |
| Popular (not yet bought) | 0.0214 | 0.0424 | 17.7% |

![Recommender results](images/recommender.png)

ALS with 32 factors is the best: for 19.8% of customers, at least one of its 10 suggestions was a product they then
bought for the first time, against 17.7% for popular products. Recall is 25% higher than the baseline.

These numbers look small, and that is normal. Predicting a first-ever purchase out of 49,000 products is much
harder than predicting a reorder, and most new items in a basket are impulse choices. The gap over popularity is
modest but real, and it shows the model learns taste: for Organic Baby Spinach, ALS suggests Organic Strawberries,
Organic Bananas, Organic Hass Avocado and Organic Grape Tomatoes, which is a coherent organic shopper's basket.

### What to do with it

A "you might also like" row in the app, and personalised new-product promotions instead of the same promotion for
everyone. The dashboard's customer explorer shows each customer's top 10 suggestions.

---

## 14. Other predictions about the next order

Beyond which products, a business might want to know a few more things about each customer's next order. For each
one I compared LightGBM with a simple rule based on the customer's own habits.

| Prediction | Why it matters | Score | Simple rule | LightGBM | Verdict |
|---|---|---|---|---|---|
| Basket size | Planning shoppers and delivery slots | MAE in items (lower is better) | 4.11 | 4.07 | About the same |
| Time of day (morning, afternoon, evening) | Timing notifications | Accuracy | 46.7% | 47.0% | About the same |
| Weekend or weekday | Planning capacity | Accuracy | 64.3% | 65.5% | About the same |
| Any reorders at all? | Whether to show "buy again" or discovery content | ROC AUC | 0.735 | 0.822 | The model adds value |

The rules were: their average basket size; their usual time band; whether most of their past orders were at the
weekend; and the share of their past orders that contained a reorder.

For basket size, time and day, people are creatures of habit and the simple rule is enough. Using a model there would
add complexity for no real gain.

The last one is different. Only 7% of next orders contain no reorders at all, and the model is much better at
spotting them (ROC AUC 0.822 vs 0.735, and PR AUC for "no reorder" 0.272 vs 0.229). The strongest signals are how
much the customer's basket size varies, their average basket and their usual hour and day.

![What predicts whether the next order has any reorders](images/any_reorder_drivers.png)

**What to do with it:** for customers likely to place a "no reorder" order, show discovery content (the
recommendations from part 13) instead of a "buy again" list.

---

## 15. Recommendations for the business

Pulling everything together, these are the actions I would propose, roughly in order of expected impact:

1. **Target win-back offers by predicted risk.** Send them to the top 10% by churn risk first. They lapse at 64%,
   twice the average, so the same budget reaches twice as many customers who would really have left. Customers in the
   small-basket segments deserve early attention, since about a third of them are at high risk.
2. **Make the first 10 orders count.** The reorder habit forms quickly (27% of a basket on order 2, 64% by order 10).
   Onboarding offers, a good "buy again" list from the second order on, and help building a regular basket all pay off
   most here.
3. **Personalise the "buy again" list with the reorder model.** It beats the best simple rule by 35% on PR AUC and
   lifts basket F1 from 0.33 to 0.39. Order the list by predicted probability, and explain suggestions with the
   customer's own habits.
4. **Time reminders to each customer's rhythm.** Use the customer's own average gap (7 days for frequent shoppers, 29
   for occasional ones) and the product's repurchase cycle. Flag customers whose gaps are stretching out.
5. **Run segment-specific campaigns.** Protect the weekly baby food shoppers with subscriptions and loyalty perks,
   give fresh herbs lovers recipe and produce bundles, and give paper goods lovers bulk deals and timed restock
   reminders.
6. **Use basket rules in the app and in promotions.** "Frequently bought together" for linked products, flavour
   bundles for product lines like skyr and Greek yogurt, and aisle-level suggestions to introduce new categories.
7. **Show discovery content when reorders are unlikely.** Use the "any reorder" model to swap the "buy again" row for
   ALS recommendations when a customer is likely to try something new.
8. **Keep it simple where simple works.** For basket size, time of day, weekend vs weekday and next-order timing, the
   customer's own history is nearly as good as a model. Use the simple versions and save complexity for where it pays.
9. **Test before rolling out.** Every result here is offline. Each action above should go through an A/B test that
   measures orders, retention and basket size.

---

## Limitations and what I would do next

### Limitations

- **Half the customers.** The full data would give somewhat more stable numbers, especially for rare products and
  rules. The code supports it (`SAMPLE_FRAC = 1`); it just needs a machine with more memory.
- **No prices.** I could not measure revenue, margin or the value of a customer, so basket size stands in for spend.
  The real cost of a win-back offer against the value of a saved customer cannot be calculated from this data.
- **No dates.** There is no seasonality, no holidays and no long-term trend. Timelines are rebuilt from gaps only.
- **The 30-day cap.** Churn is defined as "30 or more days", because the data cannot tell a 31-day wait from a
  six-month one. A real churn definition would probably use a longer window.
- **Unnamed weekdays.** Treating days 0 and 1 as the weekend is a well-supported assumption, but still an
  assumption.
- **Offline evaluation.** All scores measure how well past data is explained. They do not prove that showing a
  prediction to a customer changes what they do.
- **Segment quality.** The silhouette score is low (0.099), so the segment boundaries are soft. The segments are useful
  descriptions of behaviour, not hard categories.

### What I would do next

- Run everything on all customers.
- Add product embeddings and segment labels as features to the reorder model.
- Try a Transformer-based next-basket model and a two-tower recommender.
- Calibrate the churn probabilities so they can be read as real percentages, and estimate the value of acting on them
  if price data were available.
- Design an A/B test for the win-back targeting and the timed restock reminders.

---

## Glossary

| Term | Meaning |
|---|---|
| Reorder | An item the customer has bought before |
| RFM | Recency, Frequency, Monetary: a standard way to group customers by engagement |
| Support, confidence, lift | How common a pair is, how often B follows A, and how much more often than chance they appear together |
| Silhouette score | How clearly each customer sits inside their own segment, from -1 to 1 |
| Embedding | A list of numbers that represents a product, learned so that related products get similar numbers |
| MAE | Mean absolute error: the average size of the prediction error |
| ROC AUC | How well a model ranks positives above negatives (0.5 is random, 1 is perfect) |
| PR AUC | Like ROC AUC but focused on the rare positive class. A random guess scores the positive rate |
| F1 | A balance of precision (how many predicted items were right) and recall (how many real items were found) |
| Precision@10, hit rate@10 | Share of 10 suggestions that were bought, and share of customers who bought at least one of them |
| Kaplan-Meier, Cox model | Survival analysis methods that handle waits where only a minimum is known |
| SHAP | A method that splits each prediction into the contribution of each feature |
| Censored | A value where we only know a lower bound, such as "30 or more days" |
