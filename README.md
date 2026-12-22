# Credit Card Transactions Fraud Detection

![Credit card fraud detection sketch](image/Credit%20Card%20Fraud%20Detection%20Sketch.png)

Fraud flagging, customer segmentation and card activity analysis on 1.85 million credit card transactions, built with PySpark in local mode.

The data is the simulated Sparkov credit card dataset from Kaggle (`kartik2112/fraud-detection`). It is synthetic, so the findings describe how this dataset behaves, not how real card fraud behaves. The limitations section at the end covers this in detail.

## What this project does

1. **Cleans and checks the data**: explicit schema, rule checks, duplicate check, and new features (night flag, age, distance from home).
2. **Profiles fraud**: by category, hour, amount band, and a set of behavioural features.
3. **Flags fraud with rules**: nine rules, tested on a train period and on a later, unseen test period.
4. **Finds a group of burst cards**: 91 cards where every transaction is fraud, spread over 1 to 2 days.
5. **Segments customers**: k-means on 908 regular cards, with 20 random starts per k and k chosen by silhouette score.
6. **Looks at card activity over time**: cohorts, active cards, spend per card, and fraud by month.

## Dataset

| Item | Value |
|---|---|
| Rows | 1,852,394 |
| Train file (`fraudTrain.csv`) | 1,296,675 rows |
| Test file (`fraudTest.csv`) | 555,719 rows |
| Cards | 999 |
| Merchants | 693 |
| Date range | 2019-01-01 to 2020-12-31 |
| Fraud rate, train | 0.579% (7,506 fraud transactions) |
| Fraud rate, test | 0.386% (2,145 fraud transactions) |

The split is by time, not random. Train covers January 2019 to 21 June 2020. Test covers 21 June to 31 December 2020. That is the right way to test fraud rules, because a real system only ever sees the future. The test period has a lower fraud rate, which matters when reading precision later.

![Dataset overview](image/main_dataset_overview.png)

*Overview printed by `main.py`: row counts, fraud rate and date range for each split.*

## Tech and setup

- Python 3.12, PySpark 4.3.0, local mode (`local[4]`)
- Windows laptop, Git Bash, VS Code
- Matplotlib for the table images and charts

### Windows setup notes

Running Spark on Windows needed a few fixes. They are all in `src/common.py`, which every script uses to start Spark. It sets `SPARK_LOCAL_HOSTNAME`, binds the driver to `127.0.0.1`, and fixes the session time zone to UTC so hours and dates are the same on every machine.

Two settings can be changed with environment variables:

- `HADOOP_HOME`: where `winutils.exe` lives, if not in `C:\hadoop`
- `SPARK_DRIVER_MEMORY`: `4g` by default; use `2g` if memory is short

Problems I hit and how I fixed them:

| Problem | Cause | Fix |
|---|---|---|
| `Invalid Spark URL` on start | My computer name contains an underscore | Set `SPARK_LOCAL_HOSTNAME=localhost` and bind the driver to `127.0.0.1` |
| `UnsatisfiedLinkError NativeIO$Windows.access0` | Spark on Windows needs Hadoop's native files | Put `winutils.exe` and `hadoop.dll` in `C:\hadoop\bin` and set `HADOOP_HOME` |
| `DIVIDE_BY_ZERO` | Spark 4 has ANSI mode on, so dividing by zero raises an error | Use `F.try_divide`, which returns null instead |
| Out of memory | `.cache()` on a 4 GB driver | Removed the cache, loaded only the needed columns |

### Git notes

The two data files are about 351 MB and 150 MB. Pushing them gave HTTP 408 timeouts, so `data/` and `output/` are in `.gitignore` and only code, images and charts are pushed. To reproduce the results, download the two CSV files from Kaggle and put them in `data/`.

## Project structure

```
card-fraud-transactions/
├── main.py                  # load, schema, overview
├── requirements.txt
├── src/
│   ├── common.py            # shared paths, Spark session, haversine, saving results
│   ├── clean.py             # cleaning, checks, features
│   ├── fraud_profile.py     # window features and fraud profile
│   ├── fraud_rules.py       # nine rules on train and test
│   ├── card_check.py        # burst card investigation
│   ├── segmentation.py      # k-means customer segments
│   ├── fraud_activity.py    # cohorts, active cards, spend, fraud by month
│   └── charts.py            # draws the table images and charts
├── image/                   # table images of each script's output
├── charts/                  # charts
├── data/                    # not in Git
└── output/                  # not in Git (Parquet files and result CSVs)
```

Install Java 17 and the Python packages, then run the scripts in this order from the project root:

```bash
pip install -r requirements.txt

python main.py
python src/clean.py
python src/fraud_profile.py
python src/fraud_rules.py
python src/card_check.py
python src/segmentation.py
python src/fraud_activity.py
python src/charts.py
```

Each script prints its tables and saves them to `output/results/`. `charts.py` draws all the table images and charts from those files.

---

## Step 1: Cleaning (`src/clean.py`)

The script loads both files with an explicit schema, drops the unnamed index column (`_c0`), strips the `fraud_` prefix from merchant names, then counts how many rows fail each rule before filtering anything. It checks for duplicate `trans_num` values too.

![Cleaning rule check](image/clean_rule_check.png)

*No row failed any rule and there were no duplicates, so nothing was removed. That fits a simulated dataset. Real card data would not be this clean. Amount runs from a median of $47.45 to a maximum of $28,948.90. Customer age runs from 13 to 96. Distance from home to merchant runs from 0.02 to 152.12 km.*

![Rows by split](image/clean_rows_by_split.png)

*The clean data is written to Parquet, partitioned by `split` (train or test), so later scripts can read only the part they need.*

Features added:

![New features](image/clean_new_features.png)

*`is_night` is true for hours 22 to 3. `age` comes from date of birth. `distance_km` is the haversine distance between the cardholder's home and the merchant.*

---

## Step 2: Fraud profile (`src/fraud_profile.py`)

First the script builds window features for each card, using only earlier transactions. A transaction never sees itself or the future: the card's running average uses all earlier rows, the 1 and 24 hour features use a time range that ends one second before the transaction, and the previous-transaction features use `lag`. The features are: transaction number, seconds since the previous transaction, travel distance and speed since the previous transaction, transaction counts in the last 1 and 24 hours, spend in the last 24 hours, the card's running average and standard deviation, the ratio of the amount to the card's average, and the amount's z-score.

The profile below uses the train period only.

The dataset has two time columns that do not fully agree. `unix_time` runs about seven years behind `txn_time`, and because leap days do not line up, 28 February 2019 holds two original days mixed together. All ordering, gaps and windows therefore use `unix_time`. `txn_time` is used only for the hour, weekday and month. Speed is capped at 1,000 km/h, because gaps of a few seconds otherwise give impossible values.

### By category

![Fraud by category](image/profile_by_category.png)

*Online shopping (1.76%), online misc (1.45%) and in-store grocery (1.41%) have the highest fraud rates. Health and fitness (0.15%) and home (0.16%) are the lowest.*

### By hour

![Fraud by hour](image/profile_by_hour.png)

![Chart: fraud by hour](charts/chart_fraud_by_hour.png)

*Fraud rates jump at night. 22:00 is about 2.88% and 23:00 is about 2.84%. From midnight to 03:00 it is 1.4% to 1.5%. During the rest of the day it is around 0.1%.*

### By amount

![Fraud by amount band](image/profile_by_amount_band.png)

![Chart: fraud by amount](charts/chart_fraud_by_amount.png)

*Amount is the strongest single signal. Between $250 and $500 the fraud rate is 8.59%. Between $500 and $1,000 it is 23.07%, and above $1,000 it is 24.13%. So roughly 1 in 4 transactions over $500 is fraud. The $50 to $100 band has almost no fraud (0.01%), which looks like an artefact of how the data was simulated.*

### Feature medians, fraud against normal

![Feature medians](image/profile_feature_medians.png)

*Fraud transactions have a median amount of $386.04 against $47.27 for normal ones. Their amount-to-card-average ratio is 5.71 against 0.66. Distance from home and customer age barely separate fraud from normal, so they are not used in the rules.*

---

## Step 3: Fraud rules (`src/fraud_rules.py`)

I wrote nine rules from what the profile showed, then ran each one on train and on test. Test is the honest number, since the thresholds were chosen by looking at train.

- **R1**: amount of $250 or more
- **R2**: night (22:00 to 03:59)
- **R3**: amount at least 4 times the card's average
- **R4**: online or in-store grocery category
- **R5**: spend in the prior 24 hours of $1,000 or more
- Combinations: R1 and R2, (R1 or R3) and R2, and a score counting how many of R1 to R5 are true

Terms: *precision* is the share of flagged transactions that are fraud. *Recall* is the share of fraud that got flagged. *Alert rate* is the share of all transactions flagged.

### Train

![Rules on train](image/rules_train.png)

### Test

![Rules on test](image/rules_test.png)

![Chart: rule performance](charts/chart_rule_performance.png)

*The three rules to look at on test:*

- *R1 and R2 (amount of $250 or more, at night): 30.1% precision, 62.6% recall, flagging only 0.80% of transactions. It has the best balance of precision and recall (F1) on both train and test. It catches about 6 in 10 fraud cases, but 83% of the money lost to fraud, because the cases it misses are mostly small.*
- *Night alone (R2) catches 84.2% of fraud but has 1.4% precision and flags 23.4% of all transactions, which is far too noisy to use.*
- *A score of 3 or more out of 5: 17.0% precision, 72.2% recall, 1.64% alert rate. This catches more fraud than R1 and R2 but at lower precision.*

*Precision is lower on test for every rule. Part of this is that the test period has a lower fraud rate (0.386% against 0.579%), so the same rule flags more normal transactions per fraud case. The rules were also tuned on train.*

---

## Step 4: The burst cards (`src/card_check.py`)

My first attempt at segmentation put all customers into 2 clusters, and one cluster held only about 90 cards. That was suspicious. `card_check.py` looked at those cards and found a pattern: 91 cards where every transaction is fraud, with 6 to 19 transactions each, all within 1 to 2 days.

![Cards by fraud share](image/cards_by_fraud_share.png)

![Burst cards summary](image/burst_cards_summary.png)

*The 91 burst cards have 904 transactions, 100% of them fraud. That is 9.4% of all fraud in the dataset. These look like cards that were created, used up in a short burst, and dropped.*

The rule `active_days <= 2` picks out exactly these cards without using the fraud label. It only works looking back, though: every new card has two or fewer active days at first, so a live system could not use it to flag a card.

![Short-lived against regular cards](image/short_lived_vs_regular.png)

*Short-lived cards are completely different from regular ones, so they would distort any segmentation. I excluded them from the next step.*

---

## Step 5: Customer segmentation (`src/segmentation.py`)

K-means on the 908 regular cards (the 91 burst cards removed). Features are per card: transactions per month, average ticket, share of online, night and weekend transactions, share of big tickets, customer age and the population of the home town.

K-means can settle on a poor solution depending on where it starts, so each k is fitted from 20 random starts and the lowest-cost result is kept. I then picked k from 3 to 8 by silhouette score.

![Silhouette scores](image/silhouette_scores.png)

*k=6 has the highest silhouette at 0.313, narrowly ahead of k=7 (0.308) and k=4 (0.299). That is a fairly weak score: the segments are loose groups that overlap, not sharply separate types of customer. The table also shows Spark's own version of the score, which uses squared distances and so comes out higher (0.490). An earlier version of this project used a single random start and chose k=5, and other starts gave noticeably different groups.*

![Segment profiles](image/segment_profiles.png)

![Chart: segments compared](charts/chart_segments.png)

*Reading the six segments, from largest to smallest (the labels in the chart are generated from the two features furthest from the average card):*

- *Segment 0, older customers in small towns: 226 cards, average age 64, average town population 900, about $4,776 a month.*
- *Segment 1, frequent small purchases: 220 cards, about 104 transactions a month at an average ticket of $59.66.*
- *Segment 2, older customers in larger towns with the lowest spend: 187 cards, average age 66, about $4,063 a month and the smallest online share (10.3%).*
- *Segment 3, biggest spenders: 117 cards, about $9,449 a month, average town population 204,215 and the largest online share (20.8%).*
- *Segment 4, high tickets in small towns: 99 cards, average ticket $96.53, average town population 1,027.*
- *Segment 5, youngest and most active: 59 cards, average age 21, about 110 transactions a month and the most weekend activity.*

*The fraud rate by segment ranges from 0.32% to 0.65%. The segments are loose and the data is simulated, so I do not draw any conclusion from those differences.*

---

## Step 6: Card activity over time (`src/fraud_activity.py`)

I planned a cohort retention analysis, but the data does not allow it. All 908 regular cards have their first transaction in January 2019, so there is one cohort, and all of them are still active in December 2020.

![Cohorts](image/activity_cohorts.png)

![Active cards](image/activity_active_cards.png)

*Every card starts in 2019-01 and every card is active in the last month, so retention is 100% throughout. No retention curve exists in this data. I report that instead of building a chart that would show nothing.*

![Spend per card](image/activity_spend_per_card.png)

*Spend per card roughly doubles in December of both years, which looks like a holiday pattern built into the simulation.*

![Fraud by month](image/activity_fraud_by_month.png)

![Chart: monthly fraud](charts/chart_monthly_fraud.png)

*Monthly fraud counts stay between 258 and 592, and do not follow transaction volume (correlation 0.01), so the fraud rate tends to fall when volume rises. In December 2020 volume doubles and the rate drops to 0.18%, because fraud counts did not rise with it. Burst cards account for between 0% and about 20% of fraud in any month.*

---

## Findings

1. **Amount and time of day are the strongest signals.** Over $500, roughly 1 in 4 transactions is fraud. At 22:00 and 23:00 about 2.9% are.
2. **A simple rule works well.** Amount of $250 or more at night has 30.1% precision and 62.6% recall on unseen test data, flagging 0.80% of transactions. It catches 83% of fraud by value.
3. **Night alone is not usable.** 84.2% recall, but it flags 23.4% of all transactions.
4. **91 cards are 100% fraud.** They have 904 transactions over 1 to 2 days each and make up 9.4% of all fraud. `active_days <= 2` finds them without the label, but only in hindsight.
5. **Regular customers fall into 6 loose, overlapping groups**, which differ mostly in age, town size and spending habits.
6. **There is no retention story in this data.** Every card is present from the first month to the last.

---

## Limitations

- **The data is simulated.** Patterns such as the sharp jump at 22:00 and the almost fraud-free $50 to $100 band come from the simulator. The rules would need new thresholds on real card data.
- **The rules were chosen by looking at train.** Test is a later period, but it comes from the same simulator and mostly the same cards, so real performance would probably be lower.
- **Precision depends on the fraud rate.** It fell between train and test, when the fraud rate also fell, and would change again on data with a different rate.
- **Burst cards are defined in hindsight.** They can be described after the fact, not flagged on their first transaction.
- **The segments are loose groups.** They depend on the features chosen and use all 24 months, including fraudulent transactions.
- **There is no trained model.** The rules are a baseline. Logistic regression or gradient-boosted trees would be the natural next comparison.
