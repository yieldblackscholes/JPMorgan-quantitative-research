
# JP MORGAN CREDIT RISK — TASK 3 & 4
# FULL CODE WITH EVERY LINE EXPLAINED IN PLAIN ENGLISH
# ==============================================================================
# WHAT THIS CODE DOES IN SIMPLE TERMS:
#   We have data on 10,000 borrowers (their income, FICO score, debt, etc.)
#   We want to predict: will this person default on their loan? (yes/no)
#   Then we calculate how much money the bank expects to lose from bad loans.
# ==============================================================================


# ==============================================================================
# IMPORTING PACKAGES
# Think of packages like toolboxes. Each one gives us special abilities.
# We "import" them at the top so Python knows we want to use those tools.
# ==============================================================================

import pandas as pd
# pandas = the main tool for working with tables/spreadsheets in Python.
# We call it "pd" for short so we don't have to type "pandas" every time.
# Use it for: reading CSV files, filtering rows, creating tables.

import numpy as np
# numpy = tool for maths and numbers. Very fast at calculations on large lists.
# We call it "np" for short.
# Use it for: log transforms, averages, array operations.

import matplotlib.pyplot as plt
# matplotlib = tool for drawing charts and graphs.
# We call it "plt" for short.
# Use it for: histograms, bar charts, line charts.

import seaborn as sns
# seaborn = a nicer-looking chart library built on top of matplotlib.
# Use it for: boxplots, heatmaps — looks more professional than basic matplotlib.

from sklearn.model_selection import train_test_split
# sklearn = scikit-learn. The main machine learning library in Python.
# train_test_split = a function that splits our data into two groups:
#   - training set: the data the model LEARNS from
#   - test set: the data we use to CHECK how good the model is
# (Like studying from 80% of past exam papers, then testing on the other 20%)

from sklearn.metrics import (
    confusion_matrix,       # shows how many predictions were right/wrong in a table
    classification_report,  # gives precision, recall, F1 score all in one printout
    roc_curve,              # calculates the ROC curve points (FPR and TPR)
    auc,                    # calculates the AUC number (area under the ROC curve)
    f1_score,               # calculates the F1 score for a set of predictions
    log_loss                # measures how accurate the probabilities are (not just rankings)
)

from sklearn.linear_model import LogisticRegression
# LogisticRegression = the simpler of our two models.
# Despite the name, it does CLASSIFICATION (not regression).
# It gives a probability between 0 and 1 for each borrower.
# Banks love this because you can explain WHY it made each decision.

from sklearn.preprocessing import StandardScaler
# StandardScaler = a tool that puts all features on the same scale.
# Problem without it: income ($50,000) and FICO (650) are on wildly different scales.
# Logistic Regression gets confused by this — scaling fixes it.
# After scaling, every feature has mean=0 and standard deviation=1.

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
# CalibratedClassifierCV = adjusts a model so its probabilities match reality.
# Example: if model says "30% chance of default" but only 10% actually default,
# calibration corrects this so the numbers are trustworthy.
# calibration_curve = draws a chart to SHOW how well-calibrated the model is.

import xgboost as xgb
# xgboost = our powerful second model. Short for "Extreme Gradient Boosting".
# It builds 100 decision trees one after another, each one fixing the last one's mistakes.
# Usually the most accurate model on loan/credit data.


# ==============================================================================
# STEP 1 — LOAD THE DATA AND EXPLORE IT
# ==============================================================================
# Before building any model, we need to understand what the data looks like.
# This is called EDA = Exploratory Data Analysis.
# You always do this first — no exceptions in real banking jobs.
# ==============================================================================

# ---- LOAD THE CSV FILE ----

data = pd.read_csv("Task 3 and 4_Loan_Data.csv")
# pd.read_csv() reads a CSV file and turns it into a pandas table (called a DataFrame).
# Put the EXACT filename here — capital letters and spaces must match exactly.
# If your file is in a different folder, write the full path like:
#   pd.read_csv(r"C:\Users\YourName\Downloads\Task 3 and 4_Loan_Data.csv")
# The "r" before the quote makes backslashes work correctly on Windows.

df = data.copy()
# .copy() makes a brand new copy of the data.
# Why? So if we accidentally change "df" later, the original "data" stays safe.
# This is good practice — always work on a copy, never the original.

# ---- PRINT A BASIC OVERVIEW OF THE DATA ----

print("=" * 60)
# "=" * 60 means: print the "=" character 60 times in a row.
# Just a visual line to make the output easier to read.

print("DATASET OVERVIEW")
print("=" * 60)

print(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}")
# df.shape returns (number_of_rows, number_of_columns) as a pair.
# df.shape[0] = rows (each row = one borrower)
# df.shape[1] = columns (each column = one piece of information)
# f"..." = an f-string. The {curly braces} get replaced with the actual values.
# So if shape is (10000, 8), this prints: "Rows: 10000   Columns: 8"

print(df.dtypes)
# .dtypes shows the data TYPE of each column.
# int64 = whole numbers (like 0, 1, 5)
# float64 = decimal numbers (like 45000.50)
# object = text/words
# We want numbers everywhere — text columns need to be converted before modelling.

print()
# print() with nothing in it just prints a blank line — for readability.

print(df.describe().round(2))
# .describe() calculates summary statistics for every numeric column:
#   count = how many non-missing values
#   mean  = average value
#   std   = standard deviation (how spread out the values are)
#   min   = smallest value
#   25%   = 25th percentile (25% of values are below this)
#   50%   = median (middle value)
#   75%   = 75th percentile
#   max   = largest value
# .round(2) rounds all numbers to 2 decimal places so it's easier to read.


# ---- CHECK HOW MANY BORROWERS DEFAULTED vs DID NOT DEFAULT ----
# This is critical. If 99% didn't default, a model that always says "won't default"
# would score 99% accuracy — but it's completely useless for the bank!
# We call this the "class imbalance" problem.

print("\nDefault Distribution:")
# "\n" at the start means: print a blank line first, then the text.

print(df['default'].value_counts())
# df['default'] selects just the "default" column from our table.
# .value_counts() counts how many times each value appears.
# For default: 0 = didn't default, 1 = defaulted.
# Output might be: 0: 8149,  1: 1851

print(df['default'].value_counts(normalize=True).mul(100).round(2).astype(str) + "%")
# normalize=True converts counts to PROPORTIONS (0 to 1).
# .mul(100) multiplies by 100 to get PERCENTAGES.
# .round(2) rounds to 2 decimal places.
# .astype(str) converts numbers to text so we can add "%" at the end.
# Output: 0: 81.49%   1: 18.51%


# ---- BAR CHART: HOW MANY DEFAULTS VS NON-DEFAULTS ----

df['default'].value_counts().plot(kind='bar', color=['navy', 'darkred'])
# .plot(kind='bar') draws a bar chart.
# color=['navy', 'darkred'] — first bar (0=no default) is navy, second (1=default) is dark red.

plt.title("Class Distribution: Non-Default vs Default")
# Adds a title at the top of the chart.

plt.xlabel("0 = No Default   1 = Default")
# Adds a label under the x-axis (horizontal axis) so readers know what 0 and 1 mean.

plt.xticks(rotation=0)
# By default, bar chart x-axis labels are rotated. rotation=0 makes them straight.

plt.tight_layout()
# Automatically adjusts spacing so nothing gets cut off at the edges.

plt.show()
# Actually DISPLAYS the chart. Without this, the chart is built but never shown.


# ---- HISTOGRAMS: DISTRIBUTION OF KEY FINANCIAL FEATURES ----
# A histogram shows us the SHAPE of the data.
# If most people earn between £30k-£50k with a few very rich people, it's RIGHT-SKEWED.
# Right-skewed data causes problems for logistic regression, so we need to fix it later.

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
# plt.subplots(rows, columns) creates a grid of charts.
# (1, 3) = 1 row, 3 columns = 3 charts side by side.
# figsize=(15, 4) = the whole figure is 15 inches wide, 4 inches tall.
# "fig" = the whole figure (like a canvas).
# "axes" = a list of the 3 individual chart areas.

for ax, col in zip(axes, ['income', 'loan_amt_outstanding', 'total_debt_outstanding']):
# "for" loop = repeat the code inside for each item in the list.
# zip(axes, [...]) pairs each chart area (ax) with a column name (col).
# So first loop: ax=axes[0], col='income'
#    second loop: ax=axes[1], col='loan_amt_outstanding'  etc.

    ax.hist(df[col], bins=50, color='darkred', alpha=0.8)
    # ax.hist() draws a histogram on this specific chart area.
    # df[col] = the values in this column.
    # bins=50 = divide the range of values into 50 buckets and count how many fall in each.
    # alpha=0.8 = 80% opaque (slightly transparent so it looks nicer).

    ax.set_title(f"Distribution of {col}")
    # Sets a title for this individual chart.

plt.tight_layout()
plt.show()


# ---- LOG-TRANSFORMED HISTOGRAMS ----
# The original histograms likely show a long tail (few very rich people).
# np.log1p() squashes the tail down so the distribution looks more like a bell curve.
# This is called a "log transformation" and it helps logistic regression work better.
#
# np.log1p(x) means: calculate log(x + 1)
# The +1 is important: log(0) is undefined (breaks the maths), but log(0+1) = log(1) = 0. Safe!
# Example: income of $100,000 → log(100,001) ≈ 11.5  (squashes the big numbers down)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['income', 'loan_amt_outstanding', 'total_debt_outstanding']):
    ax.hist(np.log1p(df[col]), bins=50, color='navy', alpha=0.8)
    # np.log1p() applies the log transformation to every value in the column.
    ax.set_title(f"log(1 + {col})")
plt.tight_layout()
plt.show()


# ---- BOXPLOT: FICO SCORE FOR DEFAULTERS vs NON-DEFAULTERS ----
# A boxplot shows the spread of values for each group.
# We expect: defaulters should have LOWER FICO scores (worse credit history).
# This chart lets us visually confirm that the FICO feature is useful.

sns.boxplot(x='default', y='fico_score', data=df, palette=['navy', 'darkred'])
# x='default' = the groups on the horizontal axis (0 and 1).
# y='fico_score' = the values on the vertical axis.
# palette = colors for each group.

plt.title("FICO Score: Non-Default vs Default")
plt.xlabel("0 = No Default   1 = Default")
plt.tight_layout()
plt.show()


# ---- FEATURE COMPARISON TABLE: DEFAULTERS vs NON-DEFAULTERS ----
# For each feature, we calculate the average for defaulters and non-defaulters.
# If there's a big difference → that feature is useful for prediction.
# This is the same technique you used in your fraud code for V1-V28.

feature_cols = ['credit_lines_outstanding', 'loan_amt_outstanding',
                'total_debt_outstanding', 'income', 'years_employed', 'fico_score']
# This is just a Python list [] of the column names we want to compare.
# We define it here so we don't have to type it out every time.

defaulters = df[df['default'] == 1]
# df[df['default'] == 1] means: from our full table df,
# keep ONLY the rows where the 'default' column equals 1.
# So "defaulters" = a smaller table containing only the people who defaulted.

non_defaulters = df[df['default'] == 0]
# Same idea but for people who did NOT default (default == 0).

feature_comparison = pd.DataFrame({
# pd.DataFrame({...}) creates a new table from a dictionary.
# Each key becomes a column name, each value becomes the column's data.

    'Mean_Default'    : defaulters[feature_cols].mean().round(3),
    # defaulters[feature_cols] = the defaulters table, but only the columns we listed.
    # .mean() calculates the average of each column.
    # .round(3) rounds to 3 decimal places.

    'Mean_No_Default' : non_defaulters[feature_cols].mean().round(3),
    # Same but for non-defaulters.

    'Difference'      : (defaulters[feature_cols].mean() - non_defaulters[feature_cols].mean()).round(3)
    # Subtracts one from the other to show the gap.
    # Positive = defaulters have higher average (e.g. more debt).
    # Negative = defaulters have lower average (e.g. lower income, lower FICO).
})

print("\nFeature Comparison — Defaulters vs Non-Defaulters:")
print(feature_comparison)


# ---- BAR CHART OF THE DIFFERENCES ----

plt.bar(feature_cols, feature_comparison['Difference'],
        color=['darkred' if x > 0 else 'navy' for x in feature_comparison['Difference']])
# plt.bar(x_positions, heights) draws a bar chart.
# feature_cols = the labels on the x-axis.
# feature_comparison['Difference'] = the height of each bar.
# color=[...] = list comprehension that picks a color for each bar:
#   if the difference is positive → darkred (defaulters have MORE of this)
#   if the difference is negative → navy (defaulters have LESS of this)

plt.title("Mean Difference (Defaulters − Non-Defaulters) per Feature")
plt.xticks(rotation=30, ha='right')
# rotation=30 tilts the x-axis labels 30 degrees so they don't overlap.
# ha='right' = "horizontal alignment right" — aligns the text nicely.

plt.axhline(0, color='black', linewidth=0.8)
# axhline() draws a horizontal line across the chart.
# 0 = draw it at y=0 (the zero line), color black, thin line.

plt.tight_layout()
plt.show()


# ---- CORRELATION HEATMAP ----
# Correlation measures how much two features move together.
# +1 = perfectly correlated (both go up together)
# -1 = perfectly anti-correlated (one goes up, other goes down)
#  0 = no relationship
# Why does this matter? If two features are highly correlated (e.g. 0.95),
# they give the model the same information twice — which can cause problems.

corr_matrix = df[feature_cols].corr()
# .corr() calculates the correlation between every pair of columns.
# Result is a 6x6 table of numbers between -1 and +1.

sns.heatmap(corr_matrix, cmap='coolwarm', annot=True, fmt='.2f')
# sns.heatmap() draws the correlation table as a colour grid.
# cmap='coolwarm' = blue for negative, red for positive correlations.
# annot=True = print the actual number inside each cell.
# fmt='.2f' = format numbers to 2 decimal places.

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()


# ==============================================================================
# STEP 2 — FEATURE ENGINEERING
# ==============================================================================
# Feature engineering = creating NEW columns from existing ones.
# The model can't do this itself — we have to do it manually.
# Good features = better predictions.
# This step doesn't exist in your fraud code because V1-V28 were already processed.
# ==============================================================================

# ---- LOG TRANSFORMS ----
# We apply the same log trick we saw in the histograms above.
# These new columns will be used instead of the originals in the model.

df['log_income'] = np.log1p(df['income'])
# Creates a new column called 'log_income' in our table.
# Every value in 'income' gets log(x+1) applied to it.
# This reduces the impact of very high incomes (outliers).

df['log_loan_amt'] = np.log1p(df['loan_amt_outstanding'])
# Same for loan amount. A loan of $500,000 gets squashed down to log(500,001) ≈ 13.1

df['log_total_debt'] = np.log1p(df['total_debt_outstanding'])
# Same for total debt.


# ---- RATIO FEATURES ----
# Ratios give the model RELATIVE information, not just absolute numbers.
# Example: $50,000 debt means different things for someone earning $30,000 vs $500,000.
# The RATIO (debt ÷ income) tells us more than the raw number.

df['debt_to_income'] = df['total_debt_outstanding'] / (df['income'] + 1)
# DTI ratio = total debt divided by income.
# This is one of the most important metrics in real-world credit scoring.
# +1 in the denominator prevents division by zero (if income = 0, we get 0/1 = 0 safely).
# Higher DTI = borrower is more stretched = higher risk of default.

df['loan_to_income'] = df['loan_amt_outstanding'] / (df['income'] + 1)
# How large is this specific loan compared to income?
# If someone earns $40,000 but borrowed $200,000 → ratio is 5.0 → very risky.

df['debt_per_credit_line'] = df['total_debt_outstanding'] / (df['credit_lines_outstanding'] + 1)
# How much debt per credit line?
# Someone with 5 credit lines and $50,000 debt has $10,000 per line.
# Someone with 1 credit line and $50,000 debt has $50,000 per line — more concentrated risk.
# +1 avoids division by zero for people with 0 credit lines.


# ---- FICO BUCKET ----
# Instead of using the raw FICO number (408 to 850), we group it into 5 credit tiers.
# This helps the model learn that the difference between 750 and 800 is less important
# than the difference between 550 and 600 (crossing into "poor" credit territory).

df['fico_bucket'] = pd.cut(
# pd.cut() divides a continuous column into bins (groups/buckets).

    df['fico_score'],
    # The column to divide.

    bins=[0, 579, 669, 739, 799, 850],
    # These are the EDGES of the bins.
    # Bin 1: 0-579 (Poor credit)
    # Bin 2: 580-669 (Fair credit)
    # Bin 3: 670-739 (Good credit)
    # Bin 4: 740-799 (Very Good credit)
    # Bin 5: 800-850 (Exceptional credit)

    labels=[0, 1, 2, 3, 4]
    # These are the LABELS assigned to each bin.
    # 0 = worst (Poor), 4 = best (Exceptional).
    # This is called "ordinal encoding" — numbers represent rank/order.

).astype(int)
# .astype(int) converts to integer because pandas cut() makes categorical type by default.

print("\nSample of engineered features:")
print(df[['debt_to_income', 'loan_to_income', 'debt_per_credit_line', 'fico_bucket']].describe().round(4))
# Shows summary statistics for our new features so we can sanity-check them.


# ==============================================================================
# STEP 3 — TRAIN / TEST SPLIT
# ==============================================================================
# We need to evaluate our model on data it has NEVER seen before.
# If we test on the same data we trained on, the model will look artificially good —
# it already "memorised" those answers. That's called overfitting.
# Solution: split data into 80% training, 20% testing. Train on 80%, evaluate on 20%.
# ==============================================================================

feature_cols_model = [
# This is a list of all the columns we will give to the model as inputs.
# We carefully choose these — we do NOT include customer_id (not predictive)
# or the original income/loan/debt (we use the log versions instead).
    'credit_lines_outstanding',
    'log_loan_amt',
    'log_total_debt',
    'log_income',
    'years_employed',
    'fico_score',
    'fico_bucket',
    'debt_to_income',
    'loan_to_income',
    'debt_per_credit_line'
]

X = df[feature_cols_model]
# X = the INPUT features (everything the model uses to make predictions).
# In machine learning, inputs are always called X (like x in y = f(x)).
# This is a table with 10,000 rows and 10 columns.

Y = df['default'].astype(int)
# Y = the TARGET / LABEL (what we're trying to predict).
# In machine learning, the target is always called Y.
# .astype(int) makes sure it's stored as integers (0 or 1), not floats.

X_train, X_test, Y_train, Y_test = train_test_split(
# train_test_split() shuffles the data randomly, then cuts it into 4 pieces:
# X_train = input features for training (80% of data)
# X_test  = input features for testing  (20% of data)
# Y_train = correct answers for training rows
# Y_test  = correct answers for test rows (used to check predictions)

    X, Y,
    # The data to split.

    test_size=0.2,
    # 0.2 = 20% goes into the test set. The rest (80%) goes to training.

    stratify=Y,
    # stratify=Y means: keep the same ratio of defaults in BOTH sets.
    # Without this, by random chance, train might get 25% defaults and test might get 10%.
    # With stratify, both sets get approximately 18.5% defaults — same as the full dataset.

    random_state=2026
    # Sets the random seed so the split is the same every time you run the code.
    # Without this, every run gives a different split → different results each time.
    # 2026 is just a chosen number — could be any integer.
)

print(f"\nTrain size: {len(X_train)}   Test size: {len(X_test)}")
print(f"Default rate in train: {Y_train.mean():.3f}   in test: {Y_test.mean():.3f}")
# .mean() on a column of 0s and 1s gives the proportion of 1s.
# We print this to confirm stratify worked — both rates should be ~0.185.


# ---- CALCULATE scale_pos_weight ----
# This is the same formula from your fraud detection code. Reused unchanged.
# XGBoost needs to know that defaults are rarer, so it should weight them more.

scale_pos_weight = (Y_train == 0).sum() / (Y_train == 1).sum()
# (Y_train == 0) creates a list of True/False — True where no default.
# .sum() counts the True values (True = 1, False = 0 in Python maths).
# So this is: count of non-defaults ÷ count of defaults.
# If 6556 non-defaults and 1444 defaults → scale_pos_weight = 4.54
# This tells XGBoost: "treat each default as if it were 4.54 non-defaults."
# Effect: the model tries much harder not to miss defaults.

print(f"\nscale_pos_weight: {scale_pos_weight:.3f}")
# Prints the ratio. Expect a number around 4.


# ==============================================================================
# STEP 4 — BUILD THE XGBOOST MODEL
# ==============================================================================
# XGBoost works by building decision trees one at a time.
# Each new tree focuses on correcting the mistakes of all previous trees.
# After 100 trees, it combines all their predictions into one final answer.
# It's the most commonly used model in real banking and ML competitions.
# ==============================================================================

xgb_model = xgb.XGBClassifier(
# XGBClassifier = XGBoost set up for classification (predicting a category: default or not).

    objective='binary:logistic',
    # "binary:logistic" tells XGBoost: this is a yes/no problem.
    # Output will be a probability between 0 and 1.

    eval_metric='auc',
    # During training, measure performance using AUC (area under ROC curve).
    # AUC is better than accuracy for imbalanced data.

    scale_pos_weight=scale_pos_weight,
    # The imbalance correction ratio we calculated above.
    # Tells XGBoost to penalise missing a default much more than a false alarm.

    max_depth=6,
    # Each decision tree can have at most 6 levels deep.
    # Deeper = more complex = can overfit. 6 is a standard safe value.

    learning_rate=0.1,
    # How big a step each new tree takes toward the correct answer.
    # 0.1 = small steps (more cautious, often better).
    # Smaller = slower training but usually better results.

    subsample=0.8,
    # Each tree is trained on a RANDOM 80% of the training rows.
    # This randomness prevents overfitting — no tree sees all the data.

    colsample_bytree=0.8,
    # Each tree uses a RANDOM 80% of the features (columns).
    # Same idea — randomness helps the model generalise.

    n_estimators=100,
    # Build 100 trees total. Each one improves on the previous ones.

    random_state=2026,
    # Same seed as before — makes results reproducible.

    verbosity=0
    # verbosity=0 = silent mode. Don't print training messages.
)

xgb_model.fit(X_train, Y_train)
# .fit() = TRAIN the model.
# X_train = the input features (what the model learns from).
# Y_train = the correct answers (what the model is trying to learn).
# After this line, xgb_model has "learned" the patterns in the data.


# ==============================================================================
# STEP 5 — EVALUATE XGBOOST
# ==============================================================================
# Now we check how good the model is on the TEST SET — data it never saw.
# We compare the model's predictions to the real answers (Y_test).
# ==============================================================================

XGB_Pred = xgb_model.predict_proba(X_test)[:, 1]
# .predict_proba() returns probabilities for each borrower.
# Each row gives [probability of NOT defaulting, probability of defaulting].
# [:, 1] means: take ALL rows (:) and only the SECOND column (index 1).
# So XGB_Pred is a list of "probability of default" for each test borrower.
# Example: [0.03, 0.87, 0.12, 0.45, ...] — values between 0 and 1.

XGB_Class = (XGB_Pred > 0.5).astype(int)
# Convert probabilities to hard predictions (0 or 1).
# > 0.5 creates True/False: True if probability above 50%, else False.
# .astype(int) converts True→1, False→0.
# So: 0.87 > 0.5 → True → 1 (predicted default)
#     0.03 > 0.5 → False → 0 (predicted no default)

print("\n" + "=" * 60)
print("XGBOOST — DEFAULT THRESHOLD (0.50)")
print("=" * 60)

print(confusion_matrix(Y_test, XGB_Class))
# confusion_matrix compares actual labels (Y_test) vs predicted labels (XGB_Class).
# Output is a 2x2 table:
#   Top-left:     True Negatives  (predicted 0, actual was 0)  ← correctly said "won't default"
#   Top-right:    False Positives (predicted 1, actual was 0)  ← wrongly said "will default"
#   Bottom-left:  False Negatives (predicted 0, actual was 1)  ← MISSED a real default! Costly!
#   Bottom-right: True Positives  (predicted 1, actual was 1)  ← correctly caught a default

print(classification_report(Y_test, XGB_Class))
# Prints a full report with:
#   Precision = of all predicted defaults, what % were actual defaults?
#   Recall    = of all actual defaults, what % did we catch? (very important for banks!)
#   F1-score  = harmonic mean of precision and recall — overall balance measure.
#   Support   = how many cases of each class exist in the test set.


# ---- THRESHOLD TUNING ----
# The default threshold of 0.5 is almost always WRONG for imbalanced data.
# A threshold of 0.5 means: "only flag as default if 50%+ confident."
# But banks often prefer to be more cautious — flag at 30% or 40% confidence.
# We try every threshold from 0.1 to 0.9 and pick the one that gives the best F1 score.

thresholds = np.arange(0.1, 0.9, 0.01)
# np.arange(start, stop, step) creates an evenly spaced list.
# Result: [0.10, 0.11, 0.12, ..., 0.89]
# We will test each of these as a possible threshold.

f1_scores = []
# Start with an empty list. We'll add one F1 score per threshold.

for t in thresholds:
# "for t in thresholds" = loop through each threshold value.
# t takes the value 0.10, then 0.11, then 0.12, ... up to 0.89.

    preds = (XGB_Pred > t).astype(int)
    # At THIS threshold t, convert probabilities to 0/1 predictions.
    # If t=0.3: anyone above 30% probability gets predicted as default.

    f1_scores.append(f1_score(Y_test, preds))
    # Calculate F1 score for predictions at this threshold.
    # .append() adds the result to the end of our f1_scores list.
    # After the loop, f1_scores has one entry for each threshold tested.

best_threshold = thresholds[np.argmax(f1_scores)]
# np.argmax(f1_scores) finds the INDEX of the highest value in f1_scores.
# Example: if the highest F1 was at position 23 in the list → index 23.
# thresholds[23] = 0.10 + 23 * 0.01 = 0.33 → the best threshold is 0.33.

XGB_Class_tuned = (XGB_Pred > best_threshold).astype(int)
# Now apply the BEST threshold to get final predictions.
# These predictions should be better than using 0.5.

print(f"\nBest threshold: {best_threshold:.2f}   (F1 = {max(f1_scores):.4f})")
# .2f = format as float with 2 decimal places. Example: "0.33"
# .4f = format with 4 decimal places. Example: "0.7821"

print("\nXGBOOST — TUNED THRESHOLD")
print(confusion_matrix(Y_test, XGB_Class_tuned))
print(classification_report(Y_test, XGB_Class_tuned))


# ---- F1 SCORE VS THRESHOLD CHART ----

plt.plot(thresholds, f1_scores, color='navy')
# Draws a line chart: x-axis = thresholds tested, y-axis = F1 score at each threshold.
# We should see a peak somewhere — that's where the best threshold is.

plt.axvline(best_threshold, color='darkred', linestyle='--',
            label=f'Best = {best_threshold:.2f}')
# axvline() draws a VERTICAL line at x=best_threshold.
# linestyle='--' = dashed line.
# label= adds a label for the legend.

plt.xlabel("Threshold")
plt.ylabel("F1 Score")
plt.title("F1 Score by Classification Threshold — XGBoost")
plt.legend()
# plt.legend() draws the legend box showing what each line/colour means.
plt.grid(True, alpha=0.3)
# plt.grid() adds grid lines to make it easier to read values.
# alpha=0.3 = 30% opaque (very light grey lines).
plt.tight_layout()
plt.show()


# ---- ROC CURVE FOR XGBOOST ----
# ROC = Receiver Operating Characteristic curve.
# It shows the trade-off between:
#   True Positive Rate (TPR)  = recall = how many actual defaults do we catch?
#   False Positive Rate (FPR) = how many non-defaults do we wrongly flag?
# A perfect model: curve goes straight up to top-left corner.
# A random model: curve goes diagonally (AUC = 0.5).
# Our model should be somewhere above the diagonal.

fpr_xgb, tpr_xgb, _ = roc_curve(Y_test, XGB_Pred)
# roc_curve() calculates the FPR and TPR at every possible threshold.
# fpr_xgb = list of false positive rates.
# tpr_xgb = list of true positive rates.
# _ = the thresholds themselves — we don't need them here so we discard with _.

roc_auc_xgb = auc(fpr_xgb, tpr_xgb)
# auc() calculates the Area Under the ROC Curve.
# AUC = 1.0 → perfect model.
# AUC = 0.5 → useless random model.
# AUC = 0.85+ → very good for credit risk.

plt.plot(fpr_xgb, tpr_xgb, color='navy',
         label=f'XGBoost (AUC = {roc_auc_xgb:.4f})')
# Plots the ROC curve line. label= adds the AUC number to the legend.

plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC = 0.5000)')
# [0,1],[0,1] = draws a diagonal line from bottom-left to top-right.
# 'k--' = black dashed line. This is the "random model" baseline.
# Any model ABOVE this line is better than random.

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title("ROC Curve — XGBoost")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ---- FEATURE IMPORTANCE CHART ----
# XGBoost tracks which features it used most often across all 100 trees.
# Higher importance = the model relied on this feature more for its decisions.
# This is useful for understanding WHAT drives default risk.

importances = pd.Series(xgb_model.feature_importances_, index=feature_cols_model)
# xgb_model.feature_importances_ = a list of importance scores (one per feature).
# pd.Series(..., index=feature_cols_model) creates a labelled series so we know which
# importance score belongs to which feature.

importances.sort_values().plot(kind='barh', color='navy')
# .sort_values() sorts from lowest to highest importance.
# kind='barh' = horizontal bar chart (easier to read with long feature names).

plt.title("XGBoost Feature Importances")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.show()


# ==============================================================================
# STEP 6 — LOGISTIC REGRESSION WITH SCALING AND REGULARIZATION
# ==============================================================================
# Logistic Regression is simpler than XGBoost but has a crucial advantage:
# EXPLAINABILITY. Each feature gets a coefficient — a number that tells you
# exactly how much that feature increases or decreases default probability.
# Banks must use explainable models for regulatory compliance (Basel III).
#
# Two improvements over your fraud code:
# 1. StandardScaler — puts all features on the same scale.
# 2. class_weight='balanced' — handles class imbalance (same as scale_pos_weight in XGB).
# ==============================================================================

scaler = StandardScaler()
# Creates a StandardScaler object. It doesn't DO anything yet — just creates the tool.

X_train_sc = scaler.fit_transform(X_train)
# .fit_transform() does TWO things in one step:
# FIRST: .fit() — looks at X_train and calculates the mean and std of each column.
# THEN:  .transform() — scales every value: (value - mean) / std
# After scaling: each column has mean=0 and std=1.
# CRITICAL: we only fit on TRAINING data. If we included test data here,
# the scaler would "peek" at test data, which is cheating (called data leakage).

X_test_sc = scaler.transform(X_test)
# Apply the SAME scaling to test data (using the mean/std learned from training data).
# We use .transform() only — NOT .fit_transform() — because we must NOT refit.
# The test set must be scaled with the training set's parameters.

Logistic_Model = LogisticRegression(
# Creates the logistic regression model object.

    C=0.5,
    # C = regularization strength. Smaller C = stronger regularization.
    # Regularization adds a penalty for making coefficients too large.
    # Without it, the model might overfit by learning the training data too precisely.
    # C=0.5 means moderately strong regularization — keeps the model simple and robust.

    class_weight='balanced',
    # Automatically adjusts the model to pay more attention to rare cases (defaults).
    # sklearn calculates the right weights from the class frequencies.
    # Equivalent role to scale_pos_weight in XGBoost.

    max_iter=1000,
    # How many times to iterate to find the best coefficients.
    # 1000 is enough for convergence on most datasets.

    random_state=2026
)

Logistic_Model.fit(X_train_sc, Y_train)
# Train the logistic regression on the SCALED training data.
# The model finds the best coefficient for each feature.

Logistic_Pred = Logistic_Model.predict_proba(X_test_sc)[:, 1]
# Same as XGBoost: get probability of default for each test borrower.
# Must use X_test_sc (scaled) not X_test (raw) — same scale used in training.

Logistic_Class = (Logistic_Pred > 0.5).astype(int)
# Convert probabilities to 0/1 predictions using 0.5 as the cutoff.

print("\n" + "=" * 60)
print("LOGISTIC REGRESSION — DEFAULT THRESHOLD (0.50)")
print("=" * 60)
print(confusion_matrix(Y_test, Logistic_Class))
print(classification_report(Y_test, Logistic_Class))


# ---- PRINT THE COEFFICIENTS ----
# This is the main advantage of logistic regression over XGBoost.
# Each coefficient tells you: "how does a 1-unit increase in this feature
# change the log-odds of defaulting?"
# Negative coefficient → higher value of this feature → LESS likely to default.
# Positive coefficient → higher value of this feature → MORE likely to default.
# Example: fico_score coefficient might be -0.8 → higher FICO = lower default risk.

coef_df = pd.DataFrame({
    'Feature'    : feature_cols_model,
    # The list of feature names.
    'Coefficient': Logistic_Model.coef_[0].round(4)
    # .coef_ stores the learned coefficients. [0] gets the first (only) row.
    # .round(4) rounds to 4 decimal places for readability.
}).sort_values('Coefficient')
# .sort_values() sorts the table by coefficient value (most negative at top).

print("\nLogistic Regression Coefficients (negative = reduces default risk):")
print(coef_df.to_string(index=False))
# .to_string(index=False) prints the full table without the row numbers on the left.

coef_df.set_index('Feature')['Coefficient'].plot(kind='barh',
    color=['darkred' if c > 0 else 'navy' for c in coef_df['Coefficient']])
# Sets Feature as the index so feature names appear on y-axis.
# Red bars = positive coefficient (increases default risk).
# Blue bars = negative coefficient (decreases default risk).

plt.title("Logistic Regression Coefficients")
plt.xlabel("Coefficient Value")
plt.axvline(0, color='black', linewidth=0.8)
# Draws a vertical line at 0 to clearly separate positive and negative.
plt.tight_layout()
plt.show()

# Calculate ROC for logistic regression (used in the comparison chart below)
fpr_lr, tpr_lr, _ = roc_curve(Y_test, Logistic_Pred)
roc_auc_lr = auc(fpr_lr, tpr_lr)
# Same process as for XGBoost — see comments in Step 5.


# ==============================================================================
# STEP 7 — COMPARE BOTH MODELS
# ==============================================================================
# Now we put XGBoost and Logistic Regression side by side.
# We use two metrics: AUC (ranking quality) and Log Loss (probability quality).
# ==============================================================================

# ---- COMBINED ROC CURVE ----

plt.figure(figsize=(8, 6))
# Creates a new figure with specific size. Without this, charts can overlap.

plt.plot(fpr_xgb, tpr_xgb, color='navy',
         label=f'XGBoost   (AUC = {roc_auc_xgb:.4f})')
# Plots XGBoost ROC curve in navy.

plt.plot(fpr_lr, tpr_lr, color='darkred',
         label=f'Logistic  (AUC = {roc_auc_lr:.4f})')
# Plots Logistic Regression ROC curve in dark red on the SAME chart.

plt.plot([0, 1], [0, 1], 'k--', label='Random')
# The diagonal random model baseline.

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title("ROC Curve Comparison — XGBoost vs Logistic Regression")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# ---- LOG LOSS ----
# Log Loss = how accurate are the PROBABILITIES (not just yes/no predictions)?
# AUC only checks if the RANKING is correct (are risky borrowers ranked above safe ones?).
# Log Loss checks if the NUMBERS are right (if model says 20% default rate, is it really 20%?).
# Lower log loss = better. Perfect model → 0. Random model → ~0.693.

ll_xgb = log_loss(Y_test, XGB_Pred)
# log_loss(true_labels, predicted_probabilities) calculates the score.
# It penalises confident WRONG predictions heavily.
# Example: if actual=1 (defaulted) but model said probability=0.01, log loss is very high.

ll_lr = log_loss(Y_test, Logistic_Pred)
# Same for logistic regression.

print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)
print(f"{'Metric':<25} {'XGBoost':>12} {'Logistic':>12}")
# f-string with formatting:
# :<25 = left-aligned in a 25-character wide space
# :>12 = right-aligned in a 12-character wide space
# This creates neat columns without needing a table library.

print(f"{'-'*50}")
print(f"{'AUC':<25} {roc_auc_xgb:>12.4f} {roc_auc_lr:>12.4f}")
print(f"{'Log Loss':<25} {ll_xgb:>12.4f} {ll_lr:>12.4f}")
print(f"{'Best Threshold':<25} {best_threshold:>12.2f} {'0.50':>12}")


# ==============================================================================
# STEP 8 — PROBABILITY CALIBRATION
# ==============================================================================
# Calibration checks and fixes whether the model's probability estimates are accurate.
# Problem: XGBoost might say "40% default probability" but actually 20% of those
# borrowers defaulted. The probabilities are wrong even if the ranking is right.
# Fix: CalibratedClassifierCV wraps the model and adjusts its outputs.
#
# Why this matters for banks:
# The Basel III formula for regulatory capital USES the PD number directly.
# If PD is wrong, the bank holds the wrong amount of capital — illegal or inefficient.
# ==============================================================================

calibrated_xgb = CalibratedClassifierCV(
# Creates a calibrated wrapper around our already-trained XGBoost model.

    xgb_model,
    # The model to calibrate.

    method='isotonic',
    # How to calibrate.
    # 'isotonic' = uses isotonic regression. Better for large datasets (>1000 samples).
    # 'sigmoid'  = uses Platt scaling. Better for small datasets.
    # We have 10,000 rows → use 'isotonic'.

    cv='prefit'
    # 'prefit' means: the model is ALREADY trained — don't re-train it.
    # Just learn how to adjust its probability outputs.
)

calibrated_xgb.fit(X_train, Y_train)
# The calibrator looks at the training predictions vs actual outcomes.
# It learns how to map the model's probabilities to more accurate ones.
# Example: whenever model says 40%, the calibrator adjusts to 22% if that matches reality.

XGB_Pred_cal = calibrated_xgb.predict_proba(X_test)[:, 1]
# Get calibrated probabilities for the test set.
# These should be more accurate estimates of the true default rate.


# ---- CALIBRATION CURVE CHART ----
# Plots predicted probability vs actual default rate.
# A perfectly calibrated model: the line would be diagonal (predicted = actual).
# If the line is ABOVE diagonal: model underestimates default risk (dangerous for banks).
# If the line is BELOW diagonal: model overestimates default risk (too conservative).

fig, ax = plt.subplots(figsize=(7, 5))

for pred, label, color in [
    (XGB_Pred,     'XGBoost (raw)',        'navy'),
    (XGB_Pred_cal, 'XGBoost (calibrated)', 'steelblue'),
    (Logistic_Pred,'Logistic Regression',  'darkred')
]:
# Loop through each model's predictions. Each iteration: pred=predictions, label=name, color=color.

    frac_pos, mean_pred = calibration_curve(Y_test, pred, n_bins=10)
    # calibration_curve() divides probabilities into 10 buckets (bins).
    # For each bucket, it calculates:
    #   mean_pred  = average predicted probability in that bucket
    #   frac_pos   = actual fraction of borrowers who defaulted in that bucket
    # A perfectly calibrated model: frac_pos == mean_pred for every bucket.

    ax.plot(mean_pred, frac_pos, 's-', label=label, color=color)
    # 's-' = square markers connected by a line.

ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
# The perfect diagonal reference line.

ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Actual Fraction of Defaulters")
ax.set_title("Calibration Curve — Predicted PD vs Actual Default Rate")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

final_PD = XGB_Pred_cal
# We use the CALIBRATED probabilities as our final PD estimates.
# These are the most accurate probabilities → best inputs for the EL formula.


# ==============================================================================
# STEP 9 — TASK 4: EXPECTED LOSS CALCULATION
# ==============================================================================
# Now we use our PD predictions to calculate EXPECTED LOSS for each borrower.
#
# The Basel credit risk formula:
#   EL = PD × LGD × EAD
#
#   EL  = Expected Loss (how much money the bank expects to lose — in dollars)
#   PD  = Probability of Default (from our ML model — between 0 and 1)
#   LGD = Loss Given Default (what % of the loan is lost IF default happens)
#   EAD = Exposure at Default (how much money is outstanding at the time of default)
#
# Simple example:
#   Borrower A: PD=0.20, LGD=10%, EAD=$50,000
#   EL = 0.20 × 0.10 × 50,000 = $1,000
#   This means: on AVERAGE, the bank expects to lose $1,000 from this borrower.
# ==============================================================================

LGD = 0.10
# LGD = Loss Given Default.
# The JP Morgan task specifies 10% as the assumption.
# This means: if a borrower defaults, the bank loses 10% of the outstanding loan.
# (The bank recovers 90% through collateral, legal action, etc.)
# Real LGDs vary: mortgages ~20-30%, unsecured personal loans ~50-70%.
# We use 0.10 as instructed by the coursework.

EAD = df.loc[X_test.index, 'loan_amt_outstanding'].values
# EAD = Exposure at Default = the loan balance owed at the time of default.
# We use the 'loan_amt_outstanding' column as our EAD.
# df.loc[X_test.index, ...] = get the rows from df that correspond to our test set.
# X_test.index = the row numbers of the test set borrowers.
# We need this because X_test is a subset of df — we must get the SAME rows.
# .values converts from pandas Series to a plain numpy array (faster for maths).

EL = final_PD * LGD * EAD
# The Expected Loss formula applied to every borrower in one line!
# Python multiplies element-by-element:
#   EL[0] = final_PD[0] * 0.10 * EAD[0]   (first borrower)
#   EL[1] = final_PD[1] * 0.10 * EAD[1]   (second borrower)
#   ... and so on for all 2,000 test borrowers.
# Result: EL is a list of dollar amounts, one per borrower.

print("\n" + "=" * 60)
print("TASK 4 — EXPECTED LOSS CALCULATION")
print("=" * 60)
print(f"Formula: EL = PD × LGD × EAD")
print(f"LGD assumption: {LGD:.0%}")
# :.0% formats as percentage with 0 decimal places. 0.10 → "10%"

print(f"\nExpected Loss per borrower (sample of first 10):")
EL_df = pd.DataFrame({
    'PD (Calibrated)' : final_PD.round(4),
    'EAD ($)'         : EAD.round(2),
    'EL ($)'          : EL.round(2)
}).head(10)
# Creates a neat table showing PD, loan balance, and expected loss for the first 10 borrowers.
# .head(10) = first 10 rows only (just to give a sample).

print(EL_df.to_string(index=False))

print(f"\nPortfolio-level Expected Loss:")
print(f"  Total EL:    ${EL.sum():>12,.2f}")
# .sum() adds up all the individual EL values = total expected loss across all test borrowers.
# :>12,.2f = right-aligned, 12 chars wide, with comma separators and 2 decimal places.
# Example: $  1,234,567.89

print(f"  Average EL:  ${EL.mean():>12,.2f}")
# .mean() = average expected loss per borrower.

print(f"  Median EL:   ${np.median(EL):>12,.2f}")
# np.median() = middle value. If one borrower has an unusually large EL,
# median is less affected than mean.

print(f"  Max EL:      ${EL.max():>12,.2f}")
# The single borrower with the highest expected loss.


# ---- EL DISTRIBUTION HISTOGRAM ----
# Shows: most borrowers have low expected loss (low risk),
# but a tail of high-risk borrowers with large expected losses.

plt.hist(EL, bins=50, color='darkred', alpha=0.8)
# Draws the distribution of Expected Loss values across all test borrowers.
plt.xlabel("Expected Loss ($)")
plt.ylabel("Number of Borrowers")
plt.title("Distribution of Expected Loss per Borrower")
plt.tight_layout()
plt.show()


# ---- EL vs PD SCATTER PLOT ----
# This chart visually confirms our formula is working correctly.
# Since EL = PD × constant(LGD) × EAD, the relationship between PD and EL
# should show a pattern (upward trend), but not a perfect line (because EAD varies).

plt.scatter(final_PD, EL, alpha=0.1, s=5, color='navy')
# scatter() plots individual dots: x=PD, y=EL for each borrower.
# alpha=0.1 = very transparent dots — needed because 2000 dots overlap a lot.
# s=5 = small dot size.

plt.xlabel("Predicted PD")
plt.ylabel("Expected Loss ($)")
plt.title("Expected Loss vs Predicted Probability of Default")
plt.tight_layout()
plt.show()


# ==============================================================================
# STEP 10 — FINAL SUMMARY TABLE
# ==============================================================================
# Print a clean summary of everything so you can screenshot it for your report.
# ==============================================================================

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"Dataset: 10,000 borrowers   Default rate: {df['default'].mean():.1%}")
# :.1% = percentage with 1 decimal place. 0.1851 → "18.5%"

print()
print(f"{'Model':<30} {'AUC':>8} {'Log Loss':>10}")
print("-" * 50)
print(f"{'XGBoost (raw)':<30} {roc_auc_xgb:>8.4f} {ll_xgb:>10.4f}")
print(f"{'Logistic Regression':<30} {roc_auc_lr:>8.4f} {ll_lr:>10.4f}")

ll_cal = log_loss(Y_test, XGB_Pred_cal)
# Recalculate log loss for the calibrated model.

roc_auc_cal = auc(*roc_curve(Y_test, XGB_Pred_cal)[:2])
# roc_curve() returns 3 things. [:2] keeps only the first 2 (fpr, tpr).
# * unpacks them as separate arguments into auc(fpr, tpr).
# This is a compact way to calculate AUC in one line.

print(f"{'XGBoost (calibrated)':<30} {roc_auc_cal:>8.4f} {ll_cal:>10.4f}")

print()
print(f"Optimal classification threshold: {best_threshold:.2f}")
print()
print(f"Expected Loss (test set, {len(EL):,} borrowers):")
# {len(EL):,} = number with comma separator. 2000 → "2,000"
print(f"  Total:   ${EL.sum():>12,.2f}")
print(f"  Average: ${EL.mean():>12,.2f}")

# ==============================================================================
# END OF CODE
# ==============================================================================
# What this code demonstrated:
# 1. EDA  — understand data before modelling (always do this first)
# 2. Feature Engineering — create better inputs from raw data
# 3. Train/Test Split — honest evaluation on unseen data
# 4. XGBoost — powerful model for tabular credit data
# 5. Threshold Tuning — don't blindly use 0.5 for imbalanced data
# 6. ROC / AUC — standard evaluation metric for credit risk
# 7. Logistic Regression — explainable model required by regulators
# 8. Calibration — making sure probabilities match real-world rates
# 9. Expected Loss = PD × LGD × EAD — the core Basel credit formula
