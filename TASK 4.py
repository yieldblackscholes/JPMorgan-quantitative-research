# JP MORGAN — TASK 4
# FICO SCORE BUCKETING USING DYNAMIC PROGRAMMING + LIKELIHOOD FUNCTION
# EVERY SINGLE LINE EXPLAINED 

#
# WHAT IS THIS TASK IN SIMPLE WORDS?
# -----------------------------------
# Charlie's ML model can only accept CATEGORIES (like "bucket A", "bucket B"),
# not raw numbers (like 605, 722, 447).
#
# Problem: FICO scores go from 300 to 850 — that's 551 different integer values.
# We need to GROUP them into buckets (e.g. 5 or 10 groups).
#
# The question is: WHERE should we draw the boundaries?
# Bad approach: equally spaced (300-399, 400-499...) — ignores the data.
# GOOD approach: DYNAMIC PROGRAMMING — finds the boundaries that make each
# bucket as "pure" as possible (all defaults together, all non-defaults together).
#
# WHY DYNAMIC PROGRAMMING?
# ------------------------
# From your Notion notes and the JP Morgan resource:
# Dynamic Programming = break a big problem into small subproblems,
# solve each small problem once, store the answer, reuse it.
# Here: instead of trying ALL possible boundary combinations (too slow),
# we solve it layer by layer and build up to the best answer.
#
# THE MATH: LOG-LIKELIHOOD
# ------------------------
# From the Wikipedia link provided and your Notion notes on log/likelihood:
# For each bucket, we ask: given the defaults and non-defaults in this bucket,
# what is the probability of default (PD)?
# PD = (number of defaults in bucket) / (total in bucket)
#
# Likelihood = how probable is the data given our model?
# Log-likelihood = log of that probability (easier to calculate, same result).
# We MAXIMISE log-likelihood → the bucket boundaries that make the most sense
# statistically given the observed defaults.
#
# Log-likelihood for one bucket:
#   LL = D * log(PD) + (n - D) * log(1 - PD)
# Where:
#   D  = number of defaults in this bucket
#   n  = total borrowers in this bucket
#   PD = D/n (probability of default in this bucket)
# ==============================================================================


# ==================== PACKAGES ====================

import pandas as pd
# pandas = read data, create tables.

import numpy as np
# numpy = maths, log functions, arrays.

import matplotlib.pyplot as plt
# matplotlib = draw charts.

import seaborn as sns
# seaborn = nicer charts.

from scipy.optimize import minimize
# scipy.optimize.minimize = finds the input value that MINIMISES a function.
# We flip our log-likelihood negative and minimise it (= maximising it).
# Used as an alternative / verification method.


# ==============================================================================
# STEP 1 — LOAD AND EXPLORE THE DATA
# ==============================================================================

df = pd.read_csv("Task 3 and 4_Loan_Data.csv")
# Reads the CSV. Update path if the file is in a different folder.

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Rows: {df.shape[0]}    Columns: {df.shape[1]}")
print(f"FICO range: {df['fico_score'].min()} to {df['fico_score'].max()}")
print(f"Default rate: {df['default'].mean():.2%}")
# :.2% formats as percentage with 2 decimal places. 0.1851 → "18.51%"

print()
print("FICO Score Summary Statistics:")
print(df['fico_score'].describe().round(1))


# ---- FICO SCORE HISTOGRAM ----
# First, let's SEE the distribution of FICO scores.
# We expect most people to cluster in the 580-750 range.

plt.figure(figsize=(10, 4))
plt.hist(df['fico_score'], bins=50, color='navy', alpha=0.7, label='All borrowers')
plt.hist(df[df['default']==1]['fico_score'], bins=50,
         color='darkred', alpha=0.7, label='Defaulters')
# Plotting two histograms on the same chart.
# First: all borrowers in navy.
# Second: only defaulters in dark red.
# Overlapping them shows WHERE on the FICO scale defaults are concentrated.

plt.xlabel("FICO Score")
plt.ylabel("Number of Borrowers")
plt.title("FICO Score Distribution: All Borrowers vs Defaulters")
plt.legend()
# plt.legend() draws the key showing what each colour means.
plt.axvline(df['fico_score'].median(), color='gold', linestyle='--',
            label=f'Median: {df["fico_score"].median():.0f}')
# axvline() draws a vertical line at the median FICO score.
# linestyle='--' = dashed line.
plt.tight_layout()
plt.show()


# ---- DEFAULT RATE BY FICO SCORE ----
# Before building the model, let's verify the relationship:
# do lower FICO scores really mean higher default rates?

fico_default = df.groupby('fico_score')['default'].mean()
# .groupby('fico_score') groups all rows by their FICO value.
# ['default'].mean() calculates average default for each FICO value.
# Since default is 0/1, mean = proportion that defaulted.
# Result: a table where index=FICO score, value=default rate at that score.

# Smooth it by rolling average to see the trend more clearly
rolling_default = fico_default.rolling(window=10, center=True).mean()
# .rolling(window=10) looks at 10 consecutive FICO values at a time.
# .mean() averages them. This smooths out random noise.
# center=True means the window is centred on each point (5 before, 5 after).

plt.figure(figsize=(10, 4))
plt.plot(rolling_default.index, rolling_default.values, color='darkred', linewidth=2)
plt.xlabel("FICO Score")
plt.ylabel("Default Rate")
plt.title("Default Rate by FICO Score (10-point rolling average)")
plt.grid(True, alpha=0.3)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
# FuncFormatter applies a custom format to the y-axis labels.
# lambda y, _: f'{y:.0%}' → converts 0.18 to "18%" on the axis.
plt.tight_layout()
plt.show()
# We should see: as FICO goes up, default rate goes DOWN.
# This confirms FICO is a good predictor — the bucketing will be meaningful.


# ==============================================================================
# STEP 2 — UNDERSTAND THE MATH: LOG-LIKELIHOOD
# ==============================================================================
# FROM YOUR NOTION NOTES + WIKIPEDIA LIKELIHOOD FUNCTION LINK:
#
# Likelihood = probability of observing the data we have, given a model.
# Log-likelihood = log of that. We use log because:
#   1. Products become sums (easier maths)
#   2. Computers can handle it (very small probabilities don't underflow to 0)
#
# YOUR NOTION PAGE "Simple Understanding of this topic" says:
#   "incredibly small numbers → computers round to zero. Solution: take log."
#   "log(A × B × C) = log(A) + log(B) + log(C)"
# That's exactly why we use log-likelihood here.
#
# For ONE bucket with n borrowers of which D defaulted:
#   PD = D / n                          (estimated probability of default)
#   Log-likelihood = D*log(PD) + (n-D)*log(1-PD)
#
# For a SPLIT into multiple buckets:
#   Total LL = sum of LL for each bucket
#
# We MAXIMISE this total LL.
# Higher total LL = the bucket boundaries better explain the observed defaults.
# ==============================================================================

def log_likelihood_single_bucket(D, n):
    """
    Calculates the log-likelihood for ONE bucket.

    D = number of defaults in this bucket (an integer)
    n = total number of borrowers in this bucket (an integer)

    Returns: the log-likelihood score (a negative number; closer to 0 = better)
    """

    if n == 0:
        return 0
    # Edge case: if a bucket is empty, log-likelihood contribution = 0.
    # (No data = no information to measure.)

    PD = D / n
    # PD = Probability of Default for this bucket.
    # Simple formula: what fraction of people in this bucket actually defaulted?
    # Example: 50 defaults out of 200 people → PD = 0.25 (25%)

    if PD == 0 or PD == 1:
        return 0
    # Another edge case:
    # If PD = 0: log(0) = undefined (maths breaks). This means no one defaulted.
    # If PD = 1: log(1-1) = log(0) = undefined. Everyone defaulted.
    # In both cases, the bucket is perfectly "pure" but we can't compute log.
    # We return 0 (no uncertainty = no log-likelihood contribution needed).

    LL = D * np.log(PD) + (n - D) * np.log(1 - PD)
    # THE LOG-LIKELIHOOD FORMULA — most important line in the whole code.
    #
    # Breaking it down:
    # D * np.log(PD)          = contribution from people who DID default
    #   If PD is close to 1 (most defaulted), log(PD) is close to 0 → good
    #   If PD is close to 0 (few defaulted but some did), log(PD) is very negative → bad
    #
    # (n - D) * np.log(1 - PD) = contribution from people who did NOT default
    #   (n - D) = number of non-defaulters in this bucket
    #   np.log(1 - PD) = if 1-PD is high (most didn't default), this is close to 0 → good
    #
    # Total LL = sum of both terms.
    # More negative = worse fit. Less negative (closer to 0) = better fit.

    return LL


def total_log_likelihood(boundaries, fico_scores, defaults):
    """
    Calculates the TOTAL log-likelihood for ALL buckets combined.

    boundaries = list of cut points, e.g. [500, 600, 700]
                 These define the bucket edges.
                 Example: [500, 600, 700] creates 4 buckets:
                   Bucket 0: FICO < 500
                   Bucket 1: 500 ≤ FICO < 600
                   Bucket 2: 600 ≤ FICO < 700
                   Bucket 3: FICO ≥ 700

    fico_scores = array of all FICO scores in the dataset
    defaults    = array of 0/1 default labels (same order as fico_scores)

    Returns: total log-likelihood (we want to MAXIMISE this)
    """

    all_boundaries = [300] + sorted(boundaries) + [851]
    # We add the min (300) and max+1 (851) as the outer edges.
    # sorted() ensures boundaries are in order (low to high).
    # Result example: [300, 500, 600, 700, 851]

    total_LL = 0
    # We'll add up the log-likelihood from each bucket.

    for i in range(len(all_boundaries) - 1):
        # Loop through each pair of consecutive boundaries.
        # i=0: lower=300, upper=500 → first bucket
        # i=1: lower=500, upper=600 → second bucket
        # etc.

        lower = all_boundaries[i]
        upper = all_boundaries[i + 1]
        # lower and upper are the edges of this bucket.

        mask = (fico_scores >= lower) & (fico_scores < upper)
        # mask = a True/False array: True for borrowers whose FICO falls in this bucket.
        # & means AND — must satisfy BOTH conditions.
        # Example: if lower=500, upper=600:
        #   score 550 → (550>=500) AND (550<600) → True → in this bucket
        #   score 620 → (620>=500) AND (620<600) → False → not in this bucket

        n = mask.sum()
        # mask.sum() counts how many True values = how many borrowers in this bucket.

        D = defaults[mask].sum()
        # defaults[mask] = only the default values for borrowers IN this bucket.
        # .sum() counts how many of them defaulted (since 1=default, 0=not).

        total_LL += log_likelihood_single_bucket(D, n)
        # Add this bucket's log-likelihood to the running total.

    return total_LL


# ==============================================================================
# STEP 3 — DYNAMIC PROGRAMMING SOLUTION
# ==============================================================================
# FROM THE JP MORGAN DYNAMIC PROGRAMMING LINK:
# Dynamic Programming = "solving complex problems by breaking them down into
# simpler subproblems. It is applicable to problems exhibiting overlapping
# subproblems and optimal substructure."
#
# HOW WE APPLY IT HERE:
# ---------------------
# Instead of trying every possible set of boundaries (too slow — millions of combinations),
# we build the solution step by step:
#
# Step A: Pre-compute the log-likelihood for EVERY possible segment [i, j]
#         (from FICO value i to FICO value j). Store them in a table.
#
# Step B: Use dynamic programming to find which combination of k segments
#         gives the highest total log-likelihood.
#
# WHY IS THIS FASTER?
# Each sub-problem (what's the best LL for scores 300-500?) is solved ONCE
# and stored. We never solve the same sub-problem twice.
# This turns what would be an O(n^k) problem into an O(n^2 * k) problem —
# massively faster for large datasets.
# ==============================================================================

print("\n" + "=" * 60)
print("STEP 3 — DYNAMIC PROGRAMMING BUCKETING")
print("=" * 60)

# ---- Prepare data ----
fico_scores = df['fico_score'].values
# .values converts from pandas Series to a plain numpy array.
# Faster for the mathematical operations in our loops below.

defaults = df['default'].values
# Same — the 0/1 default labels as a numpy array.

fico_min = int(fico_scores.min())
# int() converts numpy integer to Python integer (needed for range() later).
# Minimum FICO score in the data.

fico_max = int(fico_scores.max()) + 1
# +1 because we want the range to be INCLUSIVE of the max value.
# In Python, range(a, b) goes up to b-1. So +1 includes the last value.

print(f"FICO range in data: {fico_min} to {fico_max - 1}")

# ---- Pre-compute cumulative sums (for efficiency) ----
# For the DP to be fast, we need to quickly look up:
#   "how many defaults are there between FICO=x and FICO=y?"
# We do this with CUMULATIVE SUMS — pre-compute once, look up in O(1) time.

fico_range = range(fico_min, fico_max + 1)
# This is the list of all possible FICO score values in our data range.
# Example: range(408, 851) = [408, 409, 410, ..., 850]

# Build arrays indexed by FICO score value
n_at_score = np.zeros(fico_max + 1, dtype=int)
# n_at_score[x] = how many borrowers have exactly FICO score x.
# We create an array of zeros first, then fill it in.

d_at_score = np.zeros(fico_max + 1, dtype=int)
# d_at_score[x] = how many DEFAULTERS have exactly FICO score x.

for score, default_val in zip(fico_scores, defaults):
    # zip() pairs each score with its corresponding default value.
    # We loop through all 10,000 borrowers.
    n_at_score[int(score)] += 1
    # Increment the count for this FICO score value.
    d_at_score[int(score)] += default_val
    # Add 1 if defaulted (0 if not, so += 0 doesn't change anything).

# Cumulative sums — this is the key efficiency trick
cum_n = np.cumsum(n_at_score)
# np.cumsum = cumulative sum. cum_n[x] = total borrowers with FICO ≤ x.
# Example: if 5 people have score 400, 8 have score 401:
#   cum_n[400] = 5
#   cum_n[401] = 13  (5 + 8)
#   cum_n[500] = everything with FICO ≤ 500 added up
# This lets us quickly find "how many people are between FICO 500 and 600"
# WITHOUT looping through all 10,000 rows again.

cum_d = np.cumsum(d_at_score)
# Same but for defaults. cum_d[x] = total defaulters with FICO ≤ x.


def get_ll_segment(low, high):
    """
    Fast log-likelihood for the segment [low, high).
    Uses pre-computed cumulative sums — no loop needed!

    low  = lower FICO boundary (inclusive)
    high = upper FICO boundary (exclusive)
    """

    if low == 0:
        n = cum_n[high - 1]
        D = cum_d[high - 1]
    else:
        n = cum_n[high - 1] - cum_n[low - 1]
        D = cum_d[high - 1] - cum_d[low - 1]
    # Subtraction of cumulative sums gives the count in any range.
    # Example: borrowers between FICO 500 and 600:
    #   cum_n[599] - cum_n[499]
    # This is O(1) — instant lookup, no loop!

    return log_likelihood_single_bucket(D, n)


# ---- DYNAMIC PROGRAMMING ALGORITHM ----
# We want to find the best k boundaries that maximise total log-likelihood.
# This is the DP core.

def find_best_buckets_dp(num_buckets, fico_min, fico_max):
    """
    Uses Dynamic Programming to find the optimal bucket boundaries.

    num_buckets = how many buckets we want (e.g. 5, 10)
    fico_min    = minimum FICO score
    fico_max    = maximum FICO score (exclusive upper bound)

    Returns: list of boundary points (the cut scores between buckets)
    """

    n_scores = fico_max - fico_min
    # Total number of distinct score values we're partitioning.

    # dp[i][j] = best log-likelihood using i buckets for scores [fico_min, fico_min+j)
    # We initialise with negative infinity meaning "not yet computed".
    dp = np.full((num_buckets + 1, n_scores + 1), -np.inf)
    # np.full(shape, value) creates an array filled with that value.
    # -np.inf = negative infinity. Any real log-likelihood will be greater.

    split = np.zeros((num_buckets + 1, n_scores + 1), dtype=int)
    # split[i][j] stores WHERE we split to get the best score dp[i][j].
    # We'll trace back through this to reconstruct the actual boundaries.

    dp[0][0] = 0
    # Base case: 0 buckets covering 0 scores has LL = 0. Makes sense.

    for i in range(1, num_buckets + 1):
        # i = how many buckets we're building (1, 2, 3, ... num_buckets)

        for j in range(i, n_scores + 1):
            # j = how many FICO score positions we're covering.
            # Must have j >= i because each bucket needs at least 1 score value.

            for m in range(i - 1, j):
                # m = where we place the LAST split.
                # The last bucket covers scores from m to j.
                # The previous (i-1) buckets optimally cover 0 to m.

                prev_ll = dp[i - 1][m]
                # Best LL from the previous (i-1) buckets covering 0 to m.
                # Looked up directly — this is the "store and reuse" of DP!

                if prev_ll == -np.inf:
                    continue
                # If previous state was never reached, skip it.

                low  = fico_min + m
                high = fico_min + j
                # Convert from index back to actual FICO score values.

                seg_ll = get_ll_segment(low, high)
                # Get the log-likelihood for this last bucket [low, high).

                total = prev_ll + seg_ll
                # Total LL = previous buckets' LL + this bucket's LL.

                if total > dp[i][j]:
                    # If this is better than what we found before for (i buckets, j scores):
                    dp[i][j] = total
                    # Update the best LL.
                    split[i][j] = m
                    # Remember where we split.

    # ---- Reconstruct the boundaries by tracing back through 'split' ----
    boundaries = []
    j = n_scores
    # Start from the end (all scores covered).

    for i in range(num_buckets, 0, -1):
        # Trace back from num_buckets down to 1.
        m = split[i][j]
        # Where did we place the split for i buckets covering j scores?
        if m > 0:
            boundaries.append(fico_min + m)
            # Convert index back to FICO score and record it as a boundary.
        j = m
        # Move j back to where the split was, to continue tracing.

    boundaries = sorted(boundaries)
    # Sort boundaries from lowest to highest FICO score.

    best_ll = dp[num_buckets][n_scores]
    print(f"  Best log-likelihood for {num_buckets} buckets: {best_ll:.2f}")

    return boundaries, best_ll


# ---- RUN THE DP FOR DIFFERENT NUMBERS OF BUCKETS ----
print("\nFinding optimal buckets...")
print("-" * 40)

results = {}
for n_buckets in [3, 5, 7, 10]:
    # We test 4 different bucket counts to see how many is best.
    print(f"\nTrying {n_buckets} buckets:")
    boundaries, ll = find_best_buckets_dp(n_buckets, fico_min, fico_max)
    results[n_buckets] = {'boundaries': boundaries, 'log_likelihood': ll}
    print(f"  Optimal boundaries: {boundaries}")


# ==============================================================================
# STEP 4 — CHOOSE THE BEST NUMBER OF BUCKETS
# ==============================================================================
# More buckets = higher log-likelihood (more flexibility to fit the data).
# But too many buckets = overfitting (no borrowers in some buckets = useless).
#
# We use the "elbow method" — plot LL vs num_buckets.
# At some point, adding more buckets gives diminishing returns.
# The "elbow" in the curve is the sweet spot.
# ==============================================================================

ll_values = [results[k]['log_likelihood'] for k in [3, 5, 7, 10]]
# Extract the log-likelihood for each number of buckets tried.

plt.figure(figsize=(7, 4))
plt.plot([3, 5, 7, 10], ll_values, 'o-', color='navy')
# 'o-' = circle markers connected by a line.
for k, ll in zip([3, 5, 7, 10], ll_values):
    plt.annotate(f'{k} buckets', (k, ll), textcoords="offset points",
                 xytext=(5, 5), fontsize=9)
    # annotate() adds text labels next to each data point.
    # textcoords="offset points" = label is offset 5 pixels right and 5 up.

plt.xlabel("Number of Buckets")
plt.ylabel("Total Log-Likelihood")
plt.title("Log-Likelihood vs Number of Buckets (Elbow Method)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
# Look for where the curve flattens. If 5→7 gives a big jump but 7→10 is small,
# then 7 is probably the right choice.

# We'll proceed with 5 buckets for clarity (good balance of simplicity and fit)
CHOSEN_BUCKETS = 5
optimal_boundaries = results[CHOSEN_BUCKETS]['boundaries']

print(f"\nChosen: {CHOSEN_BUCKETS} buckets")
print(f"Optimal FICO boundaries: {optimal_boundaries}")


# ==============================================================================
# STEP 5 — APPLY THE BUCKETS AND CALCULATE PD PER BUCKET
# ==============================================================================
# Now we take our optimal boundaries and:
# 1. Assign every borrower to a bucket
# 2. Calculate the Probability of Default for each bucket
# 3. This PD is what Charlie's model will use
# ==============================================================================

all_bounds = [300] + optimal_boundaries + [851]
# Full boundary list including the outer edges.
# Example: [300, 520, 580, 640, 700, 851]

bucket_labels = []
# We'll create a descriptive label for each bucket (e.g. "300–519").

for i in range(len(all_bounds) - 1):
    label = f"{all_bounds[i]}–{all_bounds[i+1]-1}"
    bucket_labels.append(label)
# Loops through pairs of boundaries to create labels.
# f"{300}–{520-1}" → "300–519"

df['fico_bucket'] = pd.cut(
    df['fico_score'],
    bins=all_bounds,
    labels=bucket_labels,
    right=False,
    include_lowest=True
)
# pd.cut() divides a continuous column into bins.
# bins=all_bounds = the edges of each bin.
# labels=bucket_labels = human-readable names for each bin.
# right=False = intervals are [lower, upper) — includes lower, excludes upper.
# include_lowest=True = the very first bin includes its lower bound.
# Result: each row in df now has a 'fico_bucket' label like "300–519".

# ---- Calculate PD (Probability of Default) per bucket ----
bucket_stats = df.groupby('fico_bucket', observed=True).agg(
    Total=('default', 'count'),
    Defaults=('default', 'sum'),
).reset_index()
# .groupby('fico_bucket') groups all rows by their bucket.
# .agg() calculates multiple statistics at once:
#   Total    = count of rows (total borrowers in bucket)
#   Defaults = sum of 'default' column (number who defaulted, since 1+1+0+1 = 3)
# .reset_index() turns the group labels back into a regular column.

bucket_stats['PD'] = bucket_stats['Defaults'] / bucket_stats['Total']
# PD = Probability of Default = defaults / total for each bucket.
# This is the KEY OUTPUT — the estimated default probability for each FICO range.

bucket_stats['Non_Defaults'] = bucket_stats['Total'] - bucket_stats['Defaults']
# How many people in each bucket did NOT default.

bucket_stats['PD_pct'] = (bucket_stats['PD'] * 100).round(2).astype(str) + '%'
# Convert PD to a percentage string for display. 0.2341 → "23.41%"

bucket_stats['LL_contribution'] = bucket_stats.apply(
    lambda row: log_likelihood_single_bucket(row['Defaults'], row['Total']), axis=1
)
# Apply our log_likelihood function to each row.
# lambda row: ... = a mini-function applied to each row.
# axis=1 = apply across columns (per row), not across rows (per column).
# This shows the log-likelihood contribution from each bucket.

print("\n" + "=" * 60)
print("BUCKET RESULTS — OPTIMAL DP SOLUTION")
print("=" * 60)
print(bucket_stats[['fico_bucket', 'Total', 'Defaults', 'Non_Defaults', 'PD_pct', 'LL_contribution']].to_string(index=False))
# to_string(index=False) prints without the row numbers on the left.


# ==============================================================================
# STEP 6 — VISUALISE THE RESULTS
# ==============================================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
# Creates 3 charts side by side.

# ---- Chart 1: Borrowers per bucket ----
axes[0].bar(bucket_stats['fico_bucket'], bucket_stats['Total'], color='navy', alpha=0.8)
axes[0].set_title("Borrowers per FICO Bucket")
axes[0].set_xlabel("FICO Bucket")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis='x', rotation=30)
# tick_params changes the x-axis tick label appearance.
# rotation=30 tilts the labels 30 degrees so they don't overlap.

# ---- Chart 2: PD per bucket ----
colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(bucket_stats)))
# plt.cm.RdYlGn_r = a colour map: Red (high default) to Green (low default), reversed.
# np.linspace(0.1, 0.9, n) = n evenly spaced values from 0.1 to 0.9.
# This gives each bucket a colour ranging from green (low PD) to red (high PD).

axes[1].bar(bucket_stats['fico_bucket'], bucket_stats['PD'] * 100,
            color=colors, alpha=0.9)
axes[1].set_title("Probability of Default per Bucket (%)")
axes[1].set_xlabel("FICO Bucket")
axes[1].set_ylabel("Default Rate (%)")
axes[1].tick_params(axis='x', rotation=30)
for idx, row in bucket_stats.iterrows():
    axes[1].text(idx, row['PD'] * 100 + 0.5, f"{row['PD']*100:.1f}%",
                 ha='center', fontsize=9)
    # Add the percentage number above each bar.
    # ha='center' = horizontal alignment = centred.

# ---- Chart 3: Stacked bar — defaults vs non-defaults ----
axes[2].bar(bucket_stats['fico_bucket'], bucket_stats['Non_Defaults'],
            label='No Default', color='navy', alpha=0.8)
axes[2].bar(bucket_stats['fico_bucket'], bucket_stats['Defaults'],
            bottom=bucket_stats['Non_Defaults'],
            label='Default', color='darkred', alpha=0.8)
# Two bar charts on the same axes, second one stacked on top of first.
# bottom= = where the second bar starts (at the top of the first bar).
axes[2].set_title("Defaults vs Non-Defaults per Bucket")
axes[2].set_xlabel("FICO Bucket")
axes[2].set_ylabel("Count")
axes[2].tick_params(axis='x', rotation=30)
axes[2].legend()

plt.suptitle("FICO Score Bucketing — Optimal DP Solution", fontsize=13, fontweight='bold')
# suptitle() adds an overall title above all three charts.
plt.tight_layout()
plt.show()


# ==============================================================================
# STEP 7 — VERIFY WITH SCIPY OPTIMISER (ALTERNATIVE METHOD)
# ==============================================================================
# As a sense check, we use scipy's optimise function to find boundaries.
# This is an ALTERNATIVE approach — not DP — but should give similar boundaries.
# If both methods agree, we can trust our answer.
#
# FROM YOUR NOTION NOTES ON OPTIMISATION:
# We define a function we want to MINIMISE.
# Since we want to MAXIMISE log-likelihood, we feed in NEGATIVE log-likelihood.
# Minimising negative LL = Maximising LL. Same result.
# ==============================================================================

print("\n" + "=" * 60)
print("STEP 7 — SCIPY VERIFICATION")
print("=" * 60)

def negative_total_ll(boundaries):
    """
    Returns NEGATIVE log-likelihood (so minimising this = maximising LL).
    Used by scipy's minimise function.
    """
    boundaries_int = [int(round(b)) for b in boundaries]
    # scipy passes floating point boundaries. We round to integers because
    # FICO scores are whole numbers.
    # [int(round(b)) for b in boundaries] = list comprehension:
    # applies int(round(...)) to every boundary value.

    return -total_log_likelihood(boundaries_int, fico_scores, defaults)
    # Negative! We want to maximise LL, scipy minimises, so flip the sign.


# Initial guess: equally spaced boundaries (naive starting point)
n_bounds = CHOSEN_BUCKETS - 1
# Number of boundary points = number of buckets - 1.
# 5 buckets needs 4 boundary points.

initial_guess = np.linspace(fico_min + 50, fico_max - 50, n_bounds)
# np.linspace(start, stop, num) = num evenly spaced values from start to stop.
# Start 50 above min and 50 below max to give the optimiser room to move.

result = minimize(
    negative_total_ll,
    # The function to minimise.

    initial_guess,
    # Starting point for the search.

    method='Nelder-Mead',
    # Nelder-Mead = a simple optimisation algorithm that doesn't need gradients.
    # Works well for boundary-finding problems with integer constraints.

    options={'xatol': 1, 'fatol': 0.1, 'maxiter': 10000}
    # xatol = acceptable error in x (boundaries). 1 = accurate to 1 FICO point.
    # fatol = acceptable error in function value (LL).
    # maxiter = maximum number of iterations before stopping.
)

scipy_bounds = sorted([int(round(b)) for b in result.x])
# Extract the optimised boundaries, round to integers, sort them.

print(f"Scipy optimal boundaries:  {scipy_bounds}")
print(f"DP optimal boundaries:     {optimal_boundaries}")
print(f"\nBoth methods should give similar results (within ~10 FICO points).")
print(f"If they agree → high confidence our answer is correct.")


# ==============================================================================
# STEP 8 — ADD PD COLUMN TO DATAFRAME (FINAL OUTPUT)
# ==============================================================================
# Now we map each borrower's bucket to its PD value.
# This is what Charlie's ML model needs as input — not the raw FICO number,
# but the categorical PD estimate for their FICO bucket.
# ==============================================================================

pd_map = dict(zip(bucket_stats['fico_bucket'].astype(str), bucket_stats['PD']))
# dict(zip(keys, values)) creates a dictionary mapping bucket name → PD.
# Example: {"300–519": 0.35, "520–579": 0.28, ...}
# We use this to look up PD for each borrower.

df['pd_from_fico_bucket'] = df['fico_bucket'].astype(str).map(pd_map)
# .map(pd_map) replaces each bucket label with its PD value.
# Example: "300–519" → 0.35  (35% probability of default)
# This adds a new column 'pd_from_fico_bucket' to our dataframe.

print("\n" + "=" * 60)
print("FINAL OUTPUT — SAMPLE BORROWERS WITH FICO BUCKET AND PD")
print("=" * 60)
output_sample = df[['customer_id', 'fico_score', 'fico_bucket',
                     'pd_from_fico_bucket', 'default']].head(15)
# Select just the columns we want to show.
# .head(15) = first 15 rows.

output_sample['pd_from_fico_bucket'] = output_sample['pd_from_fico_bucket'].apply(
    lambda x: f"{x:.2%}"
)
# Format PD as percentage. 0.2341 → "23.41%"
# .apply(lambda x: ...) applies a function to every value in the column.

print(output_sample.to_string(index=False))


# ==============================================================================
# STEP 9 — FINAL SUMMARY TABLE
# ==============================================================================

print("\n" + "=" * 60)
print("SUMMARY — FICO BUCKETS AND PROBABILITY OF DEFAULT")
print("=" * 60)
print(f"{'Bucket':<12} {'Range':<12} {'Borrowers':>10} {'Defaults':>10} {'PD':>8}")
print("-" * 56)
for _, row in bucket_stats.iterrows():
    print(f"{'Bucket ' + str(_+1):<12} {str(row['fico_bucket']):<12} "
          f"{row['Total']:>10,} {row['Defaults']:>10,} {row['PD']:>7.2%}")
    # :>10, = right-aligned in 10 chars with comma thousands separator.
    # :>7.2% = right-aligned, percentage with 2 decimal places.

print("-" * 56)
print(f"{'TOTAL':<25} {bucket_stats['Total'].sum():>10,} "
      f"{bucket_stats['Defaults'].sum():>10,} "
      f"{bucket_stats['Defaults'].sum()/bucket_stats['Total'].sum():>7.2%}")

print(f"\nTotal log-likelihood (optimal): {results[CHOSEN_BUCKETS]['log_likelihood']:.2f}")
print(f"Method: Dynamic Programming maximising log-likelihood")
print(f"Boundaries: {optimal_boundaries}")

# ==============================================================================
# WHAT YOU JUST LEARNED:
# ==============================================================================
# 1. QUANTIZATION (signal processing link):
#    Mapping continuous values (FICO 300-850) to discrete categories (buckets).
#    Same idea used in audio/image compression — grouping similar values together.
#
# 2. LOG-LIKELIHOOD:
#    How probable is our data given a model? Log makes it computable.
#    Used in logistic regression, clustering, any statistical model.
#    In interviews: "I maximised log-likelihood to find optimal bucket boundaries."
#
# 3. DYNAMIC PROGRAMMING:
#    Break big problem into sub-problems. Solve once, store, reuse.
#    Used everywhere: finance (portfolio optimisation), algorithms (shortest path),
#    bioinformatics (DNA matching).
#    In interviews: "I used DP to efficiently find globally optimal boundaries
#    without exhaustively testing all combinations."
#
# 4. PD (Probability of Default):
#    Core concept in credit risk. Used in EL = PD × LGD × EAD.
#    Here we estimated PD from FICO score buckets using observed default rates.
