# =============================================================================
#  TASK 2 — COMMODITY STORAGE CONTRACT PRICER
#  JP Morgan Quantitative Research — Study Notes
#  Every line explained so you can revise and understand fully.
# =============================================================================
#
#  WHAT THIS PROGRAM DOES:
#  ----------------------------------------
#  A storage contract works like this:
#    → Buy gas on "injection dates" (usually summer, price is low)
#    → Store it in a warehouse and pay a monthly fee
#    → Sell the gas on "withdrawal dates" (usually winter, price is high)
#    → Pay an injection/withdrawal fee each time gas moves in or out
#
#  CONTRACT VALUE = money received from selling
#                 − money paid to buy
#                 − total storage fees
#                 − injection + withdrawal fees
#
#  If the value is POSITIVE  → the trade makes money
#  If the value is NEGATIVE  → the trade loses money
#
# =============================================================================




# =============================================================================
# SECTION 1 — IMPORT TOOLS
# =============================================================================

import pandas as pd
# pandas: reads our CSV and handles dates.
# Already explained in Task 1 — same use here.

import numpy as np
# numpy: fast math on arrays.
# Already explained in Task 1.

import matplotlib.pyplot as plt
# matplotlib: drawing charts.
# Already explained in Task 1.

from scipy.interpolate import CubicSpline
# CubicSpline: smooth curve through all historical data points.
# Used for interpolation (estimating prices on any date within the data).
# Already explained in Task 1.

from scipy.optimize import curve_fit
# curve_fit: finds the best parameters for our seasonal price formula.
# Already explained in Task 1.




# =============================================================================
# SECTION 2 — REBUILD THE PRICE ESTIMATOR (from Task 1)
# =============================================================================
#
# We need the estimate_price() function from Task 1 here.
# This is the function that takes any date and returns a price estimate.
# We paste the full Task 1 code here so this file is self-contained.
# (In real production code, you would import it from a separate module.)
#

# --- Load and prepare data ---

df = pd.read_csv('Nat_Gas (1).csv')
# Opens the CSV file into a DataFrame (a table).

df['Dates'] = pd.to_datetime(df['Dates'], format='%m/%d/%y')
# Converts date text like "10/31/20" into real Python date objects.
# format='%m/%d/%y':
#   %m = month number (10)
#   %d = day number (31)
#   %y = 2-digit year (20 → 2020)

df = df.sort_values('Dates').reset_index(drop=True)
# Sorts rows from oldest to newest date.
# reset_index(drop=True) renumbers rows 0,1,2,3... after sorting.

df['t'] = (df['Dates'].dt.year - 2020) * 12 + df['Dates'].dt.month - 10
# Creates a numeric time variable: "months since October 2020".
# October 2020 = 0, November 2020 = 1, December 2020 = 2, etc.
# This lets us plug dates into mathematical formulas.

# --- Define the seasonal model formula ---

def seasonal_model(t, A, B, C, phi):
    return A + B * t + C * np.sin(2 * np.pi * t / 12 + phi)
# Our price formula: baseline + trend + seasonal wave.
# A = base price, B = monthly trend, C = seasonal swing size, phi = phase shift.
# Full explanation in Task 1 notes.

# --- Fit model parameters to real data ---

t_data     = df['t'].values
# Extracts the t column as a plain numpy array (strips pandas packaging).

price_data = df['Prices'].values
# Extracts the Prices column as a plain numpy array.

params, _  = curve_fit(seasonal_model, t_data, price_data, p0=[10, 0.05, 0.5, 0])
# Finds the best A, B, C, phi values that make the formula match our real data.
# p0 = starting guess for [A, B, C, phi].
# _ discards the second return value (covariance matrix — not needed here).

A, B, C, phi = params
# Unpacks the four best-fit parameters into named variables.

# --- Build the cubic spline for historical dates ---

cs = CubicSpline(t_data, price_data)
# Builds a smooth curve that passes exactly through every real data point.
# Used for interpolating prices on dates within our historical range.

# --- The price estimator function ---

def estimate_price(input_date):
    """
    Takes any date as a string (e.g. "2023-06-15") and returns
    the estimated natural gas price on that date.

    DEFINITION — docstring:
    The text between triple quotes is called a docstring.
    It is a note explaining what the function does.
    Python ignores it when running — it is just documentation for humans.
    """

    date = pd.to_datetime(input_date)
    # Convert the input text to a proper date object.

    t = (date.year - 2020) * 12 + date.month - 10
    # Convert date to our numeric time variable (months since Oct 2020).

    if t < 0:
        raise ValueError(f"Date {input_date} is before our data starts (Oct 2020).")
    # DEFINITION — raise ValueError:
    #   This stops the program and shows an error message if the date is too early.
    #   raise = stop and throw an error.
    #   ValueError = the type of error (the value we gave is not valid).
    #   This is better than returning a nonsense number silently.

    elif t <= t_data[-1]:
        return round(float(cs(t)), 4)
    # Inside historical range → use cubic spline (more accurate).
    # t_data[-1] = last (most recent) value in t_data → September 2024.
    # [-1] in Python always means the LAST item.

    else:
        return round(float(seasonal_model(t, A, B, C, phi)), 4)
    # Beyond historical range → use seasonal model (extrapolation).




# =============================================================================
# SECTION 3 — THE STORAGE CONTRACT PRICER FUNCTION
# =============================================================================
#
# THIS IS THE MAIN NEW FUNCTION FOR TASK 2.
#
# DEFINITION — function parameters vs arguments:
#   Parameters are the variable names in the function definition (the slots).
#   Arguments are the actual values you pass in when calling the function.
#   Example:
#     def greet(name):        ← "name" is a parameter
#         print("Hello", name)
#     greet("Alex")           ← "Alex" is an argument
#

def price_storage_contract(
    injection_dates,
    withdrawal_dates,
    injection_rate,
    max_volume,
    storage_cost_per_month
):
    """
    Prices a natural gas storage contract.

    INPUTS:
    -------
    injection_dates      : list of strings — dates when gas is BOUGHT and stored
                           e.g. ["2024-06-01", "2024-07-01"]

    withdrawal_dates     : list of strings — dates when gas is SOLD from storage
                           e.g. ["2024-12-01", "2025-01-01"]

    injection_rate       : float — how many MMBtu of gas can be injected OR
                           withdrawn per day
                           e.g. 50000 (50,000 MMBtu per day)

    max_volume           : float — maximum total gas the storage can hold (MMBtu)
                           e.g. 3000000 (3 million MMBtu)

    storage_cost_per_month : float — fee paid to storage facility per month
                           e.g. 100000 ($100,000 per month)

    OUTPUT:
    -------
    Returns a dictionary with:
      - 'contract_value'   : overall profit or loss ($)
      - 'total_revenue'    : money received from all sales ($)
      - 'total_buy_cost'   : money spent buying gas ($)
      - 'total_storage_fee': total storage fees paid ($)
      - 'total_inj_cost'   : total injection costs paid ($)
      - 'total_with_cost'  : total withdrawal costs paid ($)
      - 'breakdown'        : detailed list of every transaction

    DEFINITION — dictionary:
    A dictionary (dict) stores data as key-value pairs.
    Like a real dictionary: word → definition.
    In Python: {'name': 'Alex', 'age': 30}
    Access values with: result['name'] → 'Alex'
    """

    # -------------------------------------------------------------------------
    # STEP 1: Validate inputs
    # -------------------------------------------------------------------------
    # Before doing any calculations, check the inputs make sense.
    # This prevents confusing errors later.

    if len(injection_dates) == 0 or len(withdrawal_dates) == 0:
        raise ValueError("Must provide at least one injection date and one withdrawal date.")
    # len() counts how many items are in a list.
    # If either list is empty, raise an error immediately.

    # -------------------------------------------------------------------------
    # STEP 2: Convert date strings to datetime objects
    # -------------------------------------------------------------------------

    inj_dates  = [pd.to_datetime(d) for d in injection_dates]
    # List comprehension: for every date string d in injection_dates,
    # convert it to a datetime object.
    # Result: a list of datetime objects.

    with_dates = [pd.to_datetime(d) for d in withdrawal_dates]
    # Same for withdrawal dates.

    all_inj_before_with = all(i < w for i in inj_dates for w in with_dates)
    # DEFINITION — all():
    #   Returns True if EVERY item in the list is True. False if any is False.
    #
    # DEFINITION — generator expression:
    #   (i < w for i in inj_dates for w in with_dates)
    #   This checks every combination of injection date and withdrawal date.
    #   Every injection date must come BEFORE every withdrawal date.
    #   Why? You must store gas before you can withdraw it!
    #
    # NOTE: This is a simple check. In a full production system, you would
    # do a more nuanced check allowing some overlap.

    if not all_inj_before_with:
        raise ValueError("All injection dates must be before all withdrawal dates.")
    # "not" flips True to False and vice versa.
    # If the check FAILED (not all before), raise an error.

    # -------------------------------------------------------------------------
    # STEP 3: Calculate gas volume per injection/withdrawal
    # -------------------------------------------------------------------------
    #
    # IMPORTANT CONCEPT — injection_rate vs volume:
    #
    # injection_rate = how many MMBtu of gas can flow in or out PER DAY.
    # But we have multiple injection dates spread across months.
    # So the total volume injected per "injection event" depends on how many
    # days that injection happens over.
    #
    # For simplicity: each injection date represents one month of continuous
    # injection at the injection_rate.
    # Volume per injection = injection_rate × 30 days
    # But we cap it at max_volume / number_of_injections so we don't overfill.
    #

    n_injections  = len(injection_dates)
    # len() = counts items in the list.
    # n_injections = number of times we inject (buy gas).

    n_withdrawals = len(withdrawal_dates)
    # n_withdrawals = number of times we withdraw (sell gas).

    # Volume of gas per injection event (capped so we don't exceed max_volume)
    volume_per_injection = min(injection_rate * 30, max_volume / n_injections)
    # injection_rate * 30 = how much gas flows in over 30 days (one month)
    #
    # max_volume / n_injections = maximum allowable per injection
    # (if we have 2 injections and max volume is 3,000,000,
    #  each injection can be at most 1,500,000 MMBtu)
    #
    # min(a, b) = takes the SMALLER of two values.
    # This prevents us from overfilling the storage.
    #
    # DEFINITION — min() and max():
    #   min(a, b) returns the smaller value.
    #   max(a, b) returns the larger value.
    #   min(5, 10) → 5
    #   max(5, 10) → 10

    total_volume_injected = volume_per_injection * n_injections
    # Total gas stored = volume per injection × number of injections.

    volume_per_withdrawal = total_volume_injected / n_withdrawals
    # We split the total stored gas equally across all withdrawal events.
    # Each withdrawal takes out the same amount.

    # -------------------------------------------------------------------------
    # STEP 4: Calculate the injection cost rate
    # -------------------------------------------------------------------------
    #
    # The injection/withdrawal cost is typically charged per MMBtu moved.
    # Industry convention: roughly $0.0005 per MMBtu (0.05 cents per MMBtu).
    # This is a very small cost per unit but adds up with large volumes.
    #
    # In a real system, this would be a parameter. Here we set a default.
    #

    inj_withdrawal_cost_per_mmbtu = 0.0005
    # Cost to inject OR withdraw gas: $0.0005 per MMBtu.
    # DEFINITION — per MMBtu:
    #   MMBtu = Million British Thermal Units.
    #   The standard unit for measuring natural gas volume/energy.
    #   1 MMBtu ≈ enough gas to heat a home for one day in winter.

    # -------------------------------------------------------------------------
    # STEP 5: Calculate storage duration and storage fees
    # -------------------------------------------------------------------------
    #
    # How long is the gas in storage?
    # From the FIRST injection date to the LAST withdrawal date.
    # We count the number of months in that span and multiply by the monthly fee.
    #

    first_injection  = min(inj_dates)
    # min() on a list of dates returns the EARLIEST date.
    # This is when gas first enters storage.

    last_withdrawal  = max(with_dates)
    # max() on a list of dates returns the LATEST date.
    # This is when the last gas leaves storage.

    storage_duration_days = (last_withdrawal - first_injection).days
    # Subtract two datetime objects → you get a timedelta (a duration).
    # .days extracts just the number of days from that timedelta.
    #
    # DEFINITION — timedelta:
    #   A Python object representing a duration of time (a difference between dates).
    #   Example: (2024-12-01) − (2024-06-01) = 183 days
    #   pd.to_datetime("2024-12-01") - pd.to_datetime("2024-06-01") → Timedelta('183 days')

    storage_duration_months = storage_duration_days / 30
    # Convert days to months (approximate: 1 month = 30 days).
    # This is standard practice for contract pricing.

    total_storage_fee = storage_cost_per_month * storage_duration_months
    # Total storage fee = monthly fee × number of months stored.
    # Example: $100,000/month × 6 months = $600,000

    # -------------------------------------------------------------------------
    # STEP 6: Calculate all cash flows
    # -------------------------------------------------------------------------
    #
    # DEFINITION — cash flow:
    #   In finance, a cash flow is any movement of money.
    #   Positive cash flow = money coming IN to you (e.g. selling gas).
    #   Negative cash flow = money going OUT from you (e.g. buying gas, paying fees).
    #

    total_buy_cost   = 0.0
    # Running total of money spent buying gas. Starts at zero.
    # DEFINITION — float (0.0):
    #   We initialise as 0.0 (a float, not 0 integer) because we will add
    #   decimal prices to it. Python handles floats more naturally for money.

    total_revenue    = 0.0
    # Running total of money received from selling gas.

    total_inj_cost   = 0.0
    # Running total of injection costs paid.

    total_with_cost  = 0.0
    # Running total of withdrawal costs paid.

    breakdown        = []
    # An empty list that will collect a record of every transaction.
    # We will append (add) a dictionary to this list for each event.

    # --- Process each injection (buying and storing gas) ---

    for date in injection_dates:
    # A for loop: "date" takes each value in injection_dates one at a time.
    # First iteration: date = first injection date
    # Second iteration: date = second injection date
    # ...and so on.

        price = estimate_price(date)
        # Get the estimated gas price on this injection date.
        # This calls our Task 1 function: spline for historical, model for future.

        buy_cost = price * volume_per_injection
        # Cost of buying gas = price per MMBtu × number of MMBtu purchased.
        # DEFINITION — cost = price × quantity. This is the most basic formula
        # in all of commodity trading.

        inj_cost = inj_withdrawal_cost_per_mmbtu * volume_per_injection
        # Injection fee = cost per MMBtu × number of MMBtu injected.

        total_buy_cost += buy_cost
        # += means "add to the running total".
        # total_buy_cost = total_buy_cost + buy_cost
        # This is shorthand Python. Very commonly used in loops.

        total_inj_cost += inj_cost
        # Same pattern: add this injection's cost to the running total.

        breakdown.append({
            'event'    : 'INJECTION',
            'date'     : date,
            'price'    : round(price, 4),
            'volume'   : round(volume_per_injection, 2),
            'buy_cost' : round(buy_cost, 2),
            'inj_cost' : round(inj_cost, 2),
            'cash_flow': round(-(buy_cost + inj_cost), 2)
        })
        # .append() adds a new item to the end of a list.
        # We add a DICTIONARY describing this injection event.
        # 'cash_flow' is negative because we are PAYING money (outflow).
        # The minus sign (-) makes it negative.

    # --- Process each withdrawal (selling gas) ---

    for date in withdrawal_dates:
    # Same loop structure, but now for withdrawal dates.

        price = estimate_price(date)
        # Price on the withdrawal date. Usually higher than injection price!

        revenue = price * volume_per_withdrawal
        # Revenue = price per MMBtu × number of MMBtu sold.

        with_cost = inj_withdrawal_cost_per_mmbtu * volume_per_withdrawal
        # Withdrawal fee: same rate as injection, applied to volume withdrawn.

        total_revenue   += revenue
        # Add this sale's revenue to the running total.

        total_with_cost += with_cost
        # Add this withdrawal's cost to the running total.

        breakdown.append({
            'event'    : 'WITHDRAWAL',
            'date'     : date,
            'price'    : round(price, 4),
            'volume'   : round(volume_per_withdrawal, 2),
            'revenue'  : round(revenue, 2),
            'with_cost': round(with_cost, 2),
            'cash_flow': round(revenue - with_cost, 2)
        })
        # Cash flow is POSITIVE (money coming in) minus withdrawal cost.

    breakdown.append({
        'event'          : 'STORAGE FEES',
        'duration_months': round(storage_duration_months, 2),
        'monthly_fee'    : storage_cost_per_month,
        'cash_flow'      : round(-total_storage_fee, 2)
    })
    # Add storage fees as the final item in the breakdown.
    # It's negative because it's an outflow (we pay it).

    # -------------------------------------------------------------------------
    # STEP 7: Calculate the final contract value
    # -------------------------------------------------------------------------

    contract_value = total_revenue - total_buy_cost - total_storage_fee - total_inj_cost - total_with_cost
    # THE CORE FORMULA.
    # Revenue from selling gas
    # MINUS cost of buying gas
    # MINUS total storage fees paid
    # MINUS injection fees
    # MINUS withdrawal fees
    # = profit (positive) or loss (negative)

    # -------------------------------------------------------------------------
    # STEP 8: Return all results
    # -------------------------------------------------------------------------

    return {
        'contract_value'    : round(contract_value, 2),
        'total_revenue'     : round(total_revenue, 2),
        'total_buy_cost'    : round(total_buy_cost, 2),
        'total_storage_fee' : round(total_storage_fee, 2),
        'total_inj_cost'    : round(total_inj_cost, 2),
        'total_with_cost'   : round(total_with_cost, 2),
        'volume_stored_mmbtu': round(total_volume_injected, 2),
        'storage_months'    : round(storage_duration_months, 2),
        'breakdown'         : breakdown
    }
    # DEFINITION — return:
    #   Exits the function and hands back a value to whoever called it.
    #   Here we return a dictionary with all the results.
    #   The caller can then access individual values like:
    #   result = price_storage_contract(...)
    #   result['contract_value'] → the profit/loss number




# =============================================================================
# SECTION 4 — HELPER: PRINT RESULTS CLEARLY
# =============================================================================

def print_results(result, label=""):
    """
    Takes the dictionary returned by price_storage_contract()
    and prints it in a clean, readable format.
    """

    print(f"\n{'='*60}")
    # f-string with {'='*60}: repeat the = character 60 times.
    # Creates a divider line like: ============================================================

    print(f"  CONTRACT: {label}")
    print(f"{'='*60}")

    print(f"\n  Volume stored:       {result['volume_stored_mmbtu']:>15,.0f} MMBtu")
    # FORMATTING EXPLAINED:
    # :>15   = right-align in a field 15 characters wide (padding with spaces)
    # ,      = add comma separators every 3 digits (e.g. 1,500,000)
    # .0f    = round to 0 decimal places (whole number)
    # Result looks like: "    1,500,000 MMBtu"

    print(f"  Storage duration:    {result['storage_months']:>15.1f} months")
    # .1f = 1 decimal place

    print(f"\n  Revenue (sales):  ${result['total_revenue']:>15,.2f}")
    print(f"  Buy cost:        -${result['total_buy_cost']:>15,.2f}")
    print(f"  Storage fees:    -${result['total_storage_fee']:>15,.2f}")
    print(f"  Injection costs: -${result['total_inj_cost']:>15,.2f}")
    print(f"  Withdrawal costs:-${result['total_with_cost']:>15,.2f}")
    print(f"  {'-'*45}")
    print(f"  CONTRACT VALUE:   ${result['contract_value']:>15,.2f}")
    # All formatted the same way — right-aligned, comma-separated, 2 decimal places.

    if result['contract_value'] > 0:
        print(f"\n  ✓ PROFITABLE TRADE")
    else:
        print(f"\n  ✗ LOSS-MAKING TRADE")
    # Simple if/else: tell the user whether this is a good trade or not.

    print(f"\n  --- Transaction Breakdown ---")
    for item in result['breakdown']:
    # Loop through every transaction in the breakdown list.

        if item['event'] == 'INJECTION':
            print(f"  [{item['date']}] BUY  {item['volume']:>12,.0f} MMBtu @ ${item['price']:.2f}  →  Cash flow: -${item['buy_cost']:,.2f}")
        elif item['event'] == 'WITHDRAWAL':
            print(f"  [{item['date']}] SELL {item['volume']:>12,.0f} MMBtu @ ${item['price']:.2f}  →  Cash flow: +${item['revenue']:,.2f}")
        elif item['event'] == 'STORAGE FEES':
            print(f"  [STORAGE]         {item['duration_months']:.1f} months × ${item['monthly_fee']:,}/month  →  Cash flow: -${abs(item['cash_flow']):,.2f}")
            # abs() = absolute value (removes negative sign for display).
    print(f"{'='*60}")




# =============================================================================
# SECTION 5 — TEST THE PRICER WITH SAMPLE CONTRACTS
# =============================================================================
#
# Now we test with three realistic scenarios to verify the model works.
#

print("\n" + "="*60)
print("  NATURAL GAS STORAGE CONTRACT PRICER — TEST RESULTS")
print("="*60)

# ─────────────────────────────────────────────────────────────
# TEST 1: Simple single injection, single withdrawal
# ─────────────────────────────────────────────────────────────
# Scenario: Buy gas in June (summer low), sell in December (winter high).
# This is the classic seasonal trade.

result1 = price_storage_contract(
    injection_dates          = ["2024-06-01"],
    withdrawal_dates         = ["2024-12-01"],
    injection_rate           = 50000,
    max_volume               = 3_000_000,
    storage_cost_per_month   = 100_000
)
# DEFINITION — underscore in numbers:
#   Python allows _ in numbers for readability.
#   3_000_000 means 3,000,000 (three million).
#   100_000 means 100,000 (one hundred thousand).
#   The underscores are ignored by Python — they are just visual separators.

print_results(result1, "Test 1: Single injection June → Withdrawal December 2024")


# ─────────────────────────────────────────────────────────────
# TEST 2: Multiple injections and withdrawals
# ─────────────────────────────────────────────────────────────
# Scenario: inject in June AND July, withdraw in December AND January.
# This spreads the trade across more months.

result2 = price_storage_contract(
    injection_dates          = ["2024-06-01", "2024-07-01"],
    withdrawal_dates         = ["2024-12-01", "2025-01-15"],
    injection_rate           = 50000,
    max_volume               = 3_000_000,
    storage_cost_per_month   = 100_000
)

print_results(result2, "Test 2: Two injections (Jun+Jul) → Two withdrawals (Dec+Jan)")


# ─────────────────────────────────────────────────────────────
# TEST 3: Unprofitable trade (long storage, high fees)
# ─────────────────────────────────────────────────────────────
# Scenario: inject in spring, withdraw just two months later in summer.
# The price difference between April and June is small, but fees still apply.
# This should show a LOSS — confirming the pricer correctly identifies bad trades.

result3 = price_storage_contract(
    injection_dates          = ["2024-04-01"],
    withdrawal_dates         = ["2024-06-01"],
    injection_rate           = 20000,
    max_volume               = 1_000_000,
    storage_cost_per_month   = 200_000
)

print_results(result3, "Test 3: Short storage (Apr→Jun) with high fees — expect LOSS")


# ─────────────────────────────────────────────────────────────
# TEST 4: Future contract (extrapolation used for pricing)
# ─────────────────────────────────────────────────────────────
# Scenario: buy in summer 2025, sell in winter 2025/26.
# These dates are BEYOND our historical data, so estimate_price()
# will use the seasonal model (extrapolation).

result4 = price_storage_contract(
    injection_dates          = ["2025-06-01", "2025-07-01"],
    withdrawal_dates         = ["2026-01-01", "2026-02-01"],
    injection_rate           = 80000,
    max_volume               = 5_000_000,
    storage_cost_per_month   = 150_000
)

print_results(result4, "Test 4: Future contract (2025→2026) — uses price extrapolation")




# =============================================================================
# SECTION 6 — VISUALISE: PRICE CURVE + CONTRACT DATES
# =============================================================================
#
# Draw a chart showing:
#   - The historical + forecast price curve (from Task 1)
#   - Vertical lines marking where the injection and withdrawal dates fall
#   - This lets you visually verify the trade makes sense
#

fig, ax = plt.subplots(figsize=(14, 6))
# plt.subplots() creates a figure AND an axes object at the same time.
# fig = the whole figure (the window/canvas)
# ax  = the plot area where data is drawn
# figsize=(14, 6) = 14 inches wide, 6 inches tall
#
# DEFINITION — axes (ax):
#   The actual plot area. You call ax.plot(), ax.scatter() etc.
#   This is more professional than calling plt.plot() directly,
#   because it gives you more control over multiple subplots.

# Draw actual data points
ax.scatter(df['Dates'], df['Prices'], color='black', zorder=5, s=25, label='Actual monthly prices')
# s=25 = size of each dot (smaller than default for a cleaner look).

# Draw the spline curve through historical data
t_fine     = np.linspace(0, t_data[-1], 500)
dates_fine = [pd.Timestamp('2020-10-01') + pd.DateOffset(months=int(t)) for t in t_fine]
ax.plot(dates_fine, cs(t_fine), color='royalblue', linewidth=1.5, label='Spline (historical)')

# Draw the forecast curve
t_future     = np.linspace(t_data[-1], t_data[-1] + 18, 300)
dates_future = [pd.Timestamp('2020-10-01') + pd.DateOffset(months=int(t)) for t in t_future]
ax.plot(dates_future, seasonal_model(t_future, A, B, C, phi), color='tomato', linewidth=1.5, linestyle='--', label='Forecast (model)')

# Mark injection and withdrawal dates for Test 2
test2_injections   = ["2024-06-01", "2024-07-01"]
test2_withdrawals  = ["2024-12-01", "2025-01-15"]

for d in test2_injections:
    ax.axvline(x=pd.to_datetime(d), color='steelblue', linestyle=':', linewidth=1.5, alpha=0.8)
# ax.axvline() draws a VERTICAL LINE at a given x position.
# This marks where each injection happens on the time axis.
# color='steelblue' = blue for buying (injection)
# linestyle=':' = dotted line style
# alpha=0.8 = 80% opaque (slightly transparent)

ax.axvline(x=pd.to_datetime(test2_injections[0]), color='steelblue', linestyle=':', linewidth=1.5,
           alpha=0.8, label='Injection dates (Test 2)')
# We add the label only once (on the first injection line) to avoid
# duplicate legend entries.

for d in test2_withdrawals:
    ax.axvline(x=pd.to_datetime(d), color='seagreen', linestyle=':', linewidth=1.5, alpha=0.8)
ax.axvline(x=pd.to_datetime(test2_withdrawals[0]), color='seagreen', linestyle=':',
           linewidth=1.5, alpha=0.8, label='Withdrawal dates (Test 2)')

ax.set_title('Natural Gas Prices + Storage Contract Dates (Test 2)', fontsize=13)
ax.set_xlabel('Date')
ax.set_ylabel('Price ($/MMBtu)')
ax.legend(loc='upper left')
# loc='upper left' = places the legend in the top-left corner of the chart.

ax.grid(True, alpha=0.3)
# alpha=0.3 = 30% opaque gridlines (very faint, unobtrusive).

plt.tight_layout()
plt.savefig('storage_contract_chart.png', dpi=150)
plt.show()

print("\n Chart saved as storage_contract_chart.png")




# =============================================================================
# SECTION 7 — KEY DEFINITIONS SUMMARY (revision card)
# =============================================================================
#
#   Cash flow         — any movement of money (in or out).
#                       Positive = money received. Negative = money paid.
#
#   Injection date    — when gas is BOUGHT and put into storage.
#
#   Withdrawal date   — when gas is TAKEN OUT of storage and SOLD.
#
#   Injection rate    — maximum MMBtu of gas that can flow in/out per day.
#
#   Max volume        — total capacity of the storage facility (MMBtu).
#
#   Storage fee       — monthly rent paid to the storage facility owner.
#
#   Inj/with cost     — fee per MMBtu for the physical act of injecting or
#                       withdrawing gas (pump/compressor operating costs).
#
#   MMBtu             — Million British Thermal Units. Standard gas energy unit.
#
#   Contract value    — overall profit or loss from the entire trade.
#                       = revenue − buy cost − storage fees − inj/with costs
#
#   Timedelta         — a Python object representing a duration (e.g. 183 days).
#                       Created by subtracting two datetime objects.
#
#   append()          — adds a new item to the END of a list.
#
#   +=                — shorthand for: variable = variable + value.
#                       total += x  is the same as  total = total + x
#
#   abs()             — absolute value. Removes negative sign.
#                       abs(-500) → 500
#
#   min() / max()     — return smallest / largest value from a set of inputs.
#
#   Dictionary (dict) — stores data as key: value pairs.
#                       d = {'price': 10.5, 'volume': 50000}
#                       d['price'] → 10.5
#
#   Docstring         — text between triple quotes inside a function.
#                       Explains what the function does. For humans, not Python.
#
#   raise ValueError  — stops the program and shows an error message.
#                       Used when inputs are invalid or impossible.
#
#   Unprofitable trade — contract value is negative: you pay more in costs
#                        than you earn from selling. The model correctly
#                        identifies and reports these.
#
# =============================================================================