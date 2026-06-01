# =============================================================================
#  NATURAL GAS PRICE ESTIMATOR
#  JP Morgan Quantitative Research — Study Notes
#  Every single line is explained so you never get lost coming back to this.
# =============================================================================
#
#  WHAT THIS PROGRAM DOES (plain English):
#  ----------------------------------------
#  We have monthly natural gas prices from October 2020 to September 2024.
#  We want to answer: "What was (or will be) the price on ANY date?"
#
#  To do that, we:
#  1. Load the data from the CSV file
#  2. Convert dates into numbers (so we can do math with them)
#  3. Fit a mathematical model to the data
#     (the model captures the slow rise in prices + the winter/summer wave)
#  4. Build a function: you give it a date, it gives back a price
#  5. Draw a chart showing real data + the forecast
#
# =============================================================================




# =============================================================================
# SECTION 1 — IMPORT TOOLS (LIBRARIES)
# =============================================================================
#
# DEFINITION — Library:
#   A library is a collection of pre-written code that someone else built.
#   Instead of writing everything from scratch, you "import" their work.
#   Think of it like borrowing a specialised calculator instead of
#   building one yourself.
#

import pandas as pd
# ↑ WHAT IS pandas?
#   pandas is Python's data table library.
#   It lets you open CSV files and work with them like a spreadsheet.
#   "pd" is a short nickname (called an "alias") so we don't have to
#   type "pandas" every single time we use it.
#
# DEFINITION — DataFrame (df):
#   The main object in pandas. Think of it as a table with rows and columns,
#   exactly like an Excel spreadsheet. We always store it in a variable
#   called "df" by convention (short for DataFrame).

import numpy as np
# ↑ WHAT IS numpy?
#   numpy is Python's mathematics library.
#   It is extremely fast at doing math on large lists of numbers.
#   Normal Python lists are slow for math. numpy arrays are very fast.
#   "np" is its short nickname.
#
# DEFINITION — numpy array:
#   A list of numbers that numpy can do math on very quickly.
#   Example: np.array([1, 2, 3]) + 10 gives [11, 12, 13] instantly.

import matplotlib.pyplot as plt
# ↑ WHAT IS matplotlib?
#   matplotlib is Python's chart-drawing library.
#   It creates line charts, scatter plots, bar charts, etc.
#   "plt" is its short nickname.
#
# DEFINITION — pyplot:
#   The specific sub-module of matplotlib we use.
#   It gives us commands like plt.plot(), plt.scatter(), plt.show().

from scipy.interpolate import CubicSpline
# ↑ WHAT IS scipy?
#   scipy (pronounced "sigh-pie") is a library of advanced scientific tools.
#   It is built on top of numpy.
#
# WHAT IS CubicSpline?
#   A tool that draws a SMOOTH CURVE passing EXACTLY through every data point.
#   Imagine putting dots on paper, then drawing a smooth flexible line
#   that touches every single dot — that is a cubic spline.
#   We use it for INTERPOLATION (estimating prices between known dates).
#
# DEFINITION — Interpolation:
#   Filling in gaps BETWEEN known data points.
#   Example: You know the price on Jan 31 and Feb 28.
#   Interpolation estimates the price on Feb 15.
#
# WHY "from scipy.interpolate import"?
#   scipy has many tools inside it. We only need CubicSpline.
#   "from X import Y" means: go into X, take out just Y.
#   This keeps things tidy — we don't load tools we don't need.

from scipy.optimize import curve_fit
# ↑ WHAT IS curve_fit?
#   A tool that finds the BEST MATHEMATICAL PARAMETERS to fit a formula
#   to real data. You give it your formula and your data, and it
#   figures out the best numbers to plug into the formula.
#
# DEFINITION — Curve fitting:
#   Imagine you have dots scattered on a graph.
#   Curve fitting finds the mathematical formula whose curve passes
#   as close to all those dots as possible.
#   It does this by minimising the total error (the gap between
#   the formula's prediction and the real value).
#
# DEFINITION — Least squares optimisation:
#   The method curve_fit uses. It squares each error (gap), adds them all
#   up, and finds the parameters that make this total as small as possible.
#   Squaring errors means big errors are penalised more than small ones.




# =============================================================================
# SECTION 2 — LOAD AND CLEAN THE DATA
# =============================================================================

df = pd.read_csv('Nat_Gas.csv')
# ↑ pd.read_csv('filename') opens a CSV file and turns it into a DataFrame.
#
# DEFINITION — CSV (Comma-Separated Values):
#   A plain text file where each row is a line, and each column is
#   separated by a comma. Example:
#   Dates,Prices
#   10/31/20,10.10
#   11/30/20,10.30
#
# We store the result in "df" (our DataFrame / table).
# After this line, df has two columns: "Dates" and "Prices".

df['Dates'] = pd.to_datetime(df['Dates'], format='%m/%d/%y')
# ↑ This line converts the text in the Dates column into real date objects.
#
# WHY DO WE NEED THIS?
#   Right now "10/31/20" is just a string of text to Python.
#   Python can't sort it, calculate time differences, or plot it properly.
#   pd.to_datetime() turns it into a proper date object Python understands.
#
# WHAT IS format='%m/%d/%y'?
#   It tells Python exactly how to read the date text:
#   %m = the month part        (10 = October)
#   %d = the day part          (31 = 31st)
#   %y = 2-digit year part     (20 = 2020)
#   The "/" between them matches the "/" in "10/31/20"
#   If you got the format wrong, Python would throw an error.
#
# df['Dates'] = ...
#   This means: replace the entire Dates column with the newly converted dates.

df = df.sort_values('Dates').reset_index(drop=True)
# ↑ TWO THINGS HAPPENING HERE, joined together:
#
# PART 1 — .sort_values('Dates'):
#   Sorts all rows from oldest date to newest date (ascending order).
#   RULE: Always sort time series data oldest-to-newest.
#   If data is out of order, the cubic spline and chart will behave wrongly.
#
# PART 2 — .reset_index(drop=True):
#   After sorting, row numbers might be mixed up (e.g. row 5 before row 2).
#   reset_index() renumbers rows back to 0, 1, 2, 3, 4... in order.
#   drop=True means: discard the old row numbers. Don't save them as a column.
#
# DEFINITION — Index (in pandas):
#   The row number label on the left side of a DataFrame.
#   Like row numbers in Excel (1, 2, 3...) but starting from 0 in Python.




# =============================================================================
# SECTION 3 — CONVERT DATES INTO NUMBERS
# =============================================================================
#
# WHY DO WE NEED TO CONVERT DATES TO NUMBERS?
#   Mathematical formulas (like our seasonal model) work with numbers, not dates.
#   You cannot plug "October 31, 2020" into a sine function.
#   So we convert every date to "how many months since October 2020?"
#   October 2020 → t = 0   (our starting point)
#   November 2020 → t = 1
#   December 2020 → t = 2
#   January 2021  → t = 3
#   ...and so on.
#

df['t'] = (df['Dates'].dt.year - 2020) * 12 + df['Dates'].dt.month - 10
# ↑ This creates a NEW column called 't' in our DataFrame.
#
# LET'S BREAK DOWN THE FORMULA STEP BY STEP:
#
# df['Dates'].dt.year
#   .dt is the "datetime accessor" — it lets you extract parts of a date.
#   .year extracts just the year number (e.g. 2021).
#
# - 2020
#   Subtract 2020 to get years-since-our-start.
#   2020 - 2020 = 0
#   2021 - 2020 = 1
#   2022 - 2020 = 2
#
# * 12
#   Multiply by 12 to convert years into months.
#   0 years = 0 months
#   1 year  = 12 months
#   2 years = 24 months
#
# + df['Dates'].dt.month
#   Add the month number (1 = Jan, 2 = Feb, ..., 10 = Oct, 11 = Nov, 12 = Dec).
#
# - 10
#   Subtract 10 because our data STARTS in October (month 10).
#   This makes October 2020 = t = 0 (our zero point).
#
# WORKED EXAMPLE — June 2021:
#   = (2021 - 2020) * 12 + 6 - 10
#   = (1) * 12 + 6 - 10
#   = 12 + 6 - 10
#   = 8
#   So June 2021 is t = 8 (8 months after our starting point).
#
# WORKED EXAMPLE — October 2020 (first data point):
#   = (2020 - 2020) * 12 + 10 - 10
#   = 0 * 12 + 10 - 10
#   = 0
#   So October 2020 = t = 0. ✓




# =============================================================================
# SECTION 4 — DEFINE THE SEASONAL PRICE MODEL (THE FORMULA)
# =============================================================================
#
# BACKGROUND — WHY DO WE NEED A FORMULA?
#   Natural gas prices have TWO visible patterns:
#
#   PATTERN 1 — TREND: Prices slowly rise year over year (inflation, demand growth).
#               This is a straight sloping line on a chart.
#
#   PATTERN 2 — SEASONALITY: Prices spike in winter (heating demand) and
#               dip in summer. This repeats every 12 months.
#               This looks like a wave on a chart.
#
#   Our formula combines BOTH patterns:
#   price = TREND + SEASONAL WAVE
#         = (A + B×t) + (C × sine wave)
#
# DEFINITION — Sine wave:
#   A smooth, repeating wave shape. Like a roller coaster that goes up,
#   peaks, comes down, troughs, and repeats perfectly.
#   In Python: np.sin() creates a sine wave.
#   One full cycle of a sine wave = 2π (about 6.28) in radians.
#   We use this because a year has 12 months → one full seasonal cycle.
#

def seasonal_model(t, A, B, C, phi):
# ↑ "def" means: define a new function.
#   A function is a reusable block of code you can call by name.
#   Name: "seasonal_model"
#   Inputs (parameters): t, A, B, C, phi
#
# WHAT ARE A, B, C, phi?
#   These are the 4 "unknowns" that curve_fit will figure out for us.
#
#   A = Base price level
#       The starting price before any trend or seasonal effects.
#       Units: dollars per MMBtu
#
#   B = Trend slope
#       How many dollars the price rises per month on average.
#       A positive B means prices rise over time.
#       A negative B would mean prices fall over time.
#
#   C = Seasonal amplitude
#       How BIG the winter/summer price swings are.
#       A larger C means prices jump more in winter vs summer.
#       Units: dollars
#
#   phi = Phase shift (pronounced "fee" — Greek letter φ)
#       Slides the sine wave left or right so the peak lines up
#       with the right month (winter = high, summer = low).
#       Units: radians (a unit for measuring angles)
#
    return A + B * t + C * np.sin(2 * np.pi * t / 12 + phi)
#   ↑ This is the actual formula. Let's decode it piece by piece:
#
#   A
#   → The base price. Just a flat number, like $10.
#
#   + B * t
#   → The trend. As t increases (months pass), B*t gets larger.
#   → If B = 0.05, then every month the price rises by $0.05.
#
#   + C * np.sin(2 * np.pi * t / 12 + phi)
#   → The seasonal wave. Let's decode the inside of sin():
#
#   2 * np.pi
#   → np.pi = 3.14159... (the mathematical constant π)
#   → 2 * π = one full cycle of a sine wave (6.28 radians)
#
#   * t / 12
#   → Divide by 12 so one full cycle takes 12 months (one year).
#   → Without /12, the wave would cycle way too fast.
#
#   + phi
#   → Shifts the wave sideways.
#   → Without phi, the peak might land in the wrong month.
#   → With the right phi, the peak lands in January (coldest month).
#
#   C * sin(...)
#   → Multiply the wave by C to control its height.
#   → If C = 0.5, prices swing ±$0.50 above and below the trend.




# =============================================================================
# SECTION 5 — FIT THE MODEL TO REAL DATA
# =============================================================================
#
# NOW WE NEED TO FIND THE BEST VALUES OF A, B, C, phi.
# curve_fit() does this automatically by trying thousands of combinations
# and finding the one that matches our real data most closely.
#

t_data = df['t'].values
# ↑ df['t'] = the 't' column from our DataFrame (a pandas Series).
# .values = strips off the pandas wrapper, leaving a plain numpy array.
# WHY? curve_fit expects plain numpy arrays, not pandas Series.
# Think of it like taking food out of its packaging before eating.
# After this line, t_data = [0, 1, 2, 3, 4, ...] (months since Oct 2020)

price_data = df['Prices'].values
# ↑ Same idea — extract the Prices column as a plain numpy array.
# After this line, price_data = [10.1, 10.3, 11.0, ...] (actual prices)

params, _ = curve_fit(seasonal_model, t_data, price_data, p0=[10, 0.05, 0.5, 0])
# ↑ THIS IS THE MOST IMPORTANT LINE IN THE PROGRAM.
#   curve_fit() finds the best A, B, C, phi for our formula.
#
# HOW DOES curve_fit WORK?
#   Step 1: Start with our initial guess (p0).
#   Step 2: Plug those values into seasonal_model for every t in t_data.
#   Step 3: Compare the formula's output to the real price_data.
#   Step 4: Calculate the total error (difference between predicted and real).
#   Step 5: Slightly adjust A, B, C, phi to reduce the error.
#   Step 6: Repeat steps 2-5 thousands of times.
#   Step 7: When the error stops getting smaller, stop. Return the best params.
#   This process is called "nonlinear least squares optimisation".
#
# THE INPUTS TO curve_fit:
#   seasonal_model = the formula we want to fit
#   t_data         = the x-values (time in months)
#   price_data     = the y-values (real prices)
#   p0=[10, 0.05, 0.5, 0] = starting guess for [A, B, C, phi]
#
# WHY DO WE NEED p0 (initial guess)?
#   curve_fit uses a search algorithm that starts from your guess
#   and walks toward the best answer. A reasonable starting point
#   helps it find the right answer quickly without getting lost.
#   Our guess: A≈10 (prices are around $10), B≈0.05 (slow rise),
#              C≈0.5 (moderate seasonal swing), phi≈0 (rough start)
#
# WHAT DOES curve_fit RETURN?
#   It returns TWO things (as a tuple):
#   1. params — the best values of [A, B, C, phi] it found
#   2. covariance matrix — a measure of how certain it is (we don't need this)
#
# params, _ = ...
#   This is called UNPACKING a tuple.
#   params gets the first returned value (the best parameters).
#   _ gets the second returned value (covariance matrix).
#   _ is a convention meaning "I'm ignoring this value."

A, B, C, phi = params
# ↑ UNPACKING the params array into four named variables.
#   If curve_fit found params = [10.24, 0.047, 0.83, 1.18], then:
#   A   = 10.24  (base price = ~$10.24)
#   B   = 0.047  (price rises ~$0.047 per month = ~$0.56 per year)
#   C   = 0.83   (seasonal swing = ±$0.83)
#   phi = 1.18   (phase shift to align peak with winter months)
#
# WHY NAME THEM SEPARATELY?
#   So we can use A, B, C, phi individually later in the code,
#   rather than having to write params[0], params[1], etc.

# Print the model results so you can see what curve_fit found
print("\n========== MODEL RESULTS ==========")
print(f"Base Price (A):            ${A:.4f}")
# ↑ f"..." is called an f-string (formatted string).
#   Anything inside {} is a variable whose value gets inserted.
#   A:.4f means: show A rounded to 4 decimal places.
#   The $ sign is just text we're adding for readability.

print(f"Trend (B):                 ${B:.4f} per month")
# ↑ How many dollars the price changes per month on average.

print(f"Seasonal Amplitude (C):    ${C:.4f}")
# ↑ How big the winter/summer price swings are.

print(f"Phase Shift (Phi):         {phi:.4f} radians")
# ↑ The sideways shift of the sine wave (in radians).

# Print a preview of the cleaned data
print("\n========== DATA PREVIEW (first 5 rows) ==========")
print(df.head())
# ↑ .head() shows the first 5 rows of the DataFrame.
#   Useful for checking the data looks right before proceeding.

print(f"\nTotal rows: {df.shape[0]}  |  Total columns: {df.shape[1]}")
# ↑ df.shape returns a tuple (rows, columns).
# df.shape[0] = number of rows
# df.shape[1] = number of columns




# =============================================================================
# SECTION 6 — BUILD THE CUBIC SPLINE (FOR HISTORICAL DATES)
# =============================================================================
#
# DEFINITION — Cubic Spline:
#   A smooth curve that passes EXACTLY through every real data point.
#   "Cubic" means it uses 3rd-degree polynomial equations between points.
#   "Spline" is an old engineering term for a flexible strip used for drawing.
#
# WHY USE A SPLINE FOR HISTORICAL DATES (INTERPOLATION)?
#   The seasonal model is a smooth formula — good for trends, but it does
#   NOT pass exactly through every real data point.
#   The spline DOES pass through every point, so for dates within our
#   historical data, the spline gives a more accurate price estimate.
#
# THINK OF IT LIKE THIS:
#   Spline = "I know the exact monthly prices, let me connect them smoothly."
#   Model  = "I know the general pattern, let me project it into the future."
#

cs = CubicSpline(t_data, price_data)
# ↑ CubicSpline(x_values, y_values) builds the spline curve.
#   t_data     = the x-axis values (months: 0, 1, 2, 3...)
#   price_data = the y-axis values (real prices: 10.1, 10.3...)
#   We store it in "cs" (short for cubic spline).
#
# HOW DO WE USE IT LATER?
#   cs(5)   = price at t=5 (exactly on a data point)
#   cs(5.5) = price halfway between t=5 and t=6 (interpolated)
#   cs(8.3) = price at t=8.3 months (interpolated between data points)




# =============================================================================
# SECTION 7 — THE MAIN ESTIMATOR FUNCTION
# =============================================================================
#
# THIS IS THE FUNCTION YOU ACTUALLY USE IN PRACTICE.
# You give it any date. It gives back a price estimate.
#
# LOGIC:
#   Is the date BEFORE our data starts?    → Return an error message.
#   Is the date WITHIN our historical data? → Use the cubic spline (accurate).
#   Is the date AFTER our historical data?  → Use the seasonal model (forecast).
#
# DEFINITION — Extrapolation:
#   Estimating values BEYOND the known data range.
#   Less certain than interpolation, but necessary for forward pricing.
#

def estimate_price(input_date):
# ↑ Define a function called estimate_price.
#   It takes one input: input_date (a text string like "2023-06-15")

    date = pd.to_datetime(input_date)
    # ↑ Convert the input text into a proper date object.
    #   pd.to_datetime() is flexible — it accepts many formats:
    #   "2023-06-15", "June 15 2023", "15/06/2023" all work.

    t = (date.year - 2020) * 12 + date.month - 10
    # ↑ Convert the date into our "months since October 2020" number.
    #   Exact same formula as Section 3.
    #   We need to do this again here because the user gives us a raw date,
    #   not a pre-calculated t value.

    if t < 0:
        return "Date is before our data starts (October 2020). Cannot estimate."
    # ↑ If t is negative, the date is before October 2020.
    #   We have no data or model for dates that early, so we return a message.
    #   "return" exits the function immediately and gives back this message.

    elif t <= t_data[-1]:
        return round(float(cs(t)), 4)
    # ↑ INTERPOLATION BRANCH — for dates within our historical data.
    #
    #   t_data[-1] = the LAST value in t_data.
    #   In Python, [-1] always means "the last item in the list."
    #   t_data[-1] corresponds to September 2024 (our most recent data point).
    #
    #   t <= t_data[-1] means: "is this date within our historical range?"
    #   If YES → use the cubic spline.
    #
    #   cs(t) = call the cubic spline with our t value.
    #           Returns the estimated price as a numpy number.
    #
    #   float(cs(t)) = convert the numpy number to a plain Python float.
    #                  This makes it print more cleanly.
    #
    #   round(..., 4) = round to 4 decimal places.
    #                   4 decimal places = precision of $0.0001 (more than enough).

    else:
        return round(float(seasonal_model(t, A, B, C, phi)), 4)
    # ↑ EXTRAPOLATION BRANCH — for dates beyond our historical data.
    #
    #   If t > t_data[-1], the date is in the future (after September 2024).
    #   We use our fitted seasonal model to project the price forward.
    #
    #   seasonal_model(t, A, B, C, phi) = plug our t and the fitted parameters
    #   into the formula: A + B*t + C*sin(2π*t/12 + phi)
    #
    #   We already found the best A, B, C, phi in Section 5 using curve_fit.




# =============================================================================
# SECTION 8 — PRINT SAMPLE PRICE ESTIMATES
# =============================================================================

print("\n========== SAMPLE PRICE ESTIMATES ==========")

sample_dates = [
    "2023-06-15",   # A date inside our historical data (interpolation)
    "2024-03-15",   # Another historical date (interpolation)
    "2025-01-15"    # A future date beyond September 2024 (extrapolation)
]
# ↑ A list of test dates to demonstrate the estimator function.
#   A list in Python is written with square brackets [].
#   Each item is separated by a comma.

for d in sample_dates:
# ↑ "for d in sample_dates" is a FOR LOOP.
#   It runs the indented code below once for each item in the list.
#   First run: d = "2023-06-15"
#   Second run: d = "2024-03-15"
#   Third run: d = "2025-01-15"

    dt = pd.Timestamp(d)
    # ↑ Convert the date string to a Timestamp (pandas date object).

    t = (dt.year - 2020) * 12 + dt.month - 10
    # ↑ Convert to our months-since-Oct-2020 number.

    if t <= t_data[-1]:
        price = float(cs(t))
        source = "Historical (Spline)"
    else:
        price = float(seasonal_model(t, A, B, C, phi))
        source = "Forecast"
    # ↑ Same logic as estimate_price():
    #   Inside data → use spline, label it "Historical (Spline)"
    #   Outside data → use model, label it "Forecast"

    print(f"  {d}  -->  ${price:.2f}  ({source})")
    # ↑ Print the result in a readable format.
    #   {d}        = the date string
    #   {price:.2f} = price rounded to 2 decimal places (like $10.45)
    #   {source}   = which method was used




# =============================================================================
# SECTION 9 — DRAW THE CHART
# =============================================================================
#
# We draw THREE things on one chart:
#   1. Black dots  = the real monthly price data points
#   2. Blue curve  = the cubic spline through the historical data
#   3. Red dashes  = the seasonal model forecast for the future
#
# WHY SHOW ALL THREE?
#   The dots show you the actual data.
#   The blue curve shows you how the spline connects those dots smoothly.
#   The red dashes show you the projected future prices.
#   Together, you can visually verify the model makes sense.
#

plt.figure(figsize=(14, 6))
# ↑ plt.figure() creates a new blank chart (called a "figure").
#   figsize=(14, 6) sets the size in inches: 14 wide, 6 tall.
#   A wider figure makes time series data easier to read.

plt.scatter(df['Dates'], df['Prices'], color='black', zorder=5, label='Actual data')
# ↑ plt.scatter() draws individual DOTS (one dot per data point).
#
#   df['Dates']  = x-axis positions (the dates)
#   df['Prices'] = y-axis positions (the prices)
#   color='black' = make the dots black
#   zorder=5 = drawing order. Higher zorder = drawn on top.
#              We set it to 5 so the dots appear ON TOP of the curves.
#              (Curves have default zorder ≈ 1-2)
#   label='Actual data' = the text that appears in the legend

t_fine = np.linspace(0, t_data[-1], 500)
# ↑ np.linspace(start, stop, n) creates n evenly-spaced numbers.
#   We create 500 t-values from t=0 to t=t_data[-1] (September 2024).
#
# WHY 500 POINTS?
#   We need many closely-spaced t values to draw a smooth curve.
#   If we only used 10 points, the curve would look jagged.
#   500 points produces a visually smooth line.
#
# DEFINITION — np.linspace:
#   "Linear spacing" — equally spaced numbers between two endpoints.
#   np.linspace(0, 10, 5) → [0, 2.5, 5, 7.5, 10]

dates_fine = [pd.Timestamp('2020-10-01') + pd.DateOffset(months=int(t)) for t in t_fine]
# ↑ Convert our 500 t-values back into real dates for the x-axis.
#   The chart x-axis needs real dates, not numbers like "5" or "8.3".
#
# HOW DOES THIS WORK?
#   pd.Timestamp('2020-10-01') = our starting date: October 1, 2020
#   pd.DateOffset(months=int(t)) = add t months to the start date
#   int(t) converts the float t to a whole number (DateOffset needs integers)
#
# WHAT IS A LIST COMPREHENSION?
#   The [...  for t in t_fine] pattern is called a "list comprehension".
#   It is a compact way to build a list by doing something to every item.
#   It is equivalent to:
#       dates_fine = []
#       for t in t_fine:
#           date = pd.Timestamp('2020-10-01') + pd.DateOffset(months=int(t))
#           dates_fine.append(date)
#   But written in one line.

plt.plot(dates_fine, cs(t_fine), color='blue', label='Interpolation (spline)')
# ↑ plt.plot() draws a LINE (not dots).
#
#   dates_fine = x-axis values (the 500 dates we just created)
#   cs(t_fine) = y-axis values (the spline price for each of those 500 t-values)
#               cs() handles all 500 values at once because it is a numpy function.
#   color='blue' = draw the line in blue
#   label='...' = name for the legend

t_future = np.linspace(t_data[-1], t_data[-1] + 12, 200)
# ↑ Create 200 t-values for the FUTURE period.
#   Starts at t_data[-1] (September 2024) and goes 12 months forward.
#   So this covers October 2024 to September 2025.
#   200 points is enough for a smooth line over a shorter range.

dates_future = [pd.Timestamp('2020-10-01') + pd.DateOffset(months=int(t)) for t in t_future]
# ↑ Convert the future t-values into real dates. Same technique as before.

plt.plot(dates_future, seasonal_model(t_future, A, B, C, phi),
         color='red', linestyle='--', label='Forecast (seasonal model)')
# ↑ Draw the forecast line in red dashes.
#
#   seasonal_model(t_future, A, B, C, phi) = formula applied to all 200 future t values.
#   color='red' = red colour
#   linestyle='--' = dashed line style.
#                    Dashes visually signal: "this is a forecast, not real data."
#                    Solid line = real/verified. Dashed line = estimated/projected.
#   label='...' = name for the legend

plt.title('Natural Gas Price: History + Forecast')
# ↑ Sets the title text displayed above the chart.

plt.xlabel('Date')
# ↑ Sets the label for the x-axis (horizontal axis).

plt.ylabel('Price ($/MMBtu)')
# ↑ Sets the label for the y-axis (vertical axis).
#   MMBtu = Million British Thermal Units — the standard unit for
#   measuring and pricing natural gas.
#   1 MMBtu ≈ the energy in about 1,000 cubic feet of natural gas.

plt.legend()
# ↑ Displays the legend box in the corner of the chart.
#   The legend shows: which colour/style corresponds to which data series.
#   It reads the "label=..." we set in scatter() and plot() calls above.

plt.grid(True)
# ↑ Adds faint gridlines across the chart background.
#   Gridlines make it easier to read exact values at any point.
#   True = show the grid. False = hide the grid.

plt.tight_layout()
# ↑ Automatically adjusts all the spacing inside the figure
#   so that labels, title, and axes don't get cut off at the edges.
#   Always call this before saving or showing the chart.

plt.savefig('nat_gas_forecast.png', dpi=150)
# ↑ Saves the chart as a PNG image file in the same folder as this script.
#   'nat_gas_forecast.png' = the filename
#   dpi=150 = dots per inch (resolution).
#             150 dpi = clear enough for presentations.
#             300 dpi = print quality.
#             72 dpi = low resolution (screen only).

plt.show()
# ↑ Displays the chart in a pop-up window on screen.
#   In Jupyter Notebook, it displays inline below the cell.
#   Note: plt.show() should always come AFTER plt.savefig(),
#   because show() sometimes clears the figure from memory.




# =============================================================================
# SECTION 10 — HOW TO USE THE ESTIMATOR (QUICK REFERENCE)
# =============================================================================
#
# To get a price estimate for any date, call:
#
#   estimate_price("YYYY-MM-DD")
#
# EXAMPLES:
#   estimate_price("2022-11-15")  → historical date (uses cubic spline)
#   estimate_price("2025-03-01")  → future date (uses seasonal model)
#   estimate_price("2024-09-30")  → last known data point
#   estimate_price("2019-01-01")  → before data → returns warning message
#
# You can also print a single estimate like this:
#   print(estimate_price("2025-06-01"))
#
# =============================================================================
#
# KEY DEFINITIONS SUMMARY (for revision):
#
#   DataFrame       — A table of data with rows and columns (like Excel in Python).
#   CSV             — A plain text file with comma-separated values.
#   t               — "Months since October 2020". Our numeric time variable.
#   Seasonal model  — Our formula: A + B*t + C*sin(2π*t/12 + phi)
#   A               — Base price (the floor before trend and wave).
#   B               — Trend slope (monthly price increase).
#   C               — Amplitude (size of seasonal price swing).
#   phi             — Phase shift (aligns the wave peak with winter months).
#   Sine wave       — A smooth repeating mathematical wave. Models seasonality.
#   Curve fitting   — Finding the best A,B,C,phi to match the real data.
#   Least squares   — The method: minimise the sum of squared errors.
#   Cubic spline    — A smooth curve passing exactly through all data points.
#   Interpolation   — Estimating between known data points.
#   Extrapolation   — Estimating beyond known data (into the future).
#   np.linspace     — Creates N evenly spaced numbers between two values.
#   zorder          — Drawing layer. Higher = drawn on top.
#   List comprehension — Compact for-loop to build a list in one line.
#   f-string        — A string with {} placeholders for variable values.
#   Unpacking       — Assigning multiple variables from a list/tuple at once.
#   [-1] index      — In Python, always refers to the LAST item in a list.
#
# =============================================================================


# ── SECTION 9: Test your function ───────────────────────────────────────────

print(estimate_price("2022-06-15"))   # A historical date — uses spline
print(estimate_price("2025-01-31"))   # A future date — uses seasonal model
print(estimate_price("2024-09-30"))   # The very last real data point
print(estimate_price("2019-01-01"))   # Before our data — returns warning message