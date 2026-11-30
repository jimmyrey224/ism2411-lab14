# ISM 2411 - Lab 14: Clean a Messy Sales CSV
#
# Self-Assessment 1: Which decision (drop, fill, or flag) feels most ambiguous? Filling feels the most ambiguous. Filling a missing unit_price or quantity_sold with the column mean invents a value that may be far from the real one, and it quietly pulls the totals toward average. Before doing this on real data I would want to know why the value is missing (a system error, a free sample, a cancelled order) and how many rows are affected, and I would ask whoever owns the data whether a better source exists, such as the original invoice.
#
# Self-Assessment 2: Do my comments explain WHY, not just WHAT? I revised my comments so each cleaning step says why it was done: rows without order_id or order_date are dropped because an order cannot be identified or placed in time without them; prices are filled with the mean because only a few are missing; quantity 9999 rows are dropped because 9999 is a placeholder, not a real order; and negative revenues are kept because they are real returns.
#
# Self-Assessment 3: Most important thing describe() showed I did not expect quantity_sold to have a max of 9999. That one placeholder value made the mean much larger than the median, so a small number of bad rows could distort every average and total that Lab 15 builds on top of this data.

import pandas as pd

# ---------------------------------------------------------------------
# Exercise 1: Inspect
# ---------------------------------------------------------------------
print("--- Exercise 1: Inspect ---")
df = pd.read_csv("data/messy_sales.csv")
df.info()
print(df.isnull().sum())
print("Percent missing per column:")
print((df.isnull().mean() * 100).round(1))

# Data quality issues observed:
# 1. Unit Price is dtype str (text) instead of float, because values are stored with "$" signs and thousands commas, e.g. "$1,299.00".
# 2. Order Date is dtype str instead of datetime, and mixes formats (2025-03-14 vs 03/14/2025) with junk text such as "TBD".
# 3. Customer ID has 7.5% missing (362 rows), the most of any column. Region has 2.3% missing (111 rows) and Quantity Sold has 2.0% missing (94 rows).
# 4. Order ID (0.6%, 31 rows) and Order Date (0.5%, 25 rows) have missing values. These identify the order, so those rows cannot be used.
# 5. Quantity Sold is float64 instead of int, because its missing values (NaN) force pandas to store it as a decimal.
# 6. Column names have capital letters and spaces, which makes them awkward to type in code.
# ---------------------------------------------------------------------
# Exercise 2: Standardize column names
# ---------------------------------------------------------------------
print("\n--- Exercise 2: Standardize column names ---")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
print(df.columns.tolist())

# ---------------------------------------------------------------------
# Exercise 3: Handle missing values
# ---------------------------------------------------------------------
print("\n--- Exercise 3: Handle missing values ---")
print("Shape before:", df.shape)

# Drop rows missing order_id or order_date: without an ID we cannot tell
# which order a row is, and without a date we cannot place it in time,
# so these rows cannot be trusted or analyzed.
df = df.dropna(subset=["order_id", "order_date"])

# Fill missing numeric values with the column mean: only a few values are
# missing, so dropping whole orders would lose more information than an
# average estimate distorts.
numeric_cols = df.select_dtypes(include="number").columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

print("Shape after:", df.shape)
print(df.isnull().sum())

# ---------------------------------------------------------------------
# Exercise 4: Fix types
# ---------------------------------------------------------------------
print("\n--- Exercise 4: Fix types ---")

# Dates: anything pandas cannot read becomes NaT (missing date)
df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
print("Dates that became NaT:", df["order_date"].isna().sum())

# Prices: strip "$", "," and spaces so "$1,299.00" -> 1299.0
# and "-$45.00" -> -45.0, then convert to float
df["unit_price"] = (
    df["unit_price"].astype(str).str.replace(r"[$,\s]", "", regex=True)
)
df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce").astype(float)
# Fill the few prices that were missing with the mean, for the same reason
# as in Exercise 3 (prices were text there, so they could not be filled yet)
df["unit_price"] = df["unit_price"].fillna(df["unit_price"].mean())

# Quantity: convert to numbers, fill any gaps with the rounded mean, then int
df["quantity_sold"] = pd.to_numeric(df["quantity_sold"], errors="coerce")
df["quantity_sold"] = df["quantity_sold"].fillna(round(df["quantity_sold"].mean()))
df["quantity_sold"] = df["quantity_sold"].astype(int)

# Revenue column used in Lab 15
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)
print(df.dtypes)

# ---------------------------------------------------------------------
# Exercise 5: Check duplicates
# ---------------------------------------------------------------------
print("\n--- Exercise 5: Check duplicates ---")
print("Duplicate rows:", df.duplicated().sum())
# Duplicate rows are the same order entered twice, which would double-count
# revenue, so remove them
df = df.drop_duplicates()
print("Shape after removing duplicates:", df.shape)

# ---------------------------------------------------------------------
# Exercise 6: Describe
# ---------------------------------------------------------------------
print("\n--- Exercise 6: Describe ---")
print(df.describe())

# Suspicious statistics:
# 1. quantity_sold has a max of 9999, far above every other order. No
#    single retail order is that large; 9999 is a placeholder someone typed
#    when the real quantity was unknown. It also pushes the mean well above
#    the median.
# 2. revenue (and unit_price) have negative minimums. These are returns:
#    money that went back to customers. They are real business events, so
#    they stay in the data.
# Action: drop the 9999 rows because they are data-entry errors, not real
# orders, and they would badly inflate totals and averages in Lab 15.
print("Rows with quantity_sold == 9999:", (df["quantity_sold"] == 9999).sum())
df = df[df["quantity_sold"] != 9999]
print("Shape after dropping placeholders:", df.shape)

# ---------------------------------------------------------------------
# Exercise 7: Save
# ---------------------------------------------------------------------
print("\n--- Exercise 7: Save ---")
df.to_csv("data/clean_sales.csv", index=False)

# Reload: numbers come back as numbers, but order_date comes back as text
# because a CSV file has no date type
check = pd.read_csv("data/clean_sales.csv")
check.info()

# Reload with parse_dates so order_date is datetime64 again (use this in Lab 15)
check = pd.read_csv("data/clean_sales.csv", parse_dates=["order_date"])
check.info()
