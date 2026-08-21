import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150

# ---------- 1. LOAD ----------
df = pd.read_csv("data/raw_sales_data.csv", parse_dates=["Date"])
raw_shape = df.shape

report_lines = []
report_lines.append(f"Raw dataset shape: {raw_shape[0]} rows, {raw_shape[1]} columns")

# ---------- 2. HANDLE DUPLICATES ----------
dupe_count = df.duplicated(subset=["OrderID", "Date", "Region", "Product", "UnitsSold", "UnitPrice"]).sum()
df = df.drop_duplicates(subset=["OrderID"], keep="first")
report_lines.append(f"Duplicate rows removed (by OrderID): {dupe_count}")

# ---------- 3. HANDLE MISSING VALUES ----------
missing_before = df.isna().sum()

# Categorical: standardize casing, fill with 'Unknown'
df["Region"] = df["Region"].astype(str).str.strip().str.title()
df["Region"] = df["Region"].replace("Nan", np.nan)
df["Product"] = df["Product"].astype(str).str.strip().str.title()
df["Product"] = df["Product"].replace("Nan", np.nan)

df["Region"] = df["Region"].fillna("Unknown")
df["Product"] = df["Product"].fillna("Unknown")

# Numeric: fill with median (robust to outliers)
for col in ["UnitsSold", "UnitPrice", "CustomerAge"]:
    med = df[col].median()
    df[col] = df[col].fillna(med)

missing_after_fill = df.isna().sum()
report_lines.append(f"Missing values before cleaning:\n{missing_before.to_string()}")

# ---------- 4. HANDLE OUTLIERS ----------
# CustomerAge: realistic bounds 18-100
age_outliers = df[(df["CustomerAge"] < 18) | (df["CustomerAge"] > 100)].shape[0]
df.loc[(df["CustomerAge"] < 18) | (df["CustomerAge"] > 100), "CustomerAge"] = df["CustomerAge"].median()

# UnitsSold: IQR method
Q1 = df["UnitsSold"].quantile(0.25)
Q3 = df["UnitsSold"].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
units_outliers = (df["UnitsSold"] > upper_bound).sum()
df.loc[df["UnitsSold"] > upper_bound, "UnitsSold"] = df["UnitsSold"].median()

report_lines.append(f"CustomerAge outliers corrected (outside 18-100): {age_outliers}")
report_lines.append(f"UnitsSold outliers corrected (IQR method, > {upper_bound:.1f}): {units_outliers}")

# ---------- 5. RECOMPUTE DERIVED COLUMN ----------
df["Revenue"] = (df["UnitsSold"] * df["UnitPrice"]).round(2)
df["Month"] = df["Date"].dt.month_name()
df["MonthNum"] = df["Date"].dt.month

# ---------- 6. SAVE CLEANED DATA ----------
df_clean = df.drop(columns=["MonthNum"])
df_clean.to_csv("output/cleaned_sales_data.csv", index=False)

clean_shape = df.shape
report_lines.append(f"Cleaned dataset shape: {clean_shape[0]} rows, {clean_shape[1]} columns")
report_lines.append(f"Remaining missing values: {df.isna().sum().sum()}")

with open("output/cleaning_summary.txt", "w") as f:
    f.write("\n\n".join(report_lines))

print("\n\n".join(report_lines))

# ================= VISUALIZATIONS =================

# 1. Revenue by Region
plt.figure(figsize=(7,5))
region_rev = df[df["Region"]!="Unknown"].groupby("Region")["Revenue"].sum().sort_values(ascending=False)
sns.barplot(x=region_rev.values, y=region_rev.index, palette="viridis")
plt.title("Total Revenue by Region")
plt.xlabel("Revenue ($)")
plt.ylabel("Region")
plt.tight_layout()
plt.savefig("output/01_revenue_by_region.png")
plt.close()

# 2. Revenue by Product
plt.figure(figsize=(7,5))
prod_rev = df[df["Product"]!="Unknown"].groupby("Product")["Revenue"].sum().sort_values(ascending=False)
sns.barplot(x=prod_rev.values, y=prod_rev.index, palette="mako")
plt.title("Total Revenue by Product")
plt.xlabel("Revenue ($)")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("output/02_revenue_by_product.png")
plt.close()

# 3. Monthly revenue trend
month_order = ["January","February","March","April","May","June","July","August","September","October","November","December"]
monthly = df.groupby("Month")["Revenue"].sum().reindex(month_order)
plt.figure(figsize=(9,5))
plt.plot(monthly.index, monthly.values, marker="o", color="#2c7fb8")
plt.xticks(rotation=45)
plt.title("Monthly Revenue Trend (2025)")
plt.ylabel("Revenue ($)")
plt.tight_layout()
plt.savefig("output/03_monthly_trend.png")
plt.close()

# 4. Customer age distribution
plt.figure(figsize=(7,5))
sns.histplot(df["CustomerAge"], bins=20, kde=True, color="#e07a5f")
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.tight_layout()
plt.savefig("output/04_age_distribution.png")
plt.close()

# 5. Units sold vs Revenue scatter
plt.figure(figsize=(7,5))
sns.scatterplot(data=df, x="UnitsSold", y="Revenue", hue="Region", alpha=0.6)
plt.title("Units Sold vs Revenue")
plt.tight_layout()
plt.savefig("output/05_units_vs_revenue.png")
plt.close()

# 6. Correlation heatmap
plt.figure(figsize=(6,5))
corr = df[["UnitsSold","UnitPrice","CustomerAge","Revenue"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("output/06_correlation_heatmap.png")
plt.close()

print("\nAll visualizations saved to output/")

# Key findings text
findings = f"""
KEY FINDINGS:
- Top performing region by revenue: {region_rev.index[0]} (${region_rev.values[0]:,.2f})
- Top performing product by revenue: {prod_rev.index[0]} (${prod_rev.values[0]:,.2f})
- Peak revenue month: {monthly.idxmax()} (${monthly.max():,.2f})
- Average customer age: {df['CustomerAge'].mean():.1f} years
- Total revenue (cleaned data): ${df['Revenue'].sum():,.2f}
- Average order value: ${df['Revenue'].mean():,.2f}
"""
with open("output/key_findings.txt", "w") as f:
    f.write(findings)
print(findings)
