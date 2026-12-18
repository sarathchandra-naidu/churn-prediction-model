# ============================================================
# Step 1 & 2: Load data + Exploratory Data Analysis (EDA)
# ============================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Shape:", df.shape)
print("\nColumn types:\n", df.dtypes)
print("\nMissing values (raw):\n", df.isnull().sum().sum())

# TotalCharges is stored as text because 11 rows have a blank space ' '
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nMissing after converting TotalCharges:", df["TotalCharges"].isnull().sum())
print(df[df["TotalCharges"].isnull()][["tenure", "MonthlyCharges", "TotalCharges"]].head())

# Target distribution -> class imbalance check
churn_rate = (df["Churn"] == "Yes").mean()
print(f"\nChurn rate: {churn_rate:.2%}")

# ---------- Plot 1: target distribution ----------
plt.figure(figsize=(5, 4))
sns.countplot(x="Churn", data=df, palette="Set2")
plt.title("Churn Distribution (class imbalance)")
plt.tight_layout(); plt.savefig("outputs/01_churn_distribution.png", dpi=120); plt.close()

# ---------- Plot 2: numeric features vs churn ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["tenure", "MonthlyCharges", "TotalCharges"]):
    sns.histplot(data=df, x=col, hue="Churn", kde=True, ax=ax, element="step")
    ax.set_title(f"{col} by Churn")
plt.tight_layout(); plt.savefig("outputs/02_numeric_vs_churn.png", dpi=120); plt.close()

# ---------- Plot 3: categorical features vs churn rate ----------
cat_cols = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling"]
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
for ax, col in zip(axes.ravel(), cat_cols):
    rate = df.groupby(col)["Churn"].apply(lambda s: (s == "Yes").mean() * 100)
    rate.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Churn % by {col}"); ax.set_xlabel("Churn %")
plt.tight_layout(); plt.savefig("outputs/03_categorical_vs_churn.png", dpi=120); plt.close()

# ---------- Plot 4: correlation heatmap ----------
tmp = df.copy()
tmp["Churn"] = (tmp["Churn"] == "Yes").astype(int)
corr = tmp[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].corr()
plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout(); plt.savefig("outputs/04_correlation.png", dpi=120); plt.close()

# Key numbers I will quote in the report
print("\nChurn % by Contract:\n", df.groupby("Contract")["Churn"].apply(lambda s: round((s == "Yes").mean() * 100, 1)))
print("\nChurn % by InternetService:\n", df.groupby("InternetService")["Churn"].apply(lambda s: round((s == "Yes").mean() * 100, 1)))
print("\nChurn % by PaymentMethod:\n", df.groupby("PaymentMethod")["Churn"].apply(lambda s: round((s == "Yes").mean() * 100, 1)))
print("\nMedian tenure (churned vs stayed):\n", df.groupby("Churn")["tenure"].median())
print("\nAvg monthly charges (churned vs stayed):\n", df.groupby("Churn")["MonthlyCharges"].mean().round(2))
