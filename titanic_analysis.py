import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("outputs", exist_ok=True)

# ---------------------------------------------------------
# 1. IMPORT & INSPECT EXACT SCHEMA
# ---------------------------------------------------------
csv_files = glob.glob("data/*.csv") + glob.glob("*.csv")
if not csv_files:
    raise FileNotFoundError("No CSV file found in 'data/' or the project root.")

df = pd.read_csv(csv_files[0])

# Clean up any whitespace in column names and drop dummy 'zero' columns if present
df.columns = df.columns.str.strip()
zero_cols = [c for c in df.columns if c.lower().startswith("zero")]
if zero_cols:
    df = df.drop(columns=zero_cols)

# Normalize common column name variations in the 1309-row Kaggle Titanic dataset
rename_map = {}
for col in df.columns:
    low = col.lower()
    if low in ["2urvived", "survived"]:
        rename_map[col] = "Survived"
    elif low == "passengerid":
        rename_map[col] = "PassengerId"
    elif low == "pclass":
        rename_map[col] = "Pclass"
    elif low == "sex":
        rename_map[col] = "Sex"
    elif low == "age":
        rename_map[col] = "Age"
    elif low == "sibsp":
        rename_map[col] = "SibSp"
    elif low == "parch":
        rename_map[col] = "Parch"
    elif low == "fare":
        rename_map[col] = "Fare"
    elif low == "embarked":
        rename_map[col] = "Embarked"

df = df.rename(columns=rename_map)

# Convert numeric Sex (0 = male, 1 = female) to readable labels if encoded as 0/1
if df["Sex"].dtype in [np.int64, np.float64, int, float]:
    df["Sex_Label"] = df["Sex"].map({0: "Male", 1: "Female"}).fillna(df["Sex"].astype(str))
else:
    df["Sex_Label"] = df["Sex"].astype(str).str.title()

print("=== 1. DATASET OVERVIEW ===")
print(f"Loaded File: {csv_files[0]}")
print(f"Active Rows: {df.shape[0]} | Cleaned Columns: {list(df.columns)}")
print("\nMissing Values Before Cleaning:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "None")

# ---------------------------------------------------------
# 2. DATA CLEANING (DUPLICATES & MISSING VALUES)
# ---------------------------------------------------------
dupes = df.duplicated().sum()
df = df.drop_duplicates()
print(f"\nDuplicate Rows Found & Removed: {dupes}")

# Impute missing Age by Pclass + Sex_Label median
if "Age" in df.columns and df["Age"].isnull().sum() > 0:
    df["Age"] = df["Age"].fillna(df.groupby(["Pclass", "Sex_Label"])["Age"].transform("median"))

# Fill missing Embarked with mode
if "Embarked" in df.columns and df["Embarked"].isnull().sum() > 0:
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Fill missing Fare with median
if "Fare" in df.columns and df["Fare"].isnull().sum() > 0:
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

print("Total Missing Values After Cleaning:", df.isnull().sum().sum())

# ---------------------------------------------------------
# 3. FEATURE ENGINEERING, FILTERING, SORTING & GROUPING
# ---------------------------------------------------------
if "SibSp" in df.columns and "Parch" in df.columns:
    df["Family_Size"] = df["SibSp"] + df["Parch"] + 1
else:
    df["Family_Size"] = 1

df["Travel_Type"] = np.where(df["Family_Size"] == 1, "Solo", "With Family")

# Save cleaned dataset
df.to_csv("outputs/titanic_cleaned.csv", index=False)

print("\n=== 2. SURVIVAL RATE BY CLASS & GENDER ===")
class_sex_summary = (
    df.groupby(["Pclass", "Sex_Label"])
    .agg(
        Total_Passengers=("Survived", "count"),
        Survivors=("Survived", "sum"),
        Survival_Rate_Pct=("Survived", lambda x: round(x.mean() * 100, 1)),
        Avg_Fare=("Fare", lambda x: round(x.mean(), 2)),
    )
)
print(class_sex_summary)

print("\n=== 3. SURVIVAL RATE BY TRAVEL TYPE (SOLO VS. FAMILY) ===")
travel_summary = df.groupby("Travel_Type")["Survived"].agg(
    Passengers="count",
    Survival_Rate_Pct=lambda x: round(x.mean() * 100, 1)
)
print(travel_summary)

# Filter & Sort: Top 5 highest-fare non-survivors
display_cols = [c for c in ["PassengerId", "Pclass", "Sex_Label", "Age", "Fare", "Family_Size"] if c in df.columns]
top_fare_non_survivors = (
    df[df["Survived"] == 0]
    .sort_values(by="Fare", ascending=False)[display_cols]
    .head(5)
)
print("\n=== 4. TOP 5 HIGHEST-FARE NON-SURVIVORS ===")
print(top_fare_non_survivors.to_string(index=False))

# Correlation matrix with Survival
print("\n=== 5. CORRELATION WITH SURVIVAL ===")
corr_cols = [c for c in ["Survived", "Pclass", "Age", "Fare", "Family_Size"] if c in df.columns]
print(df[corr_cols].corr()["Survived"].round(3))

# ---------------------------------------------------------
# 4. VISUALIZATIONS (MATPLOTLIB)
# ---------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")

# Chart 1: Survival Rate by Ticket Class and Gender
pivot_survival = df.pivot_table(index="Pclass", columns="Sex_Label", values="Survived", aggfunc="mean") * 100
ax = pivot_survival.plot(kind="bar", figsize=(8, 5), color=["#e11d48", "#2563eb"], width=0.65)
ax.set_title("Titanic Survival Rate (%) by Class and Gender", fontsize=13, fontweight="bold")
ax.set_xlabel("Passenger Class")
ax.set_ylabel("Survival Rate (%)")
ax.set_xticklabels([f"Class {int(c)}" for c in pivot_survival.index], rotation=0)
ax.set_ylim(0, 110)
ax.legend(title="Gender")
for container in ax.containers:
    ax.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
plt.tight_layout()
plt.savefig("outputs/survival_by_class_gender.png", dpi=150)
plt.close()

# Chart 2: Age Distribution by Survival Outcome
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(df[df["Survived"] == 0]["Age"], bins=20, alpha=0.6, label="Did Not Survive", color="#64748b")
ax.hist(df[df["Survived"] == 1]["Age"], bins=20, alpha=0.65, label="Survived", color="#10b981")
ax.set_title("Age Distribution: Survivors vs. Non-Survivors", fontsize=13, fontweight="bold")
ax.set_xlabel("Age (Years)")
ax.set_ylabel("Number of Passengers")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/age_distribution_survival.png", dpi=150)
plt.close()

# Chart 3: Fare vs. Age Scatter by Survival
fig, ax = plt.subplots(figsize=(8, 5))
not_surv = df[df["Survived"] == 0]
surv = df[df["Survived"] == 1]
ax.scatter(not_surv["Age"], not_surv["Fare"], alpha=0.5, c="#ef4444", label="Did Not Survive", s=35)
ax.scatter(surv["Age"], surv["Fare"], alpha=0.6, c="#0284c7", label="Survived", s=35)
ax.set_title("Passenger Age vs. Ticket Fare by Survival Outcome", fontsize=13, fontweight="bold")
ax.set_xlabel("Age (Years)")
ax.set_ylabel("Ticket Fare ($)")
ax.set_ylim(-10, 300)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/fare_vs_age_scatter.png", dpi=150)
plt.close()

print("\nDone! Cleaned CSV and 3 charts saved inside 'outputs/'.")