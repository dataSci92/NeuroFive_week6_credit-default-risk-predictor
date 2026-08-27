import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/credit_default.csv")
df = df.rename(columns={"default.payment.next.month": "default", "PAY_0": "PAY_1"})
df = df.drop(columns=["ID"])

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum().sum())
print("\nDtypes:\n", df.dtypes.value_counts())

# --- Data cleaning: fix known dirty categorical codes ---
# EDUCATION: 0,5,6 are undocumented -> bucket into "others" (4)
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
# MARRIAGE: 0 is undocumented -> bucket into "others" (3)
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

print("\nTarget balance:\n", df["default"].value_counts(normalize=True))

# --- EDA plots ---
sns.set_style("whitegrid")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

sns.countplot(x="default", data=df, ax=axes[0,0], palette=["#4C72B0","#C44E52"])
axes[0,0].set_title("Class balance (0=no default, 1=default)")

sns.histplot(df["LIMIT_BAL"], bins=40, ax=axes[0,1], color="#4C72B0")
axes[0,1].set_title("Credit limit distribution")

sns.boxplot(x="default", y="AGE", data=df, ax=axes[1,0], palette=["#4C72B0","#C44E52"])
axes[1,0].set_title("Age vs default")

default_by_edu = df.groupby("EDUCATION")["default"].mean()
default_by_edu.plot(kind="bar", ax=axes[1,1], color="#55A868")
axes[1,1].set_title("Default rate by education level")

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=120)
print("\nSaved eda_overview.png")

# correlation of PAY_1 (most recent repayment status) with default
print("\nDefault rate by PAY_1 (repayment status last month):")
print(df.groupby("PAY_1")["default"].agg(["mean","count"]))

df.to_csv("data/credit_default_clean.csv", index=False)
print("\nSaved cleaned data.")
