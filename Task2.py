import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data.csv")

# --- Basic Info ---
print("\n--- First 5 Rows ---")
print(df.head())

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Summary Statistics (Numerical) ---")
print(df.describe())

print("\n--- Summary Statistics (Categorical) ---")
print(df.describe(include=['object']))

# --- Visualizations ---

# Histogram for numerical columns
df.hist(figsize=(12, 8), bins=20)
plt.suptitle("Distributions of Numeric Columns")
plt.show()

#  Correlation only on numeric columns
numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap (Numeric Columns Only)")
plt.show()

# Boxplot for Sales to detect outliers
plt.figure(figsize=(6,4))
sns.boxplot(x=df["Sales"])
plt.title("Sales Distribution with Outliers")
plt.show()

# Bar chart for Gender counts
plt.figure(figsize=(6,4))
sns.countplot(x="Gender", data=df)
plt.title("Gender Distribution")
plt.show()

# Bar chart for Region counts
plt.figure(figsize=(6,4))
sns.countplot(x="Region", data=df)
plt.title("Region Distribution")
plt.show()
