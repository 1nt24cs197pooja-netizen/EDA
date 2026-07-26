import pandas as pd
df = pd.read_csv("Titanic-Dataset.csv")
print(df.describe())
print("Median:\n", df.median(numeric_only=True))
print("Missing Values:\n", df.isnull().sum())
print("Data Types:\n", df.dtypes)



import matplotlib.pyplot as plt
import seaborn as sns
df.hist(figsize=(12, 10), bins=20)
plt.tight_layout()
plt.show()
plt.figure(figsize=(12, 6))
sns.boxplot(data=df.select_dtypes(include='number'))
plt.xticks(rotation=45)
plt.show()


sns.pairplot(df.select_dtypes(include='number'))
plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm",
            fmt=".2f")
plt.title("Correlation Matrix")
plt.show()
