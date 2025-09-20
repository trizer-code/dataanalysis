# 📌 Task 1: Load and Explore the Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load the Iris dataset from sklearn
iris = load_iris(as_frame=True)
df = iris.frame   # Convert to pandas DataFrame
df['species'] = iris.target_names[df['target']]

# Inspect the dataset
print("First 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Clean dataset (in this case, Iris has no missing values)
df = df.dropna()

# 📌 Task 2: Basic Data Analysis

# Basic statistics
print("\nDescriptive Statistics:")
print(df.describe())

# Group by species and compute mean
species_means = df.groupby("species").mean()
print("\nMean values grouped by species:")
print(species_means)

# Observations
print("\nObservations:")
print("- Setosa species tends to have smaller petal lengths and widths compared to Versicolor and Virginica.")
print("- Virginica species generally has the largest values among features.")

# 📌 Task 3: Data Visualization

plt.figure(figsize=(12, 8))

# Line chart: Let's pretend sepal length is recorded over index as "time"
plt.subplot(2, 2, 1)
plt.plot(df.index, df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart of Sepal Length Over Index")
plt.xlabel("Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()

# Bar chart: Average petal length per species
plt.subplot(2, 2, 2)
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None, palette="viridis")
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")

# Histogram: Distribution of sepal width
plt.subplot(2, 2, 3)
plt.hist(df["sepal width (cm)"], bins=20, color="skyblue", edgecolor="black")
plt.title("Histogram of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")

# Scatter plot: Sepal length vs petal length
plt.subplot(2, 2, 4)
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")

plt.tight_layout()
plt.show()
