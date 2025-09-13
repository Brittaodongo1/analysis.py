# --------------------------------------------
# Data Analysis Project - Ubuntu Style 📊
# --------------------------------------------

# Task 1: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Handle errors during file reading
try:
    # Load dataset (example: Iris dataset from seaborn)
    df = sns.load_dataset("iris")
    print(" Dataset loaded successfully!\n")
except FileNotFoundError:
    print(" File not found. Please check the file path.")
    df = pd.DataFrame()
except Exception as e:
    print(f"An error occurred while loading dataset: {e}")
    df = pd.DataFrame()

if not df.empty:
    # Display first few rows
    print("First 5 rows:")
    print(df.head(), "\n")

    # Explore dataset info
    print("Dataset Info:")
    print(df.info(), "\n")

    # Missing values
    print("Missing Values:")
    print(df.isnull().sum(), "\n")

    # Clean missing values (fill with mean for numerical, drop for categorical)
    df = df.fillna(df.mean(numeric_only=True))
    df = df.dropna(axis=0)

    # --------------------------------------------
    # Task 2: Basic Data Analysis
    # --------------------------------------------
    print("Summary Statistics:")
    print(df.describe(), "\n")

    # Group by species and compute average petal length
    grouped = df.groupby("species")["petal_length"].mean()
    print("Average petal length by species:")
    print(grouped, "\n")

    # Observation
    print("Observation: Iris setosa clearly has shorter petals than other species.\n")

    # --------------------------------------------
    # Task 3: Data Visualization
    # --------------------------------------------
    # Set style
    sns.set(style="whitegrid")

    # 1. Line chart (simulating time trend using index as timeline)
    plt.figure(figsize=(8,5))
    plt.plot(df.index, df["sepal_length"], label="Sepal Length", color="blue")
    plt.title("Trend of Sepal Length over Index (Simulated Time)")
    plt.xlabel("Index (as Time)")
    plt.ylabel("Sepal Length")
    plt.legend()
    plt.show()

    # 2. Bar chart - Average petal length per species
    plt.figure(figsize=(6,4))
    sns.barplot(x=grouped.index, y=grouped.values, palette="viridis")
    plt.title("Average Petal Length by Species")
    plt.xlabel("Species")
    plt.ylabel("Average Petal Length")
    plt.show()

    # 3. Histogram of sepal length
    plt.figure(figsize=(6,4))
    sns.histplot(df["sepal_length"], bins=20, kde=True, color="purple")
    plt.title("Distribution of Sepal Length")
    plt.xlabel("Sepal Length")
    plt.ylabel("Frequency")
    plt.show()

    # 4. Scatter plot of sepal vs petal length
    plt.figure(figsize=(6,4))
    sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df, s=80)
    plt.title("Sepal Length vs Petal Length by Species")
    plt.xlabel("Sepal Length")
    plt.ylabel("Petal Length")
    plt.legend(title="Species")
    plt.show()

    # --------------------------------------------
    # Findings
    # --------------------------------------------
    """
    Findings:
    1. Iris setosa has significantly smaller petal length compared to versicolor and virginica.
    2. Sepal length distribution looks approximately normal.
    3. Scatter plot shows species are well separated by petal length.
    4. The line chart (simulated timeline) shows variation trends within the dataset.
    """
