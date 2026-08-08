import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# 1. Load Titanic dataset from local folder
df = pd.read_csv("Titanic-Dataset.csv")

# 2. Clean data (handle missing values for Age using median)
df["Age"] = df["Age"].fillna(df["Age"].median())

# 3. Answer Questions
print("--- ANALYSIS ANSWERS ---\n")

# Q1: Who survived more: males or females?
survivors_by_gender = df.groupby("Sex")["Survived"].sum()
most_survived_gender = survivors_by_gender.idxmax()
print(f"1. Survival Count by Gender:\n{survivors_by_gender}")
print(f"   Answer: More {most_survived_gender}s survived.\n")

# Q2: Did passenger class affect survival chances?
class_survival = df.groupby("Pclass")["Survived"].mean() * 100
print("2. Survival Rate by Passenger Class:")
print(class_survival.round(2).astype(str) + "%")
print("   Answer: Yes, higher classes had a significantly higher survival rate.\n")

# Q3: What was the survival rate by age group?
age_bins = [0, 12, 19, 35, 60, 100]
age_labels = ["Child", "Teenager", "Young Adult", "Middle Aged", "Senior"]
df["AgeGroup"] = pd.cut(df["Age"], bins=age_bins, labels=age_labels)
age_survival = df.groupby("AgeGroup", observed=False)["Survived"].mean() * 100
print("3. Survival Rate by Age Group:")
print(age_survival.round(2).astype(str) + "%")
print("\n-------------------------\n")


# 4. Visualize using Seaborn / Matplotlib
sns.set_theme(style="whitegrid")

# Plot 1: Bar chart of survival by gender
plt.figure(figsize=(6, 4))
sns.barplot(x="Sex", y="Survived", data=df, errorbar=None, palette="Set2")
plt.title("Survival Rate by Gender")
plt.ylabel("Survival Rate (Percentage)")
plt.tight_layout()

# Plot 2: Bar chart of survival by class
plt.figure(figsize=(6, 4))
sns.barplot(x="Pclass", y="Survived", data=df, errorbar=None, palette="Set1")
plt.title("Survival Rate by Passenger Class")
plt.ylabel("Survival Rate (Percentage)")
plt.tight_layout()

# Plot 3: Histogram of passenger ages
plt.figure(figsize=(6, 4))
df["Age"].plot(kind="hist", bins=20, title="Passenger Ages", color="skyblue", edgecolor="black")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()

# Display all plots
plt.show()
