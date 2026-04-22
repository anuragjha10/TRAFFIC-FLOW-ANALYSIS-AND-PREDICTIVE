import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from scipy.stats import norm

# Load dataset
df = pd.read_excel("TrafficAnalysis.csv.xlsx")

# ==============================
# EDA + Missing Values
# ==============================

print("First 5 rows:")
print(df.head())

print("\nShape of dataset:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nData types:")
print(df.dtypes)

print("\nMissing values before handling:")
print(df.isnull().sum())

# Fill missing values (numeric → median)
numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# Fill categorical missing
df["Incident"].fillna("No Incident", inplace=True)

print("\nMissing values after handling:")
print(df.isnull().sum())

print("\nSummary statistics:")
print(df.describe())



# ==============================
# Visualization + Correlation
# ==============================

plt.figure(figsize=(8, 5))
sns.histplot(df["Vehicle Count"], bins=30, kde=True)
plt.title("Vehicle Count Distribution (Before Outliers Removal)")
plt.show()

plt.figure(figsize=(8, 5))
sns.boxplot(y=df["Vehicle Count"])
plt.title("Boxplot of Vehicle Count")
plt.show()

# Correlation Heatmap
corr_cols = ["Latitude", "Longitude", "Vehicle Count", "Avg Speed (km/h)"]

plt.figure(figsize=(8, 5))
sns.heatmap(df[corr_cols].corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()


# ==============================
# Outlier Detection
# ==============================

Q1 = df["Vehicle Count"].quantile(0.25)
Q3 = df["Vehicle Count"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[(df["Vehicle Count"] < lower_bound) | (df["Vehicle Count"] > upper_bound)]

print("\nOutliers in Vehicle Count:")
print(outliers)

print("\nNumber of outliers:")
print(outliers.shape[0])

# ==============================
# Remove Outliers
# ==============================

df = df[(df["Vehicle Count"] >= lower_bound) & (df["Vehicle Count"] <= upper_bound)]

print("\nShape after removing outliers:")
print(df.shape)

# ==============================
# Visualization After Outlier Removal
# ==============================


plt.figure(figsize=(8, 5))
sns.boxplot(y=df["Vehicle Count"])
plt.title("Boxplot After Outlier Removal")
plt.show()


### Objective 1: Analyze relationship between vehicle count and average speed
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df["Vehicle Count"], y=df["Avg Speed (km/h)"])

plt.title("Vehicle Count vs Avg Speed")
plt.xlabel("Vehicle Count")
plt.ylabel("Average Speed")

plt.show()




### Objective 2: Visualize vehicle count categories using bar chart
# Create bins (ranges)

labels = ["Low", "Moderate", "High", "Very High", "Extreme"]

df["Traffic Level"] = pd.cut(df["Vehicle Count"], bins=5, labels=labels)

# Count values
traffic_counts = df["Traffic Level"].value_counts()

# Plot
plt.figure(figsize=(8, 5))
traffic_counts.plot(kind='bar')

plt.title("Traffic Level Distribution")
plt.xlabel("Traffic Level")
plt.ylabel("Count")

plt.show()


### Objective 3: Visualize distribution of weather conditions using pie chart
weather_counts = df["Weather"].value_counts()

plt.figure(figsize=(6,6))
plt.pie(weather_counts, labels=weather_counts.index, autopct='%1.1f%%')

plt.title("Weather Distribution")
plt.show()



# ==============================
# OBJECTIVE 4: Linear Regression
# ==============================

X = df[["Vehicle Count"]]
y = df["Avg Speed (km/h)"]

model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

print("\nLinear Regression Results")
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])
print("R^2 Score:", model.score(X, y))

plt.figure(figsize=(8, 5))
plt.scatter(X, y)
plt.plot(X, y_pred, color="red")
plt.title("Linear Regression: Vehicle Count vs Speed")
plt.xlabel("Vehicle Count")
plt.ylabel("Avg Speed")
plt.show()


# ==============================
# OBJECTIVE 5: Z-Test
# ==============================

# Compare proportion of incidents in Dry vs Wet roads

dry = df[df["Road Condition"] == "Dry"]
wet = df[df["Road Condition"] != "Dry"]

p1 = len(dry[dry["Incident"] != "No Incident"]) / len(dry)
p2 = len(wet[wet["Incident"] != "No Incident"]) / len(wet)

p_pool = (len(dry[dry["Incident"] != "No Incident"]) + len(wet[wet["Incident"] != "No Incident"])) / (len(dry) + len(wet))

se = np.sqrt(p_pool * (1 - p_pool) * ((1 / len(dry)) + (1 / len(wet))))

z_stat = (p1 - p2) / se
p_value = 2 * (1 - norm.cdf(abs(z_stat)))

print("\nZ-Test Results")
print("Dry Road Incident Rate:", p1)
print("Wet Road Incident Rate:", p2)
print("Z-statistic:", z_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("Reject null hypothesis")
else:
    print("Fail to reject null hypothesis")
