# Enterprise and Business Data Management
# Simple Data Mining using Superstore Dataset

import pandas as pd
from sklearn.cluster import KMeans

# -----------------------------
# STEP 1: Load Dataset
# -----------------------------
data = pd.read_csv("superstore.csv", encoding="ISO-8859-1")

print("Dataset Loaded Successfully!\n")
print(data.head())

# -----------------------------
# STEP 2: Select Enterprise Columns
# -----------------------------
df = data[['Customer ID', 'Sales', 'Quantity']]

# -----------------------------
# STEP 3: Data Cleaning
# -----------------------------
df = df.dropna()

# -----------------------------
# STEP 4: Data Integration
# (Group data by customer)
# -----------------------------
customer_data = df.groupby('Customer ID').sum()

# -----------------------------
# STEP 5: Data Mining Technique
# (K-Means Clustering)
# -----------------------------
model = KMeans(n_clusters=3, random_state=0)
customer_data['Cluster'] = model.fit_predict(customer_data)

# -----------------------------
# STEP 6: Business Insights
# -----------------------------
print("\nCustomer Segmentation Result:\n")
print(customer_data.head())

print("\nAverage Sales per Cluster:\n")
print(customer_data.groupby('Cluster')['Sales'].mean())