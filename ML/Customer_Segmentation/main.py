import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN

data = pd.read_csv("ML/Customer_Segmentation/Mall_Customers.csv")
print(data.head())

#Select Features for Clustering
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

#Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Visual Exploration
plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'], color='blue')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Income vs Spending Score')
plt.show()

# Determine optimal number of clusters using Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.title('Elbow Method for Optimal Clusters')
plt.show()

# Apply K-Means 
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)
data['KMeans_Cluster'] = kmeans_labels

# Visualize K-Means Clusters
plt.figure(figsize=(8,6))
colors = ['red', 'blue', 'green', 'cyan', 'magenta']
for i in range(5):
    plt.scatter(X_scaled[kmeans_labels == i, 0], X_scaled[kmeans_labels == i, 1],
                s=50, c=colors[i], label=f'Cluster {i+1}')

plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=200, c='yellow', label='Centroids', edgecolor='black')
plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.title('K-Means Customer Segments')
plt.legend()
plt.show()

# Analyze average income and spending per K-Means cluster
kmeans_summary = data.groupby('KMeans_Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()
print("\nK-Means Cluster Averages:")
print(kmeans_summary)

#DBSCAN Clustering

dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_scaled)
data['DBSCAN_Cluster'] = dbscan_labels

# Visualize DBSCAN Clusters
plt.figure(figsize=(8,6))
unique_labels = set(dbscan_labels)
colors = [plt.cm.Spectral(float(i) / len(unique_labels)) for i in range(len(unique_labels))]
for label, color in zip(unique_labels, colors):
    plt.scatter(X_scaled[dbscan_labels == label, 0], X_scaled[dbscan_labels == label, 1],
                s=50, c=[color], label=f'Cluster {label}')

plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.title('DBSCAN Customer Segments')
plt.legend()
plt.show()

# Analyze average income and spending per DBSCAN cluster (ignore noise: label -1)
dbscan_summary = data[data['DBSCAN_Cluster'] != -1].groupby('DBSCAN_Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()
print("\nDBSCAN Cluster Averages (excluding noise):")
print(dbscan_summary)
