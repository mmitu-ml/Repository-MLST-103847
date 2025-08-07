#the code for Figure 10

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import silhouette_score
import os


# Define interpolation
def interpolate_trajectory(traj, target_length=1425):
    if len(traj) == target_length:
        return traj
    x = np.linspace(0, 1, len(traj))
    x_new = np.linspace(0, 1, target_length)
    if traj.ndim == 1:
        return np.interp(x_new, x, traj)
    else:
        return np.column_stack([np.interp(x_new, x, traj[:, i]) for i in range(traj.shape[1])])

def calculate_mse(predicted, real, target_length=1425):
    predicted = interpolate_trajectory(predicted, target_length)
    real = interpolate_trajectory(real, target_length)
    return np.mean((predicted - real) ** 2)

def calculate_euclidean_distance(predicted, real, target_length=1425):
    predicted = interpolate_trajectory(predicted, target_length)
    real = interpolate_trajectory(real, target_length)
    return np.mean(np.sqrt(np.sum((predicted - real) ** 2, axis=1)))

# Read data from Excel files
file_path_x = 'data1.xlsx'
file_path_y = 'data2.xlsx'
df_x = pd.read_excel(file_path_x)
df_y = pd.read_excel(file_path_y)

# Extract and interpolate trajectories
trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

all_xy = np.vstack([np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)])

global_mean = np.mean(all_xy, axis=0)
global_scale = np.std(all_xy)

trajectories = []
for x, y in zip(trajectories_x, trajectories_y):
    xy = np.column_stack((x, y))
    xy_normalized = (xy - global_mean) / global_scale
    trajectories.append(xy_normalized)

max_length = max(len(traj) for traj in trajectories)
interpolated_trajectories = []
for traj in trajectories:
    x = np.linspace(0, 1, len(traj))
    x_new = np.linspace(0, 1, max_length)
    traj_interpolated = np.column_stack([np.interp(x_new, x, traj[:, i]) for i in range(traj.shape[1])])
    interpolated_trajectories.append(traj_interpolated)

n_trajectories = len(interpolated_trajectories)
initial_positions_existing = np.array([traj[0] for traj in interpolated_trajectories])

print("\nSearching the optimal number of clusters for Hierarchical Clustering...")
silhouette_scores = []
cluster_range = range(2, 21)
for n_clusters in cluster_range:
        Z = linkage(initial_positions_existing, method='ward')
        clusters = fcluster(Z, t=n_clusters, criterion='maxclust')
        if len(np.unique(clusters)) > 1:
            score = silhouette_score(initial_positions_existing, clusters)
            silhouette_scores.append((n_clusters, score))
        else:
            silhouette_scores.append((n_clusters, -1))

best_n_clusters_hierarchical = max(silhouette_scores, key=lambda x: x[1])[0]
print(f"The optimal number of clusters for Hierarchical Clustering (based on Silhouette Score): {best_n_clusters_hierarchical}")
n_clusters_hierarchical = best_n_clusters_hierarchical

# Plot Silhouette Scores for Hierarchical Clustering
plt.figure(figsize=(10, 6))
cluster_counts, scores = zip(*silhouette_scores)
plt.plot(cluster_counts, scores, marker='o', linestyle='-', color='b')
plt.axvline(x=best_n_clusters_hierarchical, color='r', linestyle='--', label=f'Optimal Clusters: {best_n_clusters_hierarchical}')
#plt.title("Silhouette Score vs Number of Clusters for Hierarchical Clustering")
plt.xlabel("Number of Clusters",fontsize=14,fontweight='bold')
plt.ylabel("Silhouette Score",fontsize=14,fontweight='bold')
plt.xticks(fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.grid(True)
plt.legend()
plt.show()

# Construim dendrograma
Z = linkage(initial_positions_existing, method='ward')
plt.figure(figsize=(10, 7))
plt.title("Hierarchical Clustering Dendogram")
dendrogram(Z)
plt.xlabel("Trajectory")
plt.ylabel("Distance")
plt.show()  