#The code for Figure 8 and Figure 9

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# Read data from Excel files
df_x = pd.read_excel('data1.xlsx')
df_y = pd.read_excel('data2.xlsx')

# Extract trajectories
trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

# Combine all trajectories for global statistics
all_xy = np.vstack([np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)])
global_mean = np.mean(all_xy, axis=0)
global_scale = np.std(all_xy)

# Normalize individual trajectories
trajectories = [np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)]
trajectories = [(traj - global_mean) / global_scale for traj in trajectories]
trajectories = trajectories[9:-10]  # Omit the first 9 and last 10 trajectories

# Interpolate trajectories to maximum length
max_length = max(len(traj) for traj in trajectories)
x_new = np.linspace(0, 1, max_length)
interpolated_trajectories = []
for traj in trajectories:
    x = np.linspace(0, 1, len(traj))
    interp_x = np.interp(x_new, x, traj[:, 0])
    interp_y = np.interp(x_new, x, traj[:, 1])
    interpolated_trajectories.append(np.column_stack((interp_x, interp_y)))

# Extract initial positions for clustering
initial_positions_existing = np.array([traj[0] for traj in interpolated_trajectories])

# Determine optimal eps and min_samples for DBSCAN
print("\nSearching for the optimal values for ε and min_samples for DBSCAN...")
eps_range = np.arange(0.1, 1.1, 0.1)  # Test eps from 0.1 to 1.0 in steps of 0.1
min_samples_range = range(1, 6)  # Test min_samples from 1 to 5
dbscan_scores = []

# Assume eps_range, min_samples_range, and initial_positions_existing are defined
eps_range = np.arange(0.1, 1.1, 0.1)
min_samples_range = range(1, 6)
dbscan_scores = []

for eps in eps_range:
    for min_samples in min_samples_range:
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(initial_positions_existing)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)  # Number of clusters (excluding noise)
        n_noise = list(labels).count(-1)  # Number of noise points
        # Only compute Silhouette Score if there are at least 2 clusters and not all points are noise
        if n_clusters > 1 and n_noise < len(initial_positions_existing):
            score = silhouette_score(initial_positions_existing, labels)
            dbscan_scores.append((eps, min_samples, score, n_clusters, n_noise))
        else:
            dbscan_scores.append((eps, min_samples, -1, n_clusters, n_noise))

# Select the best eps and min_samples based on the highest Silhouette Score
best_params = max(dbscan_scores, key=lambda x: x[2])
eps_dbscan, min_samples_dbscan, best_score, best_n_clusters, best_n_noise = best_params

# Print optimal values
print(f"Optimal ε: {eps_dbscan}")
print(f"min_samples: {min_samples_dbscan}")

# Plot Silhouette Scores for different eps and min_samples
plt.figure(figsize=(12, 8))
for min_samples in min_samples_range:
    scores = [score for eps, ms, score, _, _ in dbscan_scores if ms == min_samples]
    plt.plot(eps_range, scores, marker='o', markersize=10, linewidth=2.5, label=f'min_samples={min_samples}')
plt.axvline(x=eps_dbscan, color='r', linestyle='--', linewidth=2, label=f'Optimal ε: {eps_dbscan}')
#plt.title("Silhouette Score vs eps for Different min_samples (DBSCAN)")
plt.xlabel('ε', fontsize=22, fontweight='bold')
plt.ylabel("Silhouette Score", fontsize=22, fontweight='bold')
plt.grid(True)
plt.legend(fontsize=22)
plt.xticks(fontsize=22, fontweight='bold')
plt.yticks(fontsize=22, fontweight='bold')
plt.legend()
plt.show()

  # Apply DBSCAN with optimal parameters and plot results
dbscan = DBSCAN(eps=eps_dbscan, min_samples=min_samples_dbscan)
dbscan.fit(initial_positions_existing)
plt.figure(figsize=(8, 6))
scatter = plt.scatter(initial_positions_existing[:, 0], initial_positions_existing[:, 1],
                        c=dbscan.labels_, cmap='viridis', s=50, alpha=0.7)
plt.colorbar(scatter, label='Cluster Label')
plt.title(f"DBSCAN Clustering (ε={eps_dbscan}, min_samples={min_samples_dbscan})")
plt.xlabel("x (mm)",fontsize=14,fontweight='bold')
plt.ylabel("y (mm)",fontsize=14,fontweight='bold')
plt.xticks( fontsize=14,fontweight='bold')
plt.yticks(fontsize=14,fontweight='bold')
plt.gca().set_aspect('equal', adjustable='box')
plt.show()