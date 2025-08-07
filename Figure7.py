# -*- coding: utf-8 -*-
"""
Created on Fri Aug  1 13:13:53 2025

@author: 40723
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Jul 16 10:22:45 2025

@author: 40723
"""

# -*- coding: utf-8 -*-
"""
Created on Mon Feb 24 13:48:19 2025

@author: 40723
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

# Read data from Excel files
file_path_x = 'data1.xlsx'
file_path_y = 'data2.xlsx'
df_x = pd.read_excel(file_path_x)
df_y = pd.read_excel(file_path_y)

# Assume each column represents a trajectory
trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

# Combine all trajectories for global statistics
all_xy = np.vstack([np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)])
global_mean = np.mean(all_xy, axis=0)
global_scale = np.std(all_xy)

# Normalize individual trajectories with vectorization
trajectories = [np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)]
trajectories = [(traj - global_mean) / global_scale for traj in trajectories]
trajectories = trajectories[9:-10]  # Omit the first 9 and last 10 trajectories

# Interpolate trajectories with vectorization
max_length = max(len(traj) for traj in trajectories)
x_new = np.linspace(0, 1, max_length)
interpolated_trajectories = []
for traj in trajectories:
    x = np.linspace(0, 1, len(traj))
    interp_x = np.interp(x_new, x, traj[:, 0])
    interp_y = np.interp(x_new, x, traj[:, 1])
    interpolated_trajectories.append(np.column_stack((interp_x, interp_y)))


# Optimized functions for calculating trajectory features
def calculate_length(traj):
    diffs = np.diff(traj, axis=0)
    return np.sum(np.sqrt(np.sum(diffs**2, axis=1)))

def calculate_curvature(traj):
    diffs = np.diff(traj, axis=0)
    angles = np.arctan2(diffs[1:, 1], diffs[1:, 0]) - np.arctan2(diffs[:-1, 1], diffs[:-1, 0])
    return np.sum(np.abs(angles))

def calculate_deviation_from_circle(traj):
    center = np.mean(traj, axis=0)
    radius = np.mean(np.sqrt(np.sum((traj - center)**2, axis=1)))
    return np.mean((np.sqrt(np.sum((traj - center)**2, axis=1)) - radius)**2)

def calculate_smoothness(traj):
    dx = np.diff(traj[:, 0])
    dy = np.diff(traj[:, 1])
    angles = np.arctan2(dy, dx)
    angle_changes = np.abs(np.diff(angles))
    return np.mean(angle_changes) if len(angle_changes) > 0 else 0

def calculate_speed(traj):
    diffs = np.diff(traj, axis=0)
    distances = np.sqrt(np.sum(diffs**2, axis=1))
    return np.mean(distances)  # Removed time interval adjustment

def calculate_acceleration(traj):
    diffs = np.diff(traj, axis=0)
    distances = np.sqrt(np.sum(diffs**2, axis=1))
    accelerations = np.diff(distances)
    return np.mean(np.abs(accelerations))  

def calculate_distance_to_reference(traj, reference_point):
    return np.mean(np.sqrt(np.sum((traj - reference_point)**2, axis=1)))

def calculate_direction_changes(traj):
    diffs = np.diff(traj, axis=0)
    angles = np.arctan2(diffs[:, 1], diffs[:, 0])
    return np.sum(np.abs(np.diff(angles))) / len(traj)

def calculate_symmetry(traj):
    center = np.mean(traj, axis=0)
    return np.var(np.sqrt(np.sum((traj - center)**2, axis=1)))

# Calculate features for all interpolated trajectories
reference_point = np.array([0, 0])  # Define reference point before calculation
feature_funcs = [calculate_length, calculate_curvature, calculate_deviation_from_circle, calculate_smoothness,
                 calculate_speed, calculate_acceleration, lambda traj: calculate_distance_to_reference(traj, reference_point),
                 calculate_direction_changes, calculate_symmetry]
feature_names = ['length', 'curvature', 'deviation', 'smoothness', 'velocity', 'acceleration', 'distance_to_reference',
                 'direction', 'symmetry']
features = {}
for name, func in zip(feature_names, feature_funcs):
    features[name] = np.array([func(traj) for traj in interpolated_trajectories])
    print(f"Debug - {name} values: {features[name][:5]}")  # Debug output for feature values

# Standardize the data
scaler = StandardScaler()
features_scaled = {name: scaler.fit_transform(np.array(values).reshape(-1, 1)) for name, values in features.items()}

# Apply K-means and calculate metrics
num_clusters = 3
silhouette_scores = {}  # Initialize dictionary for Silhouette Scores
davies_bouldin_scores = {}  # Initialize dictionary for Davies-Bouldin Scores
for name, data in features_scaled.items():
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)
    sil_score = silhouette_score(data, labels)
    db_score = davies_bouldin_score(data, labels)
    silhouette_scores[name] = sil_score  # Store Silhouette Score
    davies_bouldin_scores[name] = db_score  # Store Davies-Bouldin Score
    print(f"Feature: {name} | Clusters: {num_clusters} | Silhouette Score: {sil_score:.4f} | Davies-Bouldin Score: {db_score:.4f}")

# Calculate influence of each feature using permutation importance with fixed seed
def calculate_permutation_importance(data_scaled, feature_names, n_repeats=10):  # Increased repeats for stability
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    kmeans.fit(data_scaled)
    baseline_score = silhouette_score(data_scaled, kmeans.labels_)
    importance = np.zeros(len(feature_names))
    for i in range(len(feature_names)):
        temp_data = data_scaled.copy()
        # Set a fixed seed for each feature permutation
        np.random.seed(42 + i)  # Unique seed per feature
        scores = np.array([silhouette_score(temp_data.copy(), kmeans.labels_) for _ in range(n_repeats)])
        np.random.seed(42 + i)  # Reset seed for consistency
        np.random.shuffle(temp_data[:, i])
        permuted_scores = np.array([silhouette_score(temp_data.copy(), kmeans.labels_) for _ in range(n_repeats)])
        importance[i] = max(0.001, np.mean(scores) - np.mean(permuted_scores))
    return dict(zip(feature_names, importance))

all_features = np.hstack(list(features_scaled.values()))
feature_importance = calculate_permutation_importance(all_features, feature_names)

# Normalize to sum to 100%
total_importance = sum(feature_importance.values())
normalized_contributions = {k: v / total_importance * 100 for k, v in feature_importance.items()}

# Print normalized contributions
print("Normalized contributions to prediction (summing to 100%):")
for feature, contrib in normalized_contributions.items():
    print(f"{feature}: {contrib:.2f}%")

# Identify the most critical features
most_critical = max(normalized_contributions.items(), key=lambda x: x[1])
print(f"Most critical feature: {most_critical[0]} with contribution {most_critical[1]:.2f}%")

# Assess impact of feature choice on predictability
def assess_predictability_impact(features_scaled, feature_names, critical_features=['length', 'velocity', 'distance_to_reference'], num_clusters=3):
    full_features = np.hstack([features_scaled[fn] for fn in feature_names])
    kmeans_full = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    kmeans_full.fit(full_features)
    full_silhouette = silhouette_score(full_features, kmeans_full.labels_)
    
    subset_features = np.hstack([features_scaled[fn] for fn in critical_features])
    kmeans_subset = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    kmeans_subset.fit(subset_features)
    subset_silhouette = silhouette_score(subset_features, kmeans_subset.labels_)
    
    impact = full_silhouette - subset_silhouette
    efficiency_gain = 1 - len(subset_features[0]) / len(full_features[0]) if len(full_features[0]) > 0 else 0
    return full_silhouette, subset_silhouette, impact, efficiency_gain

full_silhouette, subset_silhouette, predictability_impact, efficiency_gain = assess_predictability_impact(features_scaled, feature_names)
print(f"Full model Silhouette Score: {full_silhouette:.4f}")
print(f"Subset model (length, velocity, distance_to_reference) Silhouette Score: {subset_silhouette:.4f}")
print(f"Predictability impact (loss when omitting features): {predictability_impact:.4f}")
print(f"Efficiency gain with subset: {efficiency_gain*100:.2f}%")

# Plotting

plt.figure(figsize=(10, 5))
plt.bar(normalized_contributions.keys(), normalized_contributions.values(), color='skyblue')
#plt.title("Influence of Features on K-means Clustering")
plt.xlabel("Feature", fontsize=20, fontweight='bold')
plt.ylabel("Contribution (%)", fontsize=20, fontweight='bold')
# Replace 'distance_to_reference' with 'reference' in x-axis labels
plt.xticks(range(len(normalized_contributions)), [name if name != 'distance_to_reference' else 'reference' for name in normalized_contributions.keys()], rotation=45, fontsize=14, fontweight='bold')
plt.yticks(fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar(silhouette_scores.keys(), silhouette_scores.values(), color='blue', alpha=0.7)
ax1.set_title("Silhouette Scores for Features")
ax1.set_ylabel("Silhouette Score")
ax1.set_xlabel("Feature")
ax1.set_xticks(range(len(silhouette_scores)))
ax1.set_xticklabels([name if name != 'distance_to_reference' else 'reference' for name in silhouette_scores.keys()], rotation=45, fontsize=12, fontweight='bold')
ax1.tick_params(axis='x', labelsize=12)

ax2.bar(davies_bouldin_scores.keys(), davies_bouldin_scores.values(), color='red', alpha=0.7)
ax2.set_title("Davies-Bouldin Scores for Features")
ax2.set_ylabel("Davies-Bouldin Score")
ax2.set_xlabel("Feature")
ax2.set_xticks(range(len(davies_bouldin_scores)))
ax2.set_xticklabels([name if name != 'distance_to_reference' else 'reference' for name in davies_bouldin_scores.keys()], rotation=45, fontsize=12, fontweight='bold')
ax2.tick_params(axis='x', labelsize=12)

plt.tight_layout()
plt.show()