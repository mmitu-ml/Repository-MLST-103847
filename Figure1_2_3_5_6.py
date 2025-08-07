#The code for Figures 1,2,3,5,6
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Set environment variable to avoid KMeans memory leak on Windows with MKL
os.environ["OMP_NUM_THREADS"] = "1"

# Reading data from Excel files
file_path_x = 'data1.xlsx'
file_path_y = 'data2.xlsx'
df_x = pd.read_excel(file_path_x)
df_y = pd.read_excel(file_path_y)
df_x = df_x.iloc[:, 9:-10]
df_y = df_y.iloc[:, 9:-10]

# Assume each column represents a trajectory
trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

# Combine all trajectories to calculate global statistics
all_xy = np.vstack([np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)])

# Calculate global mean and standard deviation
global_mean = np.mean(all_xy, axis=0)  # Mean for each axis (x, y)
global_scale = np.std(all_xy)          # Global standard deviation (scalar)

# Normalize individual trajectories
trajectories = []
for x, y in zip(trajectories_x, trajectories_y):
    xy = np.column_stack((x, y))
    xy_normalized = (xy - global_mean) / global_scale
    trajectories.append(xy_normalized)

# the first 9 and last 10 trajectories are reserved for prediction validation.
#trajectories = trajectories[9:-10]

# Interpolate trajectories to have the same length
max_length = max(len(traj) for traj in trajectories)
interpolated_trajectories = []
for traj in trajectories:
    x = np.linspace(0, 1, len(traj))
    x_new = np.linspace(0, 1, max_length)
    traj_interpolated = np.column_stack([np.interp(x_new, x, traj[:, i]) for i in range(traj.shape[1])])
    interpolated_trajectories.append(traj_interpolated)

# Plotting trajectories 
fig = plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
for x, y in zip(trajectories_x[0:9], trajectories_y[0:9]):
    plt.plot(x, y, alpha=0.5, linewidth=2)
plt.title("11 KeV", fontsize=24, fontweight='bold')
plt.xlabel("x(mm)", fontsize=20, fontweight='bold')
plt.ylabel("y(mm)", fontsize=20, fontweight='bold')
plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')

plt.subplot(1, 3, 2)
for x, y in zip(trajectories_x[9:18], trajectories_y[9:18]):
    plt.plot(x, y, alpha=0.5, linewidth=2)
plt.title("12 KeV", fontsize=24, fontweight='bold')
plt.xlabel("x(mm)", fontsize=20, fontweight='bold')
plt.ylabel("y(mm)", fontsize=20, fontweight='bold')
plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')

plt.subplot(1, 3, 3)
for x, y in zip(trajectories_x[18:27], trajectories_y[18:27]):
    plt.plot(x, y, alpha=0.5, linewidth=2)
plt.title("13 KeV", fontsize=24, fontweight='bold')
plt.xlabel("x(mm)", fontsize=20, fontweight='bold')
plt.ylabel("y(mm)", fontsize=20, fontweight='bold')
plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')

plt.tight_layout()
fig.subplots_adjust(top=0.85)
plt.show()

fig = plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
for x, y in zip(trajectories_x[27:37], trajectories_y[27:37]):
    plt.plot(x, y, alpha=0.5, linewidth=2)
plt.title("9 KeV", fontsize=24, fontweight='bold')
plt.xlabel("x(mm)", fontsize=20, fontweight='bold')
plt.ylabel("y(mm)", fontsize=20, fontweight='bold')
plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')

plt.subplot(1, 3, 2)
for x, y in zip(trajectories_x[37:47], trajectories_y[37:47]):
    plt.plot(x, y, alpha=0.5, linewidth=2)
plt.title("10 KeV", fontsize=24, fontweight='bold')
plt.xlabel("x(mm)", fontsize=20, fontweight='bold')
plt.ylabel("y(mm)", fontsize=20, fontweight='bold')
plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')

plt.subplot(1, 3, 3)
for x, y in zip(trajectories_x[47:57], trajectories_y[47:57]):
    plt.plot(x, y, alpha=0.5, linewidth=2)
plt.title("11 KeV", fontsize=24, fontweight='bold')
plt.xlabel("x(mm)", fontsize=20, fontweight='bold')
plt.ylabel("y(mm)", fontsize=20, fontweight='bold')
plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
    label.set_fontweight('bold')

plt.tight_layout()
fig.subplots_adjust(top=0.85)
plt.show()


# Function to calculate the total length of a trajectory
def calculate_length(traj):
    return np.sum(np.sqrt(np.diff(traj[:, 0])**2 + np.diff(traj[:, 1])**2))

# Function to calculate the total curvature of a trajectory
def calculate_curvature(traj):
    return np.sum(np.abs(np.diff(np.arctan2(np.diff(traj[:, 1]), np.diff(traj[:, 0])))))

# Function to calculate the deviation from a circular path
# def calculate_deviation_from_circle(traj):
#     center = np.mean(traj, axis=0)
#     radius = np.mean(np.sqrt((traj[:, 0] - center[0])**2 + (traj[:, 1] - center[1])**2))
#     mse = np.mean((np.sqrt((traj[:, 0] - center[0])**2 + (traj[:, 1] - center[1])**2) - radius)**2)
#     return mse

def calculate_deviation_from_circle(traj):
    center = np.mean(traj, axis=0)
    radius = np.mean(np.sqrt(np.sum((traj - center)**2, axis=1)))
    return np.mean((np.sqrt(np.sum((traj - center)**2, axis=1)) - radius)**2)

# Function to calculate the smoothness of a trajectory based on angle changes
def calculate_smoothness(traj):
    dx = np.diff(traj[:, 0])
    dy = np.diff(traj[:, 1])
    angles = np.arctan2(dy, dx)
    angle_changes = np.abs(np.diff(angles))
    return np.mean(angle_changes) if len(angle_changes) > 0 else 0

# Function to calculate the average speed of a trajectory
def calculate_speed(traj):
    distances = np.sqrt(np.diff(traj[:, 0])**2 + np.diff(traj[:, 1])**2)
    return np.mean(distances)

# Function to calculate the average acceleration of a trajectory
def calculate_acceleration(traj):
    distances = np.sqrt(np.diff(traj[:, 0])**2 + np.diff(traj[:, 1])**2)
    accelerations = np.diff(distances)
    return np.mean(np.abs(accelerations))

# Function to calculate the average distance to a reference point
def calculate_distance_to_reference(traj, reference_point):
    distances = np.sqrt((traj[:, 0] - reference_point[0])**2 + (traj[:, 1] - reference_point[1])**2)
    return np.mean(distances)

# Function to calculate the total direction changes in a trajectory
def calculate_direction_changes(traj):
    angles = np.arctan2(np.diff(traj[:, 1]), np.diff(traj[:, 0]))
    direction_changes = np.sum(np.abs(np.diff(angles)))
    return direction_changes

# Function to calculate the symmetry of a trajectory based on variance of distances
def calculate_symmetry(traj):
    center = np.mean(traj, axis=0)
    distances = np.sqrt((traj[:, 0] - center[0])**2 + (traj[:, 1] - center[1])**2)
    return np.var(distances)

# Function to calculate the duration of a trajectory
def calculate_duration(traj, time_interval=1):
    return len(traj) * time_interval

lengths = [calculate_length(traj) for traj in interpolated_trajectories]
curvatures = [calculate_curvature(traj) for traj in interpolated_trajectories]
deviations_from_circle = [calculate_deviation_from_circle(traj) for traj in interpolated_trajectories]
smoothnesses = [calculate_smoothness(traj) for traj in interpolated_trajectories]
speeds = [calculate_speed(traj) for traj in interpolated_trajectories]
accelerations = [calculate_acceleration(traj) for traj in interpolated_trajectories]
reference_point = np.array([0, 0])
distances_to_reference = [calculate_distance_to_reference(traj, reference_point) for traj in interpolated_trajectories]
direction_changes = [calculate_direction_changes(traj) for traj in interpolated_trajectories]
symmetries = [calculate_symmetry(traj) for traj in interpolated_trajectories]
durations = [calculate_duration(traj) for traj in interpolated_trajectories]

features = {
    'length': lengths,
    'curvature': curvatures,
    'deviation': deviations_from_circle,
    'smoothness': smoothnesses,
    'velocity': speeds,
    'acceleration': accelerations,
    'distance_to_reference': distances_to_reference,
    'direction': direction_changes,
    'symmetry': symmetries
}
feature_names = ['length', 'curvature', 'deviation', 'smoothness', 'velocity', 'acceleration', 'distance_to_reference',
                 'direction', 'symmetry']

def apply_kmeans(features, num_clusters=3):
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    kmeans.fit(features)
    labels = kmeans.labels_
    return labels

def calculate_internal_validation_metrics(data_scaled, labels):
    sil_score = silhouette_score(data_scaled, labels)
    db_score = davies_bouldin_score(data_scaled, labels)
    return sil_score, db_score

feature_list = [
    (np.array(lengths).reshape(-1, 1), 'length'),
    (np.array(curvatures).reshape(-1, 1), 'curvature'),
    (np.array(deviations_from_circle).reshape(-1, 1), 'deviation'),
    (np.array(smoothnesses).reshape(-1, 1), 'smoothness'),
    (np.array(speeds).reshape(-1, 1), 'velocity'),
    (np.array(accelerations).reshape(-1, 1), 'acceleration'),
    (np.array(distances_to_reference).reshape(-1, 1), 'reference'),
    (np.array(direction_changes).reshape(-1, 1), 'direction'),
    (np.array(symmetries).reshape(-1, 1), 'symmetry')
]

labels_dict = {}
for features_array, feature_name in feature_list:
    labels = apply_kmeans(features_array)
    labels_dict[feature_name] = labels
    sil_score, db_score = calculate_internal_validation_metrics(features_array, labels)
    print(f"{feature_name} - Silhouette Score: {sil_score:.3f}, Davies-Bouldin Score: {db_score:.3f}")

num_clusters = 3
colors = ['r', 'g', 'b']

for features_array, feature_name in feature_list:
    labels = labels_dict[feature_name]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for cluster_idx in range(num_clusters):
        ax = axes[cluster_idx]
        cluster_indices = [j for j in range(len(interpolated_trajectories)) if labels[j] == cluster_idx]
        for idx in cluster_indices:
            ax.plot(interpolated_trajectories[idx][:, 0], interpolated_trajectories[idx][:, 1], color=colors[cluster_idx], alpha=0.5)
        ax.set_xlabel("x(mm)", fontsize=20, fontweight='bold')
        ax.set_ylabel("y(mm)", fontsize=20, fontweight='bold')
        ax.set_title(f'Cluster {cluster_idx + 1} - {feature_name}', fontsize=20, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
    plt.tight_layout()
    plt.show()

scaler = StandardScaler()
features_scaled = {key: scaler.fit_transform(np.array(values).reshape(-1, 1)) for key, values in features.items()}  # Fixed dictionary comprehension

num_clusters = 3
silhouette_scores = {}
davies_bouldin_scores = {}

for feature_name, data_scaled in features_scaled.items():
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    kmeans.fit(data_scaled)
    labels = kmeans.labels_
    
    sil_score, db_score = calculate_internal_validation_metrics(data_scaled, labels)
    silhouette_scores[feature_name] = sil_score
    davies_bouldin_scores[feature_name] = db_score
    print(f"Feature: {feature_name} | Clusters: {num_clusters} | Silhouette Score: {sil_score:.4f} | Davies-Bouldin Score: {db_score:.4f}")

# Revert to default bar width and spacing
features = list(silhouette_scores.keys())
bar_positions = np.arange(len(features))

fig, ax = plt.subplots(1, 2, figsize=(16, 8))

# Plot Silhouette Scores with wider bars
ax[0].bar(bar_positions, silhouette_scores.values(), color='blue', alpha=0.7)
ax[0].set_title("Silhouette Scores", fontsize=24, fontweight='bold')
ax[0].set_ylabel("Silhouette Score", fontsize=24, fontweight='bold')
ax[0].set_xticklabels([name if name != 'distance_to_reference' else 'reference' for name in silhouette_scores.keys()], rotation=45, fontsize=18, fontweight='bold')
#ax[0].set_xticklabels([name if name != 'distance_to_reference' else 'reference' for name in silhouette_scores.keys()], rotation=45)
ax[0].set_xlabel("Feature", fontsize=24, fontweight='bold')
ax[0].set_xticks(bar_positions)
#ax[0].set_xticklabels(features, rotation=45)
ax[0].tick_params(axis='x', labelsize=16)
ax[0].tick_params(axis='y', labelsize=18, rotation=0)
for label in ax[0].get_xticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(18)
    label.set_ha('center')
for label in ax[0].get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(18)

# Plot Davies-Bouldin Scores with wider bars
ax[1].bar(bar_positions, davies_bouldin_scores.values(), color='red', alpha=0.7)
ax[1].set_title("Davies-Bouldin Scores", fontsize=24, fontweight='bold')
ax[1].set_ylabel("Davies-Bouldin Score", fontsize=24, fontweight='bold')

ax[1].set_xlabel("Feature", fontsize=24, fontweight='bold')
ax[1].set_ylim(0, max(davies_bouldin_scores.values()) * 1.1)
ax[1].set_xticks(bar_positions)
ax[1].set_xticklabels([name if name != 'distance_to_reference' else 'reference' for name in davies_bouldin_scores.keys()], rotation=45,  fontsize=18, fontweight='bold')
ax[1].tick_params(axis='x', labelsize=16)
ax[1].tick_params(axis='y', labelsize=18, rotation=0)
for label in ax[1].get_xticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(18)
    label.set_ha('center')
for label in ax[1].get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(18)

plt.tight_layout(pad=3.0)
plt.show()

# Function for calculating internal validation metrics
def calculate_internal_validation_metrics(data_scaled, labels):
    sil_score = silhouette_score(data_scaled, labels) if len(np.unique(labels)) > 1 else -1
    db_score = davies_bouldin_score(data_scaled, labels) if len(np.unique(labels)) > 1 else float('inf')
    return sil_score, db_score

# Function for applying K-means and calculating metrics
def evaluate_clusters(features, feature_name, trajectories, n_clusters_range=[2, 3, 4]):
    results = {'Feature': [], 'Number of Clusters': [], 'Silhouette Score': [], 'Davies-Bouldin Score': []}
    
    for k in n_clusters_range:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(features)
        labels = kmeans.labels_
        
        # Calculate metrics
        sil_score, db_score = calculate_internal_validation_metrics(features, labels)
        
        # Store results
        results['Feature'].append(feature_name)
        results['Number of Clusters'].append(k)
        results['Silhouette Score'].append(sil_score)
        results['Davies-Bouldin Score'].append(db_score)
    
    return results

# Function for plotting clusters (optional, if you want to see clusters for a specific k)
def plot_clusters(features, feature_name, trajectories, num_clusters=3):
    kmeans = KMeans(n_clusters=num_clusters, random_state=42)
    kmeans.fit(features)
    labels = kmeans.labels_
    colors = ['r', 'g', 'b', 'c', 'm']  # Extended for more clusters
    fig, ax = plt.subplots(figsize=(8, 5))
    for i in range(num_clusters):
        cluster_indices = [j for j in range(len(trajectories)) if labels[j] == i]
        for idx in cluster_indices:
            ax.plot(trajectories[idx][:, 0], trajectories[idx][:, 1], color=colors[i % len(colors)], alpha=0.5)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(f'Cluster {num_clusters} - {feature_name}')
    plt.tight_layout()
    plt.show()

# Storage of all scores in a DataFrame
all_results = {
    'Feature': [],
    'Number of Clusters': [],
    'Silhouette Score': [],
    'Davies-Bouldin Score': []
}

# Application of analysis for each feature
feature_list = [
    (np.array(lengths).reshape(-1, 1), 'length'),
    (np.array(curvatures).reshape(-1, 1), 'curvature'),
    (np.array(deviations_from_circle).reshape(-1, 1), 'deviation'),
    (np.array(smoothnesses).reshape(-1, 1), 'smoothness'),
    (np.array(speeds).reshape(-1, 1), 'velocity'),
    (np.array(accelerations).reshape(-1, 1), 'acceleration'),
    (np.array(distances_to_reference).reshape(-1, 1), 'distance_to_reference'),
    (np.array(direction_changes).reshape(-1, 1), 'direction_change_frequency'),
    (np.array(symmetries).reshape(-1, 1), 'symmetry')
]

for features_array, feature_name in feature_list:
    print(f"\nAnalysis for {feature_name}:")
    
    # Evaluate scores for k=2, 3, 4
    results = evaluate_clusters(features_array, feature_name, interpolated_trajectories, n_clusters_range=[2, 3, 4])
    
    # Add results to the global DataFrame
    for i in range(len(results['Feature'])):
        all_results['Feature'].append(results['Feature'][i])
        all_results['Number of Clusters'].append(results['Number of Clusters'][i])
        all_results['Silhouette Score'].append(results['Silhouette Score'][i])
        all_results['Davies-Bouldin Score'].append(results['Davies-Bouldin Score'][i])
    
    # Display partial results (optional)
    print(f"Results for {feature_name}:")
    print(pd.DataFrame(results).to_string(index=False))

# Create and display the final table with all scores
final_df = pd.DataFrame(all_results)
print("\nComplete table with Silhouette and Davies-Bouldin Scores for k=2, 3, 4:")
print(final_df.to_string(index=False))

