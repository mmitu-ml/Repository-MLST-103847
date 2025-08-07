#the code for Figures 12,13,14,15,16,17,18,19

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score

# Set the global seed for NumPy
np.random.seed(42)

# Functions for calculating characteristics and comparison metrics
def interpolate_trajectory(traj, target_length=1425):
    """Interpolate a trajectory to a target length using linear interpolation."""
    if len(traj) == target_length:
        return traj
    x = np.linspace(0, 1, len(traj))
    x_new = np.linspace(0, 1, target_length)
    if traj.ndim == 1:  # if is a vector 1D (X sau Y)
        return np.interp(x_new, x, traj)
    else:  # if is 2D (X, Y)
        return np.column_stack([np.interp(x_new, x, traj[:, i]) for i in range(traj.shape[1])])

def calculate_mse(predicted, real, target_length=1425):
    """Calculate the mean square error (MSE) between two trajectories, with interpolation."""
    predicted = interpolate_trajectory(predicted, target_length)
    real = interpolate_trajectory(real, target_length)
    return np.mean((predicted - real) ** 2)

def calculate_euclidean_distance(predicted, real, target_length=1425):
    """Calculate the average Euclidean distance between two trajectories, with interpolation."""
    predicted = interpolate_trajectory(predicted, target_length)
    real = interpolate_trajectory(real, target_length)
    return np.mean(np.sqrt(np.sum((predicted - real) ** 2, axis=1)))

# Reading data from Excel files
file_path_x = 'data1.xlsx'
file_path_y = 'data2.xlsx'
df_x = pd.read_excel(file_path_x)
df_y = pd.read_excel(file_path_y)

trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

# We combine all trajectories to calculate global statistics.
all_xy = np.vstack([np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)])

# the mean and global standard deviation
global_mean = np.mean(all_xy, axis=0)  # mean deviation (x, y)
global_scale = np.std(all_xy)          # global standard deviation (scalar)

# Normalization
trajectories = []
for x, y in zip(trajectories_x, trajectories_y):
    xy = np.column_stack((x, y))
    xy_normalized = (xy - global_mean) / global_scale
    trajectories.append(xy_normalized)

# Interpolation
max_length = max(len(traj) for traj in trajectories)
interpolated_trajectories = []
for traj in trajectories:
    x = np.linspace(0, 1, len(traj))
    x_new = np.linspace(0, 1, max_length)
    traj_interpolated = np.column_stack([np.interp(x_new, x, traj[:, i]) for i in range(traj.shape[1])])
    interpolated_trajectories.append(traj_interpolated)

# Labels (76)
n_trajectories = len(interpolated_trajectories)
labels = []
labels.extend(['11 keV'] * 9)
labels.extend(['12 keV'] * 9)
labels.extend(['13 keV'] * 9)
labels.extend(['9 keV'] * 10)
labels.extend(['10 keV'] * 10)
labels.extend(['11 keV'] * 10)
labels.extend(['nespecificat'] * (n_trajectories - 57))


assert len(labels) == n_trajectories, f"Lungimea etichetelor ({len(labels)}) nu corespunde numărului de traiectorii ({n_trajectories})"


# K-means, DBSCAN and Hierarchical Clustering
initial_x_path = 'initial_positions_x.xlsx' #initial position from testing data
initial_y_path = 'initial_positions_y.xlsx'
real_data_x_path = 'real_data_x.xlsx'
real_data_y_path = 'real_data_y.xlsx'

try:
    #  Reading initial positions and testing data
    initial_x = pd.read_excel(initial_x_path, header=None).values.flatten()
    initial_y = pd.read_excel(initial_y_path, header=None).values.flatten()
    if len(initial_x) != 19 or len(initial_y) != 19:
        raise ValueError(f"The initial_positions files must contain 19 values, but they have {len(initial_x)} (X) and {len(initial_y)} (Y)")

    real_df_x = pd.read_excel(real_data_x_path)
    real_df_y = pd.read_excel(real_data_y_path)
    if real_df_x.shape[1] != 19 or real_df_y.shape[1] != 19:
        raise ValueError(f"FThe initial_positions files must contain 19 values, but they have {real_df_x.shape[1]} (X) and {real_df_y.shape[1]} (Y)")

    initial_positions = np.column_stack((initial_x, initial_y))
    n_pred_10kev = 9
    n_pred_12kev = 10

    # Normalization
    initial_positions_normalized = (initial_positions - global_mean) / global_scale

    # testing trajectories for 10 keV and 12 keV 
    real_trajectories_10kev_x = [real_df_x.iloc[:, i].dropna().values for i in range(9)]
    real_trajectories_10kev_y = [real_df_y.iloc[:, i].dropna().values for i in range(9)]
    real_trajectories_12kev_x = [real_df_x.iloc[:, i].dropna().values for i in range(9, 19)]
    real_trajectories_12kev_y = [real_df_y.iloc[:, i].dropna().values for i in range(9, 19)]

    real_trajectories_10kev = [np.column_stack((x, y)) for x, y in zip(real_trajectories_10kev_x, real_trajectories_10kev_y)]
    real_trajectories_12kev = [np.column_stack((x, y)) for x, y in zip(real_trajectories_12kev_x, real_trajectories_12kev_y)]

    initial_positions_existing = np.array([traj[0] for traj in interpolated_trajectories])

    # Parameters for K-means, DBSCAN and Hierarchical Clustering
    n_clusters_kmeans = 3  # Number of clusters K-means
    eps_dbscan = 0.4      # epsilon DBSCAN
    min_samples_dbscan = 3 # min_samples DBSCAN

    # Determining the optimal number of clusters for Hierarchical Clustering using Silhouette Score
    #print("\finding the optimal number of clusters for Hierarchical Clustering...")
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
            
    # find the number of clusters with the highest Silhouette score
    best_n_clusters_hierarchical = max(silhouette_scores, key=lambda x: x[1])[0]
    n_clusters_hierarchical = best_n_clusters_hierarchical

    # store predictions for K-means, DBSCAN, and Hierarchical Clustering.
    all_predicted_10kev_kmeans = [[] for _ in range(100)]
    all_predicted_12kev_kmeans = [[] for _ in range(100)]
    all_predicted_10kev_dbscan = [[] for _ in range(100)]
    all_predicted_12kev_dbscan = [[] for _ in range(100)]
    all_predicted_10kev_hierarchical = [[] for _ in range(100)]
    all_predicted_12kev_hierarchical = [[] for _ in range(100)]
    valid_random_states_kmeans = []
    valid_random_states_dbscan = []
    valid_random_states_hierarchical = []

    # Denormalization
    def denormalize_trajectory(traj_normalized):
        return traj_normalized * global_scale + global_mean

    # Predictions for 100 random_state
    for seed in range(1, 101):  # De la 1 la 100
        #print(f"\nprocess predictions for random_state = {seed}")

        # --- K-means ---
        kmeans = KMeans(n_clusters=n_clusters_kmeans, random_state=seed)
        kmeans.fit(initial_positions_existing)

        predicted_trajectories_10kev_kmeans = []
        predicted_trajectories_12kev_kmeans = []
        has_missing_trajectory_kmeans = False

        for i in range(n_pred_10kev + n_pred_12kev):
            initial_pos = initial_positions_normalized[i].reshape(1, -1)
        
            cluster = kmeans.predict(initial_pos)[0]
            cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                             if kmeans.labels_[j] == cluster]
            if not cluster_trajs:
                has_missing_trajectory_kmeans = True
                print(f"Avertisment K-means: Poziția {i} nu are traiectorii în clusterul {cluster} pentru random_state = {seed}")
                break

        if not has_missing_trajectory_kmeans:
            for i in range(n_pred_10kev + n_pred_12kev):
                initial_pos = initial_positions_normalized[i].reshape(1, -1)
                
                cluster = kmeans.predict(initial_pos)[0]
                cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                                 if kmeans.labels_[j] == cluster]
              
                traj_index = np.random.randint(len(cluster_trajs))  
                predicted_traj = cluster_trajs[traj_index]
                if i < n_pred_10kev:
                    predicted_trajectories_10kev_kmeans.append(predicted_traj)
                else:
                    predicted_trajectories_12kev_kmeans.append(predicted_traj)

            predicted_trajectories_10kev_denorm_kmeans = [denormalize_trajectory(traj) for traj in predicted_trajectories_10kev_kmeans]
            predicted_trajectories_12kev_denorm_kmeans = [denormalize_trajectory(traj) for traj in predicted_trajectories_12kev_kmeans]
            all_predicted_10kev_kmeans[seed - 1] = predicted_trajectories_10kev_denorm_kmeans
            all_predicted_12kev_kmeans[seed - 1] = predicted_trajectories_12kev_denorm_kmeans
            valid_random_states_kmeans.append(seed)

        # --- DBSCAN ---
        dbscan = DBSCAN(eps=eps_dbscan, min_samples=min_samples_dbscan)
        dbscan.fit(initial_positions_existing)

        predicted_trajectories_10kev_dbscan = []
        predicted_trajectories_12kev_dbscan = []
        has_missing_trajectory_dbscan = False

        for i in range(n_pred_10kev + n_pred_12kev):
            initial_pos = initial_positions_normalized[i].reshape(1, -1)
            combined_data = np.vstack([initial_positions_existing, initial_pos])
            cluster = dbscan.fit_predict(combined_data)[-1]
            if cluster == -1:
                has_missing_trajectory_dbscan = True
                print(f"DBSCAN warning: Position {i} is an outlier (-1) for random_state = {seed}")
                break
            cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                             if dbscan.labels_[j] == cluster]
            if not cluster_trajs:
                has_missing_trajectory_dbscan = True
                print(f"DBSCAN warning: Position {i} has no trajectories in cluster {cluster} for random_state = {seed}")
                break

        if not has_missing_trajectory_dbscan:
            for i in range(n_pred_10kev + n_pred_12kev):
                initial_pos = initial_positions_normalized[i].reshape(1, -1)
                combined_data = np.vstack([initial_positions_existing, initial_pos])
                cluster = dbscan.fit_predict(combined_data)[-1]
                cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                                 if dbscan.labels_[j] == cluster]
                np.random.seed(seed + i)  # Reset seed
                traj_index = np.random.randint(len(cluster_trajs))
                predicted_traj = cluster_trajs[traj_index]
                if i < n_pred_10kev:
                    predicted_trajectories_10kev_dbscan.append(predicted_traj)
                else:
                    predicted_trajectories_12kev_dbscan.append(predicted_traj)

            predicted_trajectories_10kev_denorm_dbscan = [denormalize_trajectory(traj) for traj in predicted_trajectories_10kev_dbscan]
            predicted_trajectories_12kev_denorm_dbscan = [denormalize_trajectory(traj) for traj in predicted_trajectories_12kev_dbscan]
            all_predicted_10kev_dbscan[seed - 1] = predicted_trajectories_10kev_denorm_dbscan
            all_predicted_12kev_dbscan[seed - 1] = predicted_trajectories_12kev_denorm_dbscan
            valid_random_states_dbscan.append(seed)

        # --- Hierarchical Clustering ---
        Z = linkage(initial_positions_existing, method='ward')
        clusters = fcluster(Z, t=n_clusters_hierarchical, criterion='maxclust')

        predicted_trajectories_10kev_hierarchical = []
        predicted_trajectories_12kev_hierarchical = []
        has_missing_trajectory_hierarchical = False

        for i in range(n_pred_10kev + n_pred_12kev):
            initial_pos = initial_positions_normalized[i].reshape(1, -1)
            combined_data = np.vstack([initial_positions_existing, initial_pos])
            Z_combined = linkage(combined_data, method='ward')
            cluster = fcluster(Z_combined, t=n_clusters_hierarchical, criterion='maxclust')[-1]
            cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                             if clusters[j] == cluster]
            if not cluster_trajs:
                has_missing_trajectory_hierarchical = True
                print(f"Hierarchical warning: Position {i} has no trajectories in cluster {cluster} for random_state = {seed}")
                break

        if not has_missing_trajectory_hierarchical:
            for i in range(n_pred_10kev + n_pred_12kev):
                initial_pos = initial_positions_normalized[i].reshape(1, -1)
                combined_data = np.vstack([initial_positions_existing, initial_pos])
                Z_combined = linkage(combined_data, method='ward')
                cluster = fcluster(Z_combined, t=n_clusters_hierarchical, criterion='maxclust')[-1]
                cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                                 if clusters[j] == cluster]
                np.random.seed(seed + i)  # Resetăm seed-ul pentru consistență
                traj_index = np.random.randint(len(cluster_trajs))
                predicted_traj = cluster_trajs[traj_index]
                if i < n_pred_10kev:
                    predicted_trajectories_10kev_hierarchical.append(predicted_traj)
                else:
                    predicted_trajectories_12kev_hierarchical.append(predicted_traj)

            predicted_trajectories_10kev_denorm_hierarchical = [denormalize_trajectory(traj) for traj in predicted_trajectories_10kev_hierarchical]
            predicted_trajectories_12kev_denorm_hierarchical = [denormalize_trajectory(traj) for traj in predicted_trajectories_12kev_hierarchical]
            all_predicted_10kev_hierarchical[seed - 1] = predicted_trajectories_10kev_denorm_hierarchical
            all_predicted_12kev_hierarchical[seed - 1] = predicted_trajectories_12kev_denorm_hierarchical
            valid_random_states_hierarchical.append(seed)

    # Plot predictions
    plots_per_row = 10  
    plots_per_figure = 50  

    # --- K-means: 10 keV ---
    n_valid_kmeans = len(valid_random_states_kmeans)
    if n_valid_kmeans > 0:
        n_plots = (n_valid_kmeans + plots_per_figure - 1) // plots_per_figure
        for plot_idx in range(n_plots):
            start_idx = plot_idx * plots_per_figure
            end_idx = min((plot_idx + 1) * plots_per_figure, n_valid_kmeans)
            n_subplots = end_idx - start_idx
            n_rows = (n_subplots + plots_per_row - 1) // plots_per_row
            n_cols = plots_per_row

            fig = plt.figure(figsize=(40, n_rows * 4))
            
            for i, seed in enumerate(valid_random_states_kmeans[start_idx:end_idx]):
                ax = plt.subplot(n_rows, n_cols, i + 1)
                for traj in all_predicted_10kev_kmeans[seed - 1]:
                    ax.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='blue', linewidth=2)
                for pos in initial_positions[:n_pred_10kev]:
                    ax.scatter(pos[0], pos[1], color='red', s=100)
                ax.set_title(f"Random_state = {seed}", fontsize=22, fontweight='bold')
                ax.set_aspect('equal', adjustable='box')
                ax.tick_params(axis='both', labelsize=20)
                for label in ax.get_xticklabels() + ax.get_yticklabels():
                    label.set_fontweight('bold')
           
            plt.tight_layout(rect=[0.07, 0.05, 1, 0.95])  
            plt.show()
            
 # --- K-means: 12 keV ---
    if n_valid_kmeans > 0:
     n_plots = (n_valid_kmeans + plots_per_figure - 1) // plots_per_figure
     for plot_idx in range(n_plots):
         start_idx = plot_idx * plots_per_figure
         end_idx = min((plot_idx + 1) * plots_per_figure, n_valid_kmeans)
         n_subplots = end_idx - start_idx
         n_rows = (n_subplots + plots_per_row - 1) // plots_per_row
         n_cols = plots_per_row

         fig = plt.figure(figsize=(40, n_rows * 4))
         for i, seed in enumerate(valid_random_states_kmeans[start_idx:end_idx]):
             ax = plt.subplot(n_rows, n_cols, i + 1)
             for traj in all_predicted_12kev_kmeans[seed - 1]:
                 ax.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='green', linewidth=2)
             for pos in initial_positions[n_pred_10kev:]:
                 ax.scatter(pos[0], pos[1], color='red', s=100)
             ax.set_title(f"Random_state = {seed}", fontsize=22, fontweight='bold')
             ax.set_aspect('equal', adjustable='box')
             ax.tick_params(axis='both', labelsize=20)
             for label in ax.get_xticklabels() + ax.get_yticklabels():
                 label.set_fontweight('bold')
        # fig.text(0.5, 0.04, 'x (mm)', ha='center', fontsize=24, fontweight='bold')
         #fig.text(0.07, 0.5, 'y (mm)', va='center', rotation='vertical', fontsize=24, fontweight='bold')
         plt.tight_layout(rect=[0.07, 0.05, 1, 0.95])
         plt.show()
     
    # --- DBSCAN: 10 keV ---
    n_valid_dbscan = len(valid_random_states_dbscan)
    if n_valid_dbscan > 0:
        n_plots = (n_valid_dbscan + plots_per_figure - 1) // plots_per_figure
        for plot_idx in range(n_plots):
            start_idx = plot_idx * plots_per_figure
            end_idx = min((plot_idx + 1) * plots_per_figure, n_valid_dbscan)
            n_subplots = end_idx - start_idx
            n_rows = (n_subplots + plots_per_row - 1) // plots_per_row
            n_cols = plots_per_row
           
            fig = plt.figure(figsize=(40, n_rows * 4))
             
             
            plt.figure(figsize=(40, n_rows * 4))
            # plt.suptitle(f"Predictions DBSCAN for 10 keV (Random_state {valid_random_states_dbscan[start_idx]} - {valid_random_states_dbscan[end_idx-1] if end_idx > start_idx else valid_random_states_dbscan[start_idx]})", fontsize=20)
            for i, seed in enumerate(valid_random_states_dbscan[start_idx:end_idx]):
                plt.subplot(n_rows, n_cols, i + 1)
                for traj in all_predicted_10kev_dbscan[seed - 1]:
                    plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='blue', linewidth=2)
                for pos in initial_positions[:n_pred_10kev]:
                    plt.scatter(pos[0], pos[1], color='red', s=100)
                    plt.title(f"Random_state = {seed}", fontsize=18, fontweight='bold')
                    plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
                    for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
                        label.set_fontweight('bold')

                plt.gca().set_aspect('equal', adjustable='box')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

    # --- DBSCAN: 12 keV ---
    if n_valid_dbscan > 0:
        n_plots = (n_valid_dbscan + plots_per_figure - 1) // plots_per_figure
        for plot_idx in range(n_plots):
            start_idx = plot_idx * plots_per_figure
            end_idx = min((plot_idx + 1) * plots_per_figure, n_valid_dbscan)
            n_subplots = end_idx - start_idx
            n_rows = (n_subplots + plots_per_row - 1) // plots_per_row
            n_cols = plots_per_row
            fig = plt.figure(figsize=(40, n_rows * 4))
             
             
            plt.figure(figsize=(40, n_rows * 4))
            # plt.suptitle(f"Predictions DBSCAN for 12 keV (Random_state {valid_random_states_dbscan[start_idx]} - {valid_random_states_dbscan[end_idx-1] if end_idx > start_idx else valid_random_states_dbscan[start_idx]})", fontsize=20)
            for i, seed in enumerate(valid_random_states_dbscan[start_idx:end_idx]):
                plt.subplot(n_rows, n_cols, i + 1)
                for traj in all_predicted_12kev_dbscan[seed - 1]:
                    plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='green', linewidth=2)
                for pos in initial_positions[n_pred_10kev:]:
                    plt.scatter(pos[0], pos[1], color='red', s=100)
                    plt.title(f"Random_state = {seed}", fontsize=18, fontweight='bold')
                    plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
                    for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
                     label.set_fontweight('bold')

                plt.gca().set_aspect('equal', adjustable='box')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

    # --- Hierarchical: 10 keV ---
    n_valid_hierarchical = len(valid_random_states_hierarchical)
    if n_valid_hierarchical > 0:
        n_plots = (n_valid_hierarchical + plots_per_figure - 1) // plots_per_figure
        for plot_idx in range(n_plots):
            start_idx = plot_idx * plots_per_figure
            end_idx = min((plot_idx + 1) * plots_per_figure, n_valid_hierarchical)
            n_subplots = end_idx - start_idx
            n_rows = (n_subplots + plots_per_row - 1) // plots_per_row
            n_cols = plots_per_row
           
            
            plt.figure(figsize=(40, n_rows * 4))
            # plt.suptitle(f"Predictions Hierarchical for 10 keV (Random_state {valid_random_states_hierarchical[start_idx]} - {valid_random_states_hierarchical[end_idx-1] if end_idx > start_idx else valid_random_states_hierarchical[start_idx]})", fontsize=20)
            for i, seed in enumerate(valid_random_states_hierarchical[start_idx:end_idx]):
                plt.subplot(n_rows, n_cols, i + 1)
                for traj in all_predicted_10kev_hierarchical[seed - 1]:
                    plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='blue', linewidth=2)
                for pos in initial_positions[:n_pred_10kev]:
                    plt.scatter(pos[0], pos[1], color='red', s=100)
                plt.title(f"Random_state = {seed}", fontsize=18, fontweight='bold')
                plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
                for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
                    label.set_fontweight('bold')
                plt.gca().set_aspect('equal', adjustable='box')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

    # --- Hierarchical: 12 keV ---
    if n_valid_hierarchical > 0:
        n_plots = (n_valid_hierarchical + plots_per_figure - 1) // plots_per_figure
        for plot_idx in range(n_plots):
            start_idx = plot_idx * plots_per_figure
            end_idx = min((plot_idx + 1) * plots_per_figure, n_valid_hierarchical)
            n_subplots = end_idx - start_idx
            n_rows = (n_subplots + plots_per_row - 1) // plots_per_row
            n_cols = plots_per_row

            plt.figure(figsize=(40, n_rows * 4))
            # plt.suptitle(f"Predictions Hierarchical for 12 keV (Random_state {valid_random_states_hierarchical[start_idx]} - {valid_random_states_hierarchical[end_idx-1] if end_idx > start_idx else valid_random_states_hierarchical[start_idx]})", fontsize=20)
            for i, seed in enumerate(valid_random_states_hierarchical[start_idx:end_idx]):
                plt.subplot(n_rows, n_cols, i + 1)
                for traj in all_predicted_12kev_hierarchical[seed - 1]:
                    plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='green', linewidth=2)
                for pos in initial_positions[n_pred_10kev:]:
                    plt.scatter(pos[0], pos[1], color='red', s=100)
                    plt.title(f"Random_state = {seed}", fontsize=18, fontweight='bold')
                    plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
                for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
                     label.set_fontweight('bold')
                plt.gca().set_aspect('equal', adjustable='box')
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()

    # Specific plots k-means
    random_states_10kev = [21,16,83,88,34]
    random_states_12kev = [37,36,97,89,63]

    # K-means: 10 keV (specifice)
    all_predicted_10kev_specific_kmeans = []
    for seed in random_states_10kev:
        if seed in valid_random_states_kmeans:
            #print(f"\n plot K-means for 10 keV, random_state = {seed}")
            predicted_trajectories_10kev = all_predicted_10kev_kmeans[seed - 1]
            all_predicted_10kev_specific_kmeans.append((seed, predicted_trajectories_10kev))

    if all_predicted_10kev_specific_kmeans:
        plt.figure(figsize=(25, 5))
       # plt.xlabel("x(mm)", fontsize=20, fontweight='bold')
       # plt.ylabel("y(mm)", fontsize=20, fontweight='bold')
       #  plt.suptitle("Predictions K-means for 10 keV (Random_states specifice)", fontsize=20)
        for i, (seed, trajectories) in enumerate(all_predicted_10kev_specific_kmeans):
            plt.subplot(1, 5, i + 1)
            for traj in trajectories:
                plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='blue', linewidth=2)
            for pos in initial_positions[:n_pred_10kev]:
                plt.scatter(pos[0], pos[1], color='red', s=100)
            plt.title(f"Random_state = {seed}", fontsize=19, fontweight='bold')
            plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
            for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
                label.set_fontweight('bold')

            plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
      
    # K-means: 12 keV (specifice)
    all_predicted_12kev_specific_kmeans = []
    for seed in random_states_12kev:
        if seed in valid_random_states_kmeans:
            #print(f"\nplot K-means for 12 keV, random_state = {seed}")
            predicted_trajectories_12kev = all_predicted_12kev_kmeans[seed - 1]
            all_predicted_12kev_specific_kmeans.append((seed, predicted_trajectories_12kev))

    if all_predicted_12kev_specific_kmeans:
        plt.figure(figsize=(25, 5))
        #plt.suptitle("Predictions K-means for 12 keV (Random_states specifice)", fontsize=20)
        for i, (seed, trajectories) in enumerate(all_predicted_12kev_specific_kmeans):
            plt.subplot(1, 5, i + 1)
            for traj in trajectories:
                plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='green', linewidth=2)
            for pos in initial_positions[n_pred_10kev:]:
                plt.scatter(pos[0], pos[1], color='red', s=100)
            plt.title(f"Random_state = {seed}", fontsize=19, fontweight='bold')
            plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
            for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
                label.set_fontweight('bold')

            #plt.xlabel("x(mm)", fontsize=12)
          #  plt.ylabel("y(mm)", fontsize=12)
            plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
      
  # Ploturi specifice dbscan
    random_states_10kev = [3,54,55,18,98]
    random_states_12kev = [10,26,51,22,73]
    # DBSCAN: 10 keV (specifice)
    all_predicted_10kev_specific_dbscan = []
    for seed in random_states_10kev:
        if seed in valid_random_states_dbscan:
            #print(f"\n plot DBSCAN for 10 keV, random_state = {seed}")
            predicted_trajectories_10kev = all_predicted_10kev_dbscan[seed - 1]
            all_predicted_10kev_specific_dbscan.append((seed, predicted_trajectories_10kev))

    if all_predicted_10kev_specific_dbscan:
        plt.figure(figsize=(25, 5))
        #plt.suptitle("Predicions DBSCAN for 10 keV (Random_states specifice)", fontsize=20)
        for i, (seed, trajectories) in enumerate(all_predicted_10kev_specific_dbscan):
            plt.subplot(1, 5, i + 1)
            for traj in trajectories:
                plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='blue', linewidth=2)
            for pos in initial_positions[:n_pred_10kev]:
                plt.scatter(pos[0], pos[1], color='red', s=100)
            plt.title(f"Random_state = {seed}", fontsize=19, fontweight='bold')
            plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
            for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
                label.set_fontweight('bold')
            plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
       
    # DBSCAN: 12 keV (specifice)
    all_predicted_12kev_specific_dbscan = []
    for seed in random_states_12kev:
        if seed in valid_random_states_dbscan:
            #print(f"\n plot DBSCAN for 12 keV, random_state = {seed}")
            predicted_trajectories_12kev = all_predicted_12kev_dbscan[seed - 1]
            all_predicted_12kev_specific_dbscan.append((seed, predicted_trajectories_12kev))

    if all_predicted_12kev_specific_dbscan:
        plt.figure(figsize=(25, 5))
        #plt.suptitle("Predictions DBSCAN for 12 keV (Random_states specifice)", fontsize=20)
        for i, (seed, trajectories) in enumerate(all_predicted_12kev_specific_dbscan):
            plt.subplot(1, 5, i + 1)
            for traj in trajectories:
                plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='green', linewidth=2)
            for pos in initial_positions[n_pred_10kev:]:
                plt.scatter(pos[0], pos[1], color='red', s=100)
            plt.title(f"Random_state = {seed}", fontsize=19, fontweight='bold')
            plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
            for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
               label.set_fontweight('bold')
            plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()

    random_states_10kev = [59,81,1,57,22]
    random_states_12kev = [100,97,98,20,73]
    # Hierarchical: 10 keV 
    all_predicted_10kev_specific_hierarchical = []
    for seed in random_states_10kev:
        if seed in valid_random_states_hierarchical:
            #print(f"\nplot Hierarchical for 10 keV, random_state = {seed}")
            predicted_trajectories_10kev = all_predicted_10kev_hierarchical[seed - 1]
            all_predicted_10kev_specific_hierarchical.append((seed, predicted_trajectories_10kev))

    if all_predicted_10kev_specific_hierarchical:
        plt.figure(figsize=(25, 5))
      #  plt.suptitle("Predictions Hierarchical for 10 keV (Random_states specifice)", fontsize=20)
        for i, (seed, trajectories) in enumerate(all_predicted_10kev_specific_hierarchical):
            plt.subplot(1, 5, i + 1)
            for traj in trajectories:
                plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='blue', linewidth=2)
            for pos in initial_positions[:n_pred_10kev]:
                plt.scatter(pos[0], pos[1], color='red', s=100)
            plt.title(f"Random_state = {seed}", fontsize=19, fontweight='bold')
            plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
            for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
               label.set_fontweight('bold')
            plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
       
    # Hierarchical: 12 keV (specifice)
    all_predicted_12kev_specific_hierarchical = []
    for seed in random_states_12kev:
        if seed in valid_random_states_hierarchical:
            #print(f"\nplot Hierarchical for 12 keV, random_state = {seed}")
            predicted_trajectories_12kev = all_predicted_12kev_hierarchical[seed - 1]
            all_predicted_12kev_specific_hierarchical.append((seed, predicted_trajectories_12kev))

    if all_predicted_12kev_specific_hierarchical:
        plt.figure(figsize=(25, 5))
        #plt.suptitle("Predictions Hierarchical for 12 keV (Random_states specifice)", fontsize=20)
        for i, (seed, trajectories) in enumerate(all_predicted_12kev_specific_hierarchical):
            plt.subplot(1, 5, i + 1)
            for traj in trajectories:
                plt.plot(traj[:, 0], traj[:, 1], alpha=0.5, color='green', linewidth=2)
            for pos in initial_positions[n_pred_10kev:]:
                plt.scatter(pos[0], pos[1], color='red', s=100)
            plt.title(f"Random_state = {seed}", fontsize=19, fontweight='bold')
            plt.tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
            for label in plt.gca().get_xticklabels() + plt.gca().get_yticklabels():
               label.set_fontweight('bold')
            plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
      
  
except FileNotFoundError as e:
    print(f"error: The Excel files were not found. Check the paths: {initial_x_path}, {initial_y_path}")
except ValueError as e:
    print(f"error: {str(e)}")
except Exception as e:
    print(f"error: {str(e)}")