# -*- coding: utf-8 -*-
"""
Created on Thu Apr 10 11:13:08 2025

@author: 40723
"""

# -*- coding: utf-8 -*-
"""
Created on Tue Apr  8 12:31:38 2025

@author: 40723
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.metrics import silhouette_score
import os

# Fixăm seed-ul global pentru NumPy
np.random.seed(42)

# Funcții pentru calcularea caracteristicilor și metricilor de comparație
def interpolate_trajectory(traj, target_length=1425):
    """Interpolează o traiectorie la o lungime țintă folosind interpolare liniară."""
    if len(traj) == target_length:
        return traj
    x = np.linspace(0, 1, len(traj))
    x_new = np.linspace(0, 1, target_length)
    if traj.ndim == 1:  # Dacă este un vector 1D (X sau Y)
        return np.interp(x_new, x, traj)
    else:  # Dacă este 2D (X, Y)
        return np.column_stack([np.interp(x_new, x, traj[:, i]) for i in range(traj.shape[1])])

def calculate_mse(predicted, real, target_length=1425):
    """Calculează eroarea medie pătratică (MSE) între două traiectorii, cu interpolare."""
    predicted = interpolate_trajectory(predicted, target_length)
    real = interpolate_trajectory(real, target_length)
    return np.mean((predicted - real) ** 2)

def calculate_euclidean_distance(predicted, real, target_length=1425):
    """Calculează distanța medie euclidiană între două traiectorii, cu interpolare."""
    predicted = interpolate_trajectory(predicted, target_length)
    real = interpolate_trajectory(real, target_length)
    return np.mean(np.sqrt(np.sum((predicted - real) ** 2, axis=1)))

# Citirea datelor din fișierele Excel
file_path_x = 'data1.xlsx'
file_path_y = 'data2.xlsx'
df_x = pd.read_excel(file_path_x)
df_y = pd.read_excel(file_path_y)

# Presupunem că fiecare coloană reprezintă o traiectorie
trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

# Combinăm toate traiectoriile pentru a calcula statistici globale
all_xy = np.vstack([np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y)])

# Calculăm media și deviația standard globală
global_mean = np.mean(all_xy, axis=0)  # Media pe fiecare axă (x, y)
global_scale = np.std(all_xy)          # Deviația standard globală (scalar)

# Normalizarea traiectoriilor individuale
trajectories = []
for x, y in zip(trajectories_x, trajectories_y):
    xy = np.column_stack((x, y))
    xy_normalized = (xy - global_mean) / global_scale
    trajectories.append(xy_normalized)

# Interpolarea traiectoriilor pentru a avea aceeași lungime
max_length = max(len(traj) for traj in trajectories)
interpolated_trajectories = []
for traj in trajectories:
    x = np.linspace(0, 1, len(traj))
    x_new = np.linspace(0, 1, max_length)
    traj_interpolated = np.column_stack([np.interp(x_new, x, traj[:, i]) for i in range(traj.shape[1])])
    interpolated_trajectories.append(traj_interpolated)

# Definirea etichetelor pentru toate traiectoriile inițiale (76)
n_trajectories = len(interpolated_trajectories)
labels = []
labels.extend(['11 keV'] * 9)
labels.extend(['12 keV'] * 9)
labels.extend(['13 keV'] * 9)
labels.extend(['9 keV'] * 10)
labels.extend(['10 keV'] * 10)
labels.extend(['11 keV'] * 10)
labels.extend(['nespecificat'] * (n_trajectories - 57))

# Verificăm dacă lungimea etichetelor corespunde numărului de traiectorii
assert len(labels) == n_trajectories, f"Lungimea etichetelor ({len(labels)}) nu corespunde numărului de traiectorii ({n_trajectories})"

# Secțiunea de predicție cu K-means, DBSCAN și Hierarchical Clustering
initial_x_path = 'initial_positions_x.xlsx'
initial_y_path = 'initial_positions_y.xlsx'
real_data_x_path = 'real_data_x.xlsx'
real_data_y_path = 'real_data_y.xlsx'

try:
    # Citirea pozițiilor inițiale și a datelor reale
    initial_x = pd.read_excel(initial_x_path, header=None).values.flatten()
    initial_y = pd.read_excel(initial_y_path, header=None).values.flatten()
    if len(initial_x) != 19 or len(initial_y) != 19:
        raise ValueError(f"Fișierele initial_positions trebuie să conțină 19 valori, dar au {len(initial_x)} (X) și {len(initial_y)} (Y)")

    real_df_x = pd.read_excel(real_data_x_path)
    real_df_y = pd.read_excel(real_data_y_path)
    if real_df_x.shape[1] != 19 or real_df_y.shape[1] != 19:
        raise ValueError(f"Fișierele reale trebuie să aibă exact 19 coloane, dar au {real_df_x.shape[1]} (X) și {real_df_y.shape[1]} (Y)")

    initial_positions = np.column_stack((initial_x, initial_y))
    n_pred_10kev = 9
    n_pred_12kev = 10

    # Normalizarea pozițiilor inițiale
    initial_positions_normalized = (initial_positions - global_mean) / global_scale

    # Extragem traiectoriile reale pentru 10 keV (primele 9 coloane) și 12 keV (următoarele 10 coloane)
    real_trajectories_10kev_x = [real_df_x.iloc[:, i].dropna().values for i in range(9)]
    real_trajectories_10kev_y = [real_df_y.iloc[:, i].dropna().values for i in range(9)]
    real_trajectories_12kev_x = [real_df_x.iloc[:, i].dropna().values for i in range(9, 19)]
    real_trajectories_12kev_y = [real_df_y.iloc[:, i].dropna().values for i in range(9, 19)]

    real_trajectories_10kev = [np.column_stack((x, y)) for x, y in zip(real_trajectories_10kev_x, real_trajectories_10kev_y)]
    real_trajectories_12kev = [np.column_stack((x, y)) for x, y in zip(real_trajectories_12kev_x, real_trajectories_12kev_y)]

    # Pozițiile inițiale ale traiectoriilor existente
    initial_positions_existing = np.array([traj[0] for traj in interpolated_trajectories])

    # Construim dendrograma
    Z = linkage(initial_positions_existing, method='ward')

    # Calculăm Silhouette Score pentru 2-20 clustere
    silhouette_scores = []
    cluster_range = range(2, 21)  # Testăm de la 2 la 20 clustere
    for n_clusters in cluster_range:
        clusters = fcluster(Z, t=n_clusters, criterion='maxclust')
        if len(np.unique(clusters)) > 1:  # Silhouette Score necesită cel puțin 2 clustere
            score = silhouette_score(initial_positions_existing, clusters)
            silhouette_scores.append((n_clusters, score))
           # print(f"Silhouette Score pentru {n_clusters} clustere: {score:.3f}")
        else:
            silhouette_scores.append((n_clusters, -1))  # Scor invalid dacă toate punctele sunt într-un cluster
    best_n_clusters = max(silhouette_scores, key=lambda x: x[1])[0]
    
    # Setăm parametrul n_clusters_hierarchical
    n_clusters_hierarchical = best_n_clusters

    # Parametrii pentru K-means, DBSCAN și Hierarchical Clustering
    n_clusters_kmeans = 3  # Numărul de clustere pentru K-means
    eps_dbscan = 0.4       # Distanța maximă pentru DBSCAN
    min_samples_dbscan = 3 # Numărul minim de puncte pentru un cluster în DBSCAN

    # Stocăm predicțiile și scorurile MSE pentru toate metodele
    predictions_kmeans = {'10kev': [], '12kev': []}
    predictions_dbscan = {'10kev': [], '12kev': []}
    predictions_hierarchical = {'10kev': [], '12kev': []}
    valid_random_states_kmeans = []
    valid_random_states_dbscan = []
    valid_random_states_hierarchical = []

    # Denormalizarea traiectoriilor predictate
    def denormalize_trajectory(traj_normalized):
        return traj_normalized * global_scale + global_mean

    # Funcție pentru salvarea predicțiilor într-un fișier Excel
    def save_predictions(trajectories_10kev, trajectories_12kev, method, random_state):
        if trajectories_10kev:
            data_10kev = {f'Traj_X_{i+1}': traj[:, 0] for i, traj in enumerate(trajectories_10kev)}
            data_10kev.update({f'Traj_Y_{i+1}': traj[:, 1] for i, traj in enumerate(trajectories_10kev)})
            df_10kev = pd.DataFrame(data_10kev)
            filename_10kev = f'{method}_predicted_trajectories_10kev_random_state_{random_state}.xlsx'
            df_10kev.to_excel(filename_10kev, index=False)
           # print(f"Salvat: {filename_10kev}")

        if trajectories_12kev:
            data_12kev = {f'Traj_X_{i+1}': traj[:, 0] for i, traj in enumerate(trajectories_12kev)}
            data_12kev.update({f'Traj_Y_{i+1}': traj[:, 1] for i, traj in enumerate(trajectories_12kev)})
            df_12kev = pd.DataFrame(data_12kev)
            filename_12kev = f'{method}_predicted_trajectories_12kev_random_state_{random_state}.xlsx'
            df_12kev.to_excel(filename_12kev, index=False)
            #print(f"Salvat: {filename_12kev}")

    # Predicții și evaluare MSE pentru 100 random_state
    for seed in range(1, 101):
        print(f"\nProcesăm predicții pentru random_state = {seed}")
        np.random.seed(seed)

        # --- K-means ---
        kmeans = KMeans(n_clusters=n_clusters_kmeans, random_state=seed)
        kmeans.fit(initial_positions_existing)

        predicted_trajectories_10kev_kmeans = []
        predicted_trajectories_12kev_kmeans = []
        has_missing_trajectory_kmeans = False

        for i in range(n_pred_10kev + n_pred_12kev):
            initial_pos = initial_positions_normalized[i].reshape(1, -1)
            combined_data = np.vstack([initial_positions_existing, initial_pos])
            cluster = kmeans.predict(combined_data)[-1]
            cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                             if kmeans.labels_[j] == cluster]
            if not cluster_trajs:
                has_missing_trajectory_kmeans = True
                break

        if not has_missing_trajectory_kmeans:
            for i in range(n_pred_10kev + n_pred_12kev):
                initial_pos = initial_positions_normalized[i].reshape(1, -1)
                combined_data = np.vstack([initial_positions_existing, initial_pos])
                cluster = kmeans.predict(combined_data)[-1]
                cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                                 if kmeans.labels_[j] == cluster]
                traj_index = np.random.randint(len(cluster_trajs))
                predicted_traj = cluster_trajs[traj_index]
                if i < n_pred_10kev:
                    predicted_trajectories_10kev_kmeans.append(predicted_traj)
                else:
                    predicted_trajectories_12kev_kmeans.append(predicted_traj)

            predicted_10kev_denorm_kmeans = [denormalize_trajectory(traj) for traj in predicted_trajectories_10kev_kmeans]
            predicted_12kev_denorm_kmeans = [denormalize_trajectory(traj) for traj in predicted_trajectories_12kev_kmeans]
            mse_10kev = np.mean([calculate_mse(pred, real) for pred, real in zip(predicted_10kev_denorm_kmeans, real_trajectories_10kev)])
            mse_12kev = np.mean([calculate_mse(pred, real) for pred, real in zip(predicted_12kev_denorm_kmeans, real_trajectories_12kev)])
            predictions_kmeans['10kev'].append((seed, predicted_10kev_denorm_kmeans, mse_10kev))
            predictions_kmeans['12kev'].append((seed, predicted_12kev_denorm_kmeans, mse_12kev))
            valid_random_states_kmeans.append(seed)
            #save_predictions(predicted_10kev_denorm_kmeans, predicted_12kev_denorm_kmeans, 'kmeans', seed)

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
            if cluster == -1 or not [j for j in range(len(interpolated_trajectories)) if dbscan.labels_[j] == cluster]:
                has_missing_trajectory_dbscan = True
                break

        if not has_missing_trajectory_dbscan:
            for i in range(n_pred_10kev + n_pred_12kev):
                initial_pos = initial_positions_normalized[i].reshape(1, -1)
                combined_data = np.vstack([initial_positions_existing, initial_pos])
                cluster = dbscan.fit_predict(combined_data)[-1]
                cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                                 if dbscan.labels_[j] == cluster]
                traj_index = np.random.randint(len(cluster_trajs))
                predicted_traj = cluster_trajs[traj_index]
                if i < n_pred_10kev:
                    predicted_trajectories_10kev_dbscan.append(predicted_traj)
                else:
                    predicted_trajectories_12kev_dbscan.append(predicted_traj)

            predicted_10kev_denorm_dbscan = [denormalize_trajectory(traj) for traj in predicted_trajectories_10kev_dbscan]
            predicted_12kev_denorm_dbscan = [denormalize_trajectory(traj) for traj in predicted_trajectories_12kev_dbscan]
            mse_10kev = np.mean([calculate_mse(pred, real) for pred, real in zip(predicted_10kev_denorm_dbscan, real_trajectories_10kev)])
            mse_12kev = np.mean([calculate_mse(pred, real) for pred, real in zip(predicted_12kev_denorm_dbscan, real_trajectories_12kev)])
            predictions_dbscan['10kev'].append((seed, predicted_10kev_denorm_dbscan, mse_10kev))
            predictions_dbscan['12kev'].append((seed, predicted_12kev_denorm_dbscan, mse_12kev))
            valid_random_states_dbscan.append(seed)
           # save_predictions(predicted_10kev_denorm_dbscan, predicted_12kev_denorm_dbscan, 'dbscan', seed)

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
                break

        if not has_missing_trajectory_hierarchical:
            for i in range(n_pred_10kev + n_pred_12kev):
                initial_pos = initial_positions_normalized[i].reshape(1, -1)
                combined_data = np.vstack([initial_positions_existing, initial_pos])
                Z_combined = linkage(combined_data, method='ward')
                cluster = fcluster(Z_combined, t=n_clusters_hierarchical, criterion='maxclust')[-1]
                cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                                 if clusters[j] == cluster]
                traj_index = np.random.randint(len(cluster_trajs))
                predicted_traj = cluster_trajs[traj_index]
                if i < n_pred_10kev:
                    predicted_trajectories_10kev_hierarchical.append(predicted_traj)
                else:
                    predicted_trajectories_12kev_hierarchical.append(predicted_traj)

            predicted_10kev_denorm_hierarchical = [denormalize_trajectory(traj) for traj in predicted_trajectories_10kev_hierarchical]
            predicted_12kev_denorm_hierarchical = [denormalize_trajectory(traj) for traj in predicted_trajectories_12kev_hierarchical]
            mse_10kev = np.mean([calculate_mse(pred, real) for pred, real in zip(predicted_10kev_denorm_hierarchical, real_trajectories_10kev)])
            mse_12kev = np.mean([calculate_mse(pred, real) for pred, real in zip(predicted_12kev_denorm_hierarchical, real_trajectories_12kev)])
            predictions_hierarchical['10kev'].append((seed, predicted_10kev_denorm_hierarchical, mse_10kev))
            predictions_hierarchical['12kev'].append((seed, predicted_12kev_denorm_hierarchical, mse_12kev))
            valid_random_states_hierarchical.append(seed)
            #save_predictions(predicted_10kev_denorm_hierarchical, predicted_12kev_denorm_hierarchical, 'hierarchical', seed)

    # Selectăm cele mai bune 5 predicții pentru fiecare metodă și energie
    def get_top_predictions(predictions, n_top=5):
        sorted_preds = sorted(predictions, key=lambda x: x[2])  # Sortăm după MSE (valoare mai mică = mai bună)
        return sorted_preds[:n_top]

    top_kmeans_10kev = get_top_predictions(predictions_kmeans['10kev'])
    top_kmeans_12kev = get_top_predictions(predictions_kmeans['12kev'])
    top_dbscan_10kev = get_top_predictions(predictions_dbscan['10kev'])
    top_dbscan_12kev = get_top_predictions(predictions_dbscan['12kev'])
    top_hierarchical_10kev = get_top_predictions(predictions_hierarchical['10kev'])
    top_hierarchical_12kev = get_top_predictions(predictions_hierarchical['12kev'])

    # Afișăm cele mai bune random_state și MSE
    print("\nK-means (10 keV):", [(seed, mse) for seed, _, mse in top_kmeans_10kev])
    print("K-means (12 keV):", [(seed, mse) for seed, _, mse in top_kmeans_12kev])
    print("DBSCAN (10 keV):", [(seed, mse) for seed, _, mse in top_dbscan_10kev])
    print(" DBSCAN (12 keV):", [(seed, mse) for seed, _, mse in top_dbscan_12kev])
    print("Hierarchical (10 keV):", [(seed, mse) for seed, _, mse in top_hierarchical_10kev])
    print("CHierarchical (12 keV):", [(seed, mse) for seed, _, mse in top_hierarchical_12kev])

    # Plotăm cele mai bune 5 predicții pentru fiecare metodă și energie
    def plot_top_predictions(top_preds, method, energy, initial_positions_slice, color):
        if not top_preds:
            print(f"Nu există predicții valide pentru {method} la {energy}")
            return
        fig=plt.figure(figsize=(25,5))
        #plt.suptitle(f"{method} - Best predictions{energy}", fontsize=16)
        for i, (seed, trajs, mse) in enumerate(top_preds[:6]):
            ax=plt.subplot(1, 6, i + 1)
            for traj in trajs:
                ax.plot(traj[:, 0], traj[:, 1], alpha=0.5, color=color, linewidth=2)
            for pos in initial_positions_slice:
                ax.scatter(pos[0], pos[1], color='red', s=100)
            ax.set_title(f"Random_state = {seed}", fontsize=22, fontweight='bold')
            ax.set_aspect('equal')
            ax.tick_params(axis='both', labelsize=20)
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontweight('bold')
    
           # plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout(rect=[0, 0, 1, 1])
        plt.show()

    # Plotăm
    plot_top_predictions(top_kmeans_10kev, "K-means", "10 keV", initial_positions[:n_pred_10kev], 'blue')
    plot_top_predictions(top_kmeans_12kev, "K-means", "12 keV", initial_positions[n_pred_10kev:], 'green')
    plot_top_predictions(top_dbscan_10kev, "DBSCAN", "10 keV", initial_positions[:n_pred_10kev], 'blue')
    plot_top_predictions(top_dbscan_12kev, "DBSCAN", "12 keV", initial_positions[n_pred_10kev:], 'green')
    plot_top_predictions(top_hierarchical_10kev, "Hierarchical", "10 keV", initial_positions[:n_pred_10kev], 'blue')
    plot_top_predictions(top_hierarchical_12kev, "Hierarchical", "12 keV", initial_positions[n_pred_10kev:], 'green')

except FileNotFoundError as e:
    print(f"Eroare: Nu s-au găsit fișierele Excel. Verificați căile: {initial_x_path}, {initial_y_path}, {real_data_x_path}, {real_data_y_path}")
except ValueError as e:
    print(f"Eroare: {str(e)}")
except Exception as e:
    print(f"A apărut o eroare neașteptată: {str(e)}")