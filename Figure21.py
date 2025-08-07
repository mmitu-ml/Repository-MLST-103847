#code for figure 21
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Fixăm seed-ul global pentru NumPy pentru reproductibilitate
np.random.seed(42)

# Funcții pentru calcularea caracteristicilor și metricilor de comparație
def interpolate_trajectory(traj, target_length=1425):
    """Interpolează o traiectorie la o lungime țintă folosind interpolare liniară."""
    if len(traj) == 0:
        return np.array([])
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
    if len(predicted) == 0 or len(real) == 0:
        return np.nan
    return np.mean((predicted - real) ** 2)

def calculate_euclidean_distance(predicted, real, target_length=1425):
    """Calculează distanța medie euclidiană între două traiectorii, cu interpolare."""
    predicted = interpolate_trajectory(predicted, target_length)
    real = interpolate_trajectory(real, target_length)
    if len(predicted) == 0 or len(real) == 0:
        return np.nan
    return np.mean(np.sqrt(np.sum((predicted - real) ** 2, axis=1)))

# Citirea datelor din fișierele Excel
file_path_x = 'data1.xlsx'
file_path_y = 'data2.xlsx'
print("Încerc să citesc fișierele Excel pentru traiectorii...")
try:
    df_x = pd.read_excel(file_path_x)
    df_y = pd.read_excel(file_path_y)
    print("Fișierele data1.xlsx și data2.xlsx au fost citite cu succes.")
except FileNotFoundError as e:
    print(f"Eroare: Nu s-au găsit fișierele Excel. Verificați căile: {e}")
    exit()
except Exception as e:
    print(f"Eroare la citirea fișierelor: {e}")
    exit()

# Presupunem că fiecare coloană reprezintă o traiectorie
trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

# Verificăm dacă sunt date valide
if not trajectories_x or not trajectories_y:
    print("Eroare: Nu s-au găsit traiectorii valide în fișierele Excel.")
    exit()

print(f"Număr de traiectorii X: {len(trajectories_x)}, Număr de traiectorii Y: {len(trajectories_y)}")

# Combinăm toate traiectoriile pentru a calcula statistici globale
all_xy = np.vstack([np.column_stack((x, y)) for x, y in zip(trajectories_x, trajectories_y) if len(x) > 0 and len(y) > 0])

if len(all_xy) == 0:
    print("Eroare: Nu s-au putut combina traiectoriile pentru calculul statisticilor globale.")
    exit()

# Calculăm media și deviația standard globală
global_mean = np.mean(all_xy, axis=0)  # Media pe fiecare axă (x, y)
global_scale = np.std(all_xy)          # Deviația standard globală (scalar)

# Normalizarea traiectoriilor individuale
trajectories = []
for x, y in zip(trajectories_x, trajectories_y):
    if len(x) > 0 and len(y) > 0:
        xy = np.column_stack((x, y))
        xy_normalized = (xy - global_mean) / global_scale
        trajectories.append(xy_normalized)

# Interpolarea traiectoriilor pentru a avea aceeași lungime
max_length = max(len(traj) for traj in trajectories if len(traj) > 0)
interpolated_trajectories = []
for traj in trajectories:
    if len(traj) > 0:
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

print("Încerc să citesc fișierele pentru predicții...")
try:
    initial_x = pd.read_excel(initial_x_path, header=None).values.flatten()
    initial_y = pd.read_excel(initial_y_path, header=None).values.flatten()
    if len(initial_x) != 19 or len(initial_y) != 19:
        raise ValueError(f"Fișierele initial_positions trebuie să conțină 19 valori, dar au {len(initial_x)} (X) și {len(initial_y)} (Y)")

    real_df_x = pd.read_excel(real_data_x_path)
    real_df_y = pd.read_excel(real_data_y_path)
    if real_df_x.shape[1] != 19 or real_df_y.shape[1] != 19:
        raise ValueError(f"Fișierele reale trebuie să aibă exact 19 coloane, dar au {real_df_x.shape[1]} (X) și {real_df_y.shape[1]} (Y)")

    print("Fișierele pentru predicții au fost citite cu succes.")
except FileNotFoundError as e:
    print(f"Eroare: Nu s-au găsit fișierele Excel. Verificați căile: {e}")
    exit()
except ValueError as e:
    print(f"Eroare: {str(e)}")
    exit()
except Exception as e:
    print(f"A apărut o eroare neașteptată: {str(e)}")
    exit()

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

# Parametrii pentru K-means, DBSCAN și Hierarchical Clustering
n_clusters_kmeans = 3  # Numărul de clustere pentru K-means
eps_dbscan = 0.4       # Distanța maximă pentru DBSCAN
min_samples_dbscan = 3 # Numărul minim de puncte pentru un cluster în DBSCAN

# Determinarea numărului optim de clustere pentru Hierarchical Clustering folosind Silhouette Score
print("\nCăutăm numărul optim de clustere pentru Hierarchical Clustering...")
silhouette_scores = []
cluster_range = range(2, 21)  # Testăm de la 2 la 20 clustere
for n_clusters in cluster_range:
    Z = linkage(initial_positions_existing, method='ward')
    clusters = fcluster(Z, t=n_clusters, criterion='maxclust')
    if len(np.unique(clusters)) > 1:  # Silhouette score necesită cel puțin 2 clustere
        score = silhouette_score(initial_positions_existing, clusters)
        silhouette_scores.append((n_clusters, score))
    else:
        silhouette_scores.append((n_clusters, -1))  # Scor invalid dacă există un singur cluster

# Găsim numărul de clustere cu cel mai mare scor Silhouette
best_n_clusters_hierarchical = max(silhouette_scores, key=lambda x: x[1])[0]
print(f"Numărul optim de clustere pentru Hierarchical Clustering (bazat pe Silhouette Score): {best_n_clusters_hierarchical}")
n_clusters_hierarchical = best_n_clusters_hierarchical

# Stocăm predicțiile pentru K-means, DBSCAN și Hierarchical Clustering
all_predicted_10kev_kmeans = [[] for _ in range(100)]
all_predicted_12kev_kmeans = [[] for _ in range(100)]
all_predicted_10kev_dbscan = [[] for _ in range(100)]
all_predicted_12kev_dbscan = [[] for _ in range(100)]
all_predicted_10kev_hierarchical = [[] for _ in range(100)]
all_predicted_12kev_hierarchical = [[] for _ in range(100)]
valid_random_states_kmeans = []
valid_random_states_dbscan = []
valid_random_states_hierarchical = []

# Stocăm scorurile Silhouette și Davies-Bouldin
silhouette_scores_kmeans = []
davies_bouldin_scores_kmeans = []
silhouette_scores_dbscan = []
davies_bouldin_scores_dbscan = []
silhouette_scores_hierarchical = []
davies_bouldin_scores_hierarchical = []

# Denormalizarea traiectoriilor predictate
def denormalize_trajectory(traj_normalized):
    if len(traj_normalized) == 0:
        return np.array([])
    return traj_normalized * global_scale + global_mean

# Predicții pentru 100 random_state
for seed in range(1, 101):  # De la 1 la 100
    print(f"\nProcesăm predicții pentru random_state = {seed}")
    # Fixăm seed-ul pentru fiecare iterație pentru reproductibilitate
    np.random.seed(seed)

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
            traj_index = np.random.randint(len(cluster_trajs))  # Aleatoriu, dar reproductibil datorită seed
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

        # Calculăm scorurile Silhouette și Davies-Bouldin pentru K-means
        labels_kmeans = kmeans.predict(initial_positions_existing)
        if len(np.unique(labels_kmeans)) > 1:  # Silhouette necesită cel puțin 2 clustere
            silhouette_scores_kmeans.append(silhouette_score(initial_positions_existing, labels_kmeans))
            davies_bouldin_scores_kmeans.append(davies_bouldin_score(initial_positions_existing, labels_kmeans))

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
            print(f"Avertisment DBSCAN: Poziția {i} este outlier (-1) pentru random_state = {seed}")
            break
        cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                         if dbscan.labels_[j] == cluster]
        if not cluster_trajs:
            has_missing_trajectory_dbscan = True
            print(f"Avertisment DBSCAN: Poziția {i} nu are traiectorii în clusterul {cluster} pentru random_state = {seed}")
            break

    if not has_missing_trajectory_dbscan:
        for i in range(n_pred_10kev + n_pred_12kev):
            initial_pos = initial_positions_normalized[i].reshape(1, -1)
            combined_data = np.vstack([initial_positions_existing, initial_pos])
            cluster = dbscan.fit_predict(combined_data)[-1]
            cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                             if dbscan.labels_[j] == cluster]
            traj_index = np.random.randint(len(cluster_trajs))  # Aleatoriu, dar reproductibil datorită seed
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

        # Calculăm scorurile Silhouette și Davies-Bouldin pentru DBSCAN
        labels_dbscan = dbscan.labels_
        if len(np.unique(labels_dbscan)) > 1 and -1 not in labels_dbscan:  # Excludem outliers (-1)
            silhouette_scores_dbscan.append(silhouette_score(initial_positions_existing, labels_dbscan))
            davies_bouldin_scores_dbscan.append(davies_bouldin_score(initial_positions_existing, labels_dbscan))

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
            print(f"Avertisment Hierarchical: Poziția {i} nu are traiectorii în clusterul {cluster} pentru random_state = {seed}")
            break

    if not has_missing_trajectory_hierarchical:
        for i in range(n_pred_10kev + n_pred_12kev):
            initial_pos = initial_positions_normalized[i].reshape(1, -1)
            combined_data = np.vstack([initial_positions_existing, initial_pos])
            Z_combined = linkage(combined_data, method='ward')
            cluster = fcluster(Z_combined, t=n_clusters_hierarchical, criterion='maxclust')[-1]
            cluster_trajs = [interpolated_trajectories[j] for j in range(len(interpolated_trajectories))
                             if clusters[j] == cluster]
            traj_index = np.random.randint(len(cluster_trajs))  # Aleatoriu, dar reproductibil datorită seed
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

        # Calculăm scorurile Silhouette și Davies-Bouldin pentru Hierarchical
        if len(np.unique(clusters)) > 1:
            silhouette_scores_hierarchical.append(silhouette_score(initial_positions_existing, clusters))
            davies_bouldin_scores_hierarchical.append(davies_bouldin_score(initial_positions_existing, clusters))

# Afișăm random_state-urile valide
# print(f"\nRandom_state-urile valide pentru K-means: {valid_random_states_kmeans}")
# print(f"Random_state-urile valide pentru DBSCAN: {valid_random_states_dbscan}")
# print(f"Random_state-urile valide pentru Hierarchical: {valid_random_states_hierarchical}")

# Evaluare comparativă cu datele reale pentru toate random_state-urile valide
def evaluate_predictions(predicted_10kev, predicted_12kev, real_10kev, real_12kev):
    mse_10kev = [calculate_mse(pred, real) for pred, real in zip(predicted_10kev, real_10kev) if not np.isnan(calculate_mse(pred, real))]
    mse_12kev = [calculate_mse(pred, real) for pred, real in zip(predicted_12kev, real_12kev) if not np.isnan(calculate_mse(pred, real))]
    euclidean_10kev = [calculate_euclidean_distance(pred, real) for pred, real in zip(predicted_10kev, real_10kev) if not np.isnan(calculate_euclidean_distance(pred, real))]
    euclidean_12kev = [calculate_euclidean_distance(pred, real) for pred, real in zip(predicted_12kev, real_12kev) if not np.isnan(calculate_euclidean_distance(pred, real))]

    avg_mse_10kev = np.mean(mse_10kev) if mse_10kev else np.nan
    avg_mse_12kev = np.mean(mse_12kev) if mse_12kev else np.nan
    avg_euclidean_10kev = np.mean(euclidean_10kev) if euclidean_10kev else np.nan
    avg_euclidean_12kev = np.mean(euclidean_12kev) if euclidean_12kev else np.nan

    return avg_mse_10kev, avg_mse_12kev, avg_euclidean_10kev, avg_euclidean_12kev

# Stocăm rezultatele evaluării pentru toate random_state-urile
kmeans_results = {'mse_10kev': [], 'mse_12kev': [], 'euclidean_10kev': [], 'euclidean_12kev': []}
dbscan_results = {'mse_10kev': [], 'mse_12kev': [], 'euclidean_10kev': [], 'euclidean_12kev': []}
hierarchical_results = {'mse_10kev': [], 'mse_12kev': [], 'euclidean_10kev': [], 'euclidean_12kev': []}

# Evaluăm K-means pentru toate random_state-urile valide
for seed in valid_random_states_kmeans:
    idx = seed - 1
    mse_10, mse_12, euclidean_10, euclidean_12 = evaluate_predictions(
        all_predicted_10kev_kmeans[idx],
        all_predicted_12kev_kmeans[idx],
        real_trajectories_10kev,
        real_trajectories_12kev
    )
    kmeans_results['mse_10kev'].append(mse_10)
    kmeans_results['mse_12kev'].append(mse_12)
    kmeans_results['euclidean_10kev'].append(euclidean_10)
    kmeans_results['euclidean_12kev'].append(euclidean_12)

# Evaluăm DBSCAN pentru toate random_state-urile valide
for seed in valid_random_states_dbscan:
    idx = seed - 1
    mse_10, mse_12, euclidean_10, euclidean_12 = evaluate_predictions(
        all_predicted_10kev_dbscan[idx],
        all_predicted_12kev_dbscan[idx],
        real_trajectories_10kev,
        real_trajectories_12kev
    )
    dbscan_results['mse_10kev'].append(mse_10)
    dbscan_results['mse_12kev'].append(mse_12)
    dbscan_results['euclidean_10kev'].append(euclidean_10)
    dbscan_results['euclidean_12kev'].append(euclidean_12)

# Evaluăm Hierarchical Clustering pentru toate random_state-urile valide
for seed in valid_random_states_hierarchical:
    idx = seed - 1
    mse_10, mse_12, euclidean_10, euclidean_12 = evaluate_predictions(
        all_predicted_10kev_hierarchical[idx],
        all_predicted_12kev_hierarchical[idx],
        real_trajectories_10kev,
        real_trajectories_12kev
    )
    hierarchical_results['mse_10kev'].append(mse_10)
    hierarchical_results['mse_12kev'].append(mse_12)
    hierarchical_results['euclidean_10kev'].append(euclidean_10)
    hierarchical_results['euclidean_12kev'].append(euclidean_12)

# Creăm box plot-uri pentru a compara distribuțiile
plt.figure(figsize=(14, 10))

# Subgrafic 1: MSE 10 keV
plt.subplot(2, 2, 1)
data_mse_10kev = [
    [x for x in kmeans_results['mse_10kev'] if not np.isnan(x)],
    [x for x in dbscan_results['mse_10kev'] if not np.isnan(x)],
    [x for x in hierarchical_results['mse_10kev'] if not np.isnan(x)]
]
plt.boxplot(data_mse_10kev, labels=['K-means', 'DBSCAN', 'Hierarchical'])
plt.title('MSE Distribution  10 keV')
plt.ylabel('MSE')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)

# Subgrafic 2: MSE 12 keV
plt.subplot(2, 2, 2)
data_mse_12kev = [
    [x for x in kmeans_results['mse_12kev'] if not np.isnan(x)],
    [x for x in dbscan_results['mse_12kev'] if not np.isnan(x)],
    [x for x in hierarchical_results['mse_12kev'] if not np.isnan(x)]
]
plt.boxplot(data_mse_12kev, labels=['K-means', 'DBSCAN', 'Hierarchical'])
plt.title('MSE Distribution 12 keV')
plt.ylabel('MSE')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)

# Subgrafic 3: Distanța euclidiană 10 keV
plt.subplot(2, 2, 3)
data_euclidean_10kev = [
    [x for x in kmeans_results['euclidean_10kev'] if not np.isnan(x)],
    [x for x in dbscan_results['euclidean_10kev'] if not np.isnan(x)],
    [x for x in hierarchical_results['euclidean_10kev'] if not np.isnan(x)]
]
plt.boxplot(data_euclidean_10kev, labels=['K-means', 'DBSCAN', 'Hierarchical'])
plt.title('Euclidean Distance distributions 10 keV')
plt.ylabel('Euclidean Distance')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)

# Subgrafic 4: Distanța euclidiană 12 keV
plt.subplot(2, 2, 4)
data_euclidean_12kev = [
    [x for x in kmeans_results['euclidean_12kev'] if not np.isnan(x)],
    [x for x in dbscan_results['euclidean_12kev'] if not np.isnan(x)],
    [x for x in hierarchical_results['euclidean_12kev'] if not np.isnan(x)]
]
plt.boxplot(data_euclidean_12kev, labels=['K-means', 'DBSCAN', 'Hierarchical'])
plt.title('Euclidean Distance distributions  12 keV')
plt.ylabel('Euclidean Distance')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

# Afișăm statistici sumare pentru fiecare metodă
def print_summary_stats(method_name, results):
    print(f"\nStatistici sumare pentru {method_name}:")
    for metric in results:
        values = [x for x in results[metric] if not np.isnan(x)]
        if values:
            print(f"  - {metric}: Media = {np.mean(values):.4f}, Mediana = {np.median(values):.4f}, Std = {np.std(values):.4f}")
        else:
            print(f"  - {metric}: Nu există valori valide.")

print_summary_stats("K-means", kmeans_results)
print_summary_stats("DBSCAN", dbscan_results)
print_summary_stats("Hierarchical", hierarchical_results)
