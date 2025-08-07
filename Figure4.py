#The code for Figure 4: The measured a) 9-particles and b) 10-particles crystal trajectories subjected
#to the pulsed EB with energy 10 KeV and 12 KeV, respectively.
import pandas as pd
import matplotlib.pyplot as plt

# Reading data from Excel files
file_path_x = 'data1.xlsx'
file_path_y = 'data2.xlsx'

print("Attempting to read Excel files for trajectories...")

try:
    df_x = pd.read_excel(file_path_x)
    df_y = pd.read_excel(file_path_y)
    print("Files data1.xlsx and data2.xlsx were read successfully.")
except FileNotFoundError as e:
    print(f"Error: Excel files not found. Check the paths: {e}")
    exit()
except Exception as e:
    print(f"Error reading files: {e}")
    exit()

# Extract all trajectories (without omitting columns)
trajectories_x = [df_x[col].dropna().values for col in df_x.columns]
trajectories_y = [df_y[col].dropna().values for col in df_y.columns]

# Check if there are valid trajectories
if not trajectories_x or not trajectories_y:
    print("Error: No valid trajectories found in Excel files.")
    exit()

print(f"Total number of trajectories: {len(trajectories_x)}")

# Create a figure with 2 subplots (1 row, 2 columns)
fig, axes = plt.subplots(1, 2, figsize=(16, 8))  # Square size for each subplot

# Plot the first 9 trajectories in the first subplot
for x, y in zip(trajectories_x[0:9], trajectories_y[0:9]):
    axes[0].plot(x, y, alpha=0.5, linewidth=2)
axes[0].set_title("10 KeV", fontsize=24, fontweight='bold')
axes[0].set_xlabel("x(mm)", fontsize=20, fontweight='bold')
axes[0].set_ylabel("y(mm)", fontsize=20, fontweight='bold')
axes[0].tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in axes[0].get_xticklabels() + axes[0].get_yticklabels():
    label.set_fontweight('bold')
axes[0].axis('equal')  # Set equal axes to make the plot square

# Plot the last 10 trajectories in the second subplot
for x, y in zip(trajectories_x[-10:], trajectories_y[-10:]):
    axes[1].plot(x, y, alpha=0.5, linewidth=2)
axes[1].set_title("12 KeV", fontsize=24, fontweight='bold')
axes[1].set_xlabel("x(mm)", fontsize=20, fontweight='bold')
axes[1].set_ylabel("y(mm)", fontsize=20, fontweight='bold')
axes[1].tick_params(axis='both', which='major', labelsize=20, labelcolor='black', width=2, length=6, direction='out', color='black')
for label in axes[1].get_xticklabels() + axes[1].get_yticklabels():
    label.set_fontweight('bold')
axes[1].axis('equal')  # Set equal axes to make the plot square

plt.tight_layout()
plt.show()