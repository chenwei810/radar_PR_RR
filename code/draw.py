import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============= Display Configuration =============
# Set to True to display, False to hide
SHOW_CONFIG = {
    'PR': 1,          # Blue line
    'polar': 1,       # Green line
    'PR_fft_0': 1,    # Red line
    'PR_p2p_0': 1   # Purple line
}

# ============= Style Configuration =============
COLORS = {
    'PR': 'blue',
    'polar': 'green',
    'PR_fft_0': 'red',
    'PR_p2p_0': 'purple'
}

# Figure size and style
FIG_SIZE = (12, 6)
Y_AXIS_RANGE = (60, 180)
GRID_STYLE = '--'
GRID_ALPHA = 0.7

# ============= Data Processing =============
# Read CSV file
# df = pd.read_csv(r'C:\Users\Best\Workspace\radar_thermal_PR_RR\code\Sub_0_0_l3_predict_result.csv')
# df = pd.read_csv(r'C:\Users\Best\Workspace\radar_thermal_PR_RR\code\Sub_1_0_l0_predict_result.csv')
df = pd.read_csv(r'C:\Users\Best\Workspace\radar_thermal_PR_RR\code\Sub_2_0_l0_predict_result.csv')

# Get last 120 data points
df_last_120 = df.tail(120).reset_index()

# ============= Plotting =============
# Create figure
plt.figure(figsize=FIG_SIZE)

# Plot lines based on configuration
for metric, show in SHOW_CONFIG.items():
    if show:
        plt.plot(df_last_120.index, 
                df_last_120[metric], 
                label=metric, 
                color=COLORS[metric])

# Set y-axis range
plt.ylim(*Y_AXIS_RANGE)

# Add legend
plt.legend()

# Add title and axis labels
plt.title('Signal Values (Last 120 Points)')
plt.xlabel('Data Point Index')
plt.ylabel('Value')

# Add grid
plt.grid(True, linestyle=GRID_STYLE, alpha=GRID_ALPHA)

# Show plot
plt.tight_layout()
plt.show()

# ============= Statistics =============
print("\nStatistics:")
# Only print statistics for displayed metrics
for metric, show in SHOW_CONFIG.items():
    if show:
        print(f"{metric} range:", 
              df_last_120[metric].min(), "to", 
              df_last_120[metric].max())