import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
import matplotlib.cm as cm
import os
warnings.filterwarnings("ignore")

def read_radar_data(radar_path):
    """
    Read radar data CSV file and reshape it to correct dimensions
    """
    radar_data_csv = pd.read_csv(radar_path, header=None)
    print("read_radar_data", len(radar_data_csv)/512/20)
    
    # Using the original column indices
    line1_np = np.reshape(radar_data_csv[1], (int(len(radar_data_csv)/512), 512))
    line2_np = np.reshape(radar_data_csv[2], (int(len(radar_data_csv)/512), 512))
    line3_np = np.reshape(radar_data_csv[3], (int(len(radar_data_csv)/512), 512))
    
    return line1_np, line2_np, line3_np

def plot_colored_stacked_waveforms(radar_path, num_packets=100, output_folder='bin/'):
    """
    Plot stacked waveforms using different colors for each packet without transparency
    
    Parameters:
    radar_path (str): Path to the radar data file
    num_packets (int): Number of packets to stack
    output_folder (str): Folder to save the output images
    """
    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)
    
    # Get base filename for saving
    filename = os.path.basename(radar_path).replace('.csv', '')
    
    # Read radar data
    line1, line2, line3 = read_radar_data(radar_path)
    
    # Ensure we have enough packets
    if len(line1) < num_packets:
        print(f"Warning: Only {len(line1)} packets available, using all of them")
        num_packets = len(line1)
    
    # Take the last num_packets
    line1_subset = line1[-num_packets:]
    line2_subset = line2[-num_packets:]
    line3_subset = line3[-num_packets:]
    
    # Create sample points axis
    sample_points = np.arange(512)
    
    # Create color maps for each channel
    colors1 = cm.Blues(np.linspace(0.3, 1.0, num_packets))
    colors2 = cm.Greens(np.linspace(0.3, 1.0, num_packets))
    colors3 = cm.Purples(np.linspace(0.3, 1.0, num_packets))
    
    # Create figure
    fig, axs = plt.subplots(3, 1, figsize=(15, 18))
    
    # 1. Plot Channel 1 stacked waveforms with different colors
    axs[0].set_title(f'Stacked Waveforms of {num_packets} Packets - Channel 1')
    for i in range(num_packets):
        axs[0].plot(sample_points, line1_subset[i], color=colors1[i], linewidth=0.8)
    axs[0].set_xlabel('Sample Points')
    axs[0].set_ylabel('ADC Value')
    axs[0].grid(True)
    
    # 2. Plot Channel 2 stacked waveforms with different colors
    axs[1].set_title(f'Stacked Waveforms of {num_packets} Packets - Channel 2')
    for i in range(num_packets):
        axs[1].plot(sample_points, line2_subset[i], color=colors2[i], linewidth=0.8)
    axs[1].set_xlabel('Sample Points')
    axs[1].set_ylabel('ADC Value')
    axs[1].grid(True)
    
    # 3. Plot Channel 3 stacked waveforms with different colors
    axs[2].set_title(f'Stacked Waveforms of {num_packets} Packets - Channel 3')
    for i in range(num_packets):
        axs[2].plot(sample_points, line3_subset[i], color=colors3[i], linewidth=0.8)
    axs[2].set_xlabel('Sample Points')
    axs[2].set_ylabel('ADC Value')
    axs[2].grid(True)
    
    plt.tight_layout()
    
    # Save the figure
    save_path = os.path.join(output_folder, f"{filename}_colored_stacked_waveforms.png")
    plt.savefig(save_path, dpi=900)
    print(f"Saved figure to: {save_path}")
    
    # Show the figure
    plt.show()

def plot_all_channels_colored_in_one(radar_path, num_packets=100, output_folder='bin/'):
    """
    Plot all three channels with different colored packets stacked on a single plot
    
    Parameters:
    radar_path (str): Path to the radar data file
    num_packets (int): Number of packets to stack
    output_folder (str): Folder to save the output images
    """
    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)
    
    # Get base filename for saving
    filename = os.path.basename(radar_path).replace('.csv', '')
    
    # Read radar data
    line1, line2, line3 = read_radar_data(radar_path)
    
    # Ensure we have enough packets
    if len(line1) < num_packets:
        print(f"Warning: Only {len(line1)} packets available, using all of them")
        num_packets = len(line1)
    
    # Take the last num_packets
    line1_subset = line1[-num_packets:]
    line2_subset = line2[-num_packets:]
    line3_subset = line3[-num_packets:]
    
    # Create sample points axis
    sample_points = np.arange(512)
    
    # Create figure
    plt.figure(figsize=(15, 10))
    
    # Plot title with clear description
    plt.title(f'All Three Channels - {num_packets} Packets Stacked (Different Colors)')
    
    # Create color maps for each channel
    colors1 = cm.Blues(np.linspace(0.3, 1.0, num_packets))
    colors2 = cm.Greens(np.linspace(0.3, 1.0, num_packets))
    colors3 = cm.Purples(np.linspace(0.3, 1.0, num_packets))
    
    # Plot all packets for Channel 1 with different colors
    for i in range(num_packets):
        plt.plot(sample_points, line1_subset[i], color=colors1[i], linewidth=0.8)
        
    # Plot all packets for Channel 2 with different colors
    for i in range(num_packets):
        plt.plot(sample_points, line2_subset[i], color=colors2[i], linewidth=0.8)
        
    # Plot all packets for Channel 3 with different colors
    for i in range(num_packets):
        plt.plot(sample_points, line3_subset[i], color=colors3[i], linewidth=0.8)
    
    # Add legend examples for the color ranges
    plt.plot([], [], color=colors1[0], linewidth=2, label='Channel 1 (Blue shades)')
    plt.plot([], [], color=colors2[0], linewidth=2, label='Channel 2 (Green shades)')
    plt.plot([], [], color=colors3[0], linewidth=2, label='Channel 3 (Purple shades)')
    
    plt.xlabel('Sample Points')
    plt.ylabel('ADC Value')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    
    # Save the figure
    save_path = os.path.join(output_folder, f"{filename}_all_channels_colored_in_one.png")
    plt.savefig(save_path, dpi=900)
    print(f"Saved figure to: {save_path}")
    
    # Show the figure
    plt.show()

if __name__ == '__main__':
    # 確保輸出資料夾存在
    output_folder = 'bin/'
    os.makedirs(output_folder, exist_ok=True)
    
    # Replace with your data file path
    # radar_path = r'D:\new_wei_radar_dataset\Sub_2_1_l3\BESTradar_Sub_2_1_l3_2025-02-20 13_59_10.csv'
    # radar_path = r'D:\new_wei_radar_dataset\0312bed01\BESTradar_0312bed01_2025-03-11 13_58_20.csv' #鐵床上
    radar_path = r'D:\new_wei_radar_dataset\0312bed04\BESTradar_0312bed04_2025-03-11 14_36_00.csv' #無
    # radar_path = r'D:\new_wei_radar_dataset\0312bed07\BESTradar_0312bed07_2025-03-11 14_53_10.csv' #鐵床下
    
    # Plot stacked waveforms with different colors for each channel
    plot_colored_stacked_waveforms(radar_path, num_packets=100, output_folder=output_folder)
    
    # Plot all channels with different colored packets stacked on a single plot
    plot_all_channels_colored_in_one(radar_path, num_packets=100, output_folder=output_folder)