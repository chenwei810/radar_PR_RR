# import matplotlib.pyplot as plt
# import pandas as pd
# import numpy as np
# import warnings
# import matplotlib.cm as cm
# import os
# import json
# import glob
# warnings.filterwarnings("ignore")

# def read_radar_data(radar_path):
#     """
#     Read radar data CSV file and reshape it to correct dimensions
#     """
#     try:
#         radar_data_csv = pd.read_csv(radar_path, header=None)
#         print("read_radar_data", len(radar_data_csv)/512/20)
        
#         # Using the original column indices
#         line1_np = np.reshape(radar_data_csv[1], (int(len(radar_data_csv)/512), 512))
#         line2_np = np.reshape(radar_data_csv[2], (int(len(radar_data_csv)/512), 512))
#         line3_np = np.reshape(radar_data_csv[3], (int(len(radar_data_csv)/512), 512))
        
#         return line1_np, line2_np, line3_np
#     except Exception as e:
#         print(f"Error reading {radar_path}: {e}")
#         return None

# def plot_colored_stacked_waveforms(radar_path, num_packets=100, output_folder='bin/', filename_prefix=''):
#     """
#     Plot stacked waveforms using different colors for each packet without transparency
    
#     Parameters:
#     radar_path (str): Path to the radar data file
#     num_packets (int): Number of packets to stack
#     output_folder (str): Folder to save the output images
#     filename_prefix (str): 前綴添加到檔案名稱
#     """
#     # Ensure output folder exists
#     os.makedirs(output_folder, exist_ok=True)
    
#     # Get base filename for saving
#     base_filename = os.path.basename(radar_path).replace('.csv', '')
#     if filename_prefix:
#         filename = f"{filename_prefix}{base_filename}"
#     else:
#         filename = base_filename
    
#     # Read radar data
#     radar_data = read_radar_data(radar_path)
#     if radar_data is None:
#         return False
    
#     line1, line2, line3 = radar_data
    
#     # Ensure we have enough packets
#     if len(line1) < num_packets:
#         print(f"Warning: Only {len(line1)} packets available, using all of them")
#         num_packets = len(line1)
    
#     # Take the last num_packets
#     line1_subset = line1[-num_packets:]
#     line2_subset = line2[-num_packets:]
#     line3_subset = line3[-num_packets:]
    
#     # Create sample points axis
#     sample_points = np.arange(512)
    
#     # Create color maps for each channel (deeper colors)
#     colors1 = cm.Blues(np.linspace(1.0, 1.0, num_packets))
#     colors2 = cm.Greens(np.linspace(1.0, 1.0, num_packets))
#     colors3 = cm.Purples(np.linspace(1.0, 1.0, num_packets))
    
#     # Create figure
#     fig, axs = plt.subplots(3, 1, figsize=(15, 18))
    
#     # 1. Plot Channel 1 stacked waveforms with different colors
#     axs[0].set_title(f'Stacked Waveforms of {num_packets} Packets - Channel 1')
#     for i in range(num_packets):
#         axs[0].plot(sample_points, line1_subset[i], color=colors1[i], linewidth=2.0)
#     axs[0].set_xlabel('Sample Points')
#     axs[0].set_ylabel('ADC Value')
#     axs[0].grid(True)
    
#     # 2. Plot Channel 2 stacked waveforms with different colors
#     axs[1].set_title(f'Stacked Waveforms of {num_packets} Packets - Channel 2')
#     for i in range(num_packets):
#         axs[1].plot(sample_points, line2_subset[i], color=colors2[i], linewidth=2.0)
#     axs[1].set_xlabel('Sample Points')
#     axs[1].set_ylabel('ADC Value')
#     axs[1].grid(True)
    
#     # 3. Plot Channel 3 stacked waveforms with different colors
#     axs[2].set_title(f'Stacked Waveforms of {num_packets} Packets - Channel 3')
#     for i in range(num_packets):
#         axs[2].plot(sample_points, line3_subset[i], color=colors3[i], linewidth=2.0)
#     axs[2].set_xlabel('Sample Points')
#     axs[2].set_ylabel('ADC Value')
#     axs[2].grid(True)
    
#     plt.tight_layout()
    
#     # Save the figure
#     save_path = os.path.join(output_folder, f"{filename}_colored_stacked_waveforms.png")
#     plt.savefig(save_path, dpi=900)
#     print(f"Saved figure to: {save_path}")
    
#     # Close the figure to free memory
#     plt.close(fig)
    
#     return True

# def plot_all_channels_colored_in_one(radar_path, num_packets=100, output_folder='bin/', filename_prefix=''):
#     """
#     Plot all three channels with different colored packets stacked on a single plot
    
#     Parameters:
#     radar_path (str): Path to the radar data file
#     num_packets (int): Number of packets to stack
#     output_folder (str): Folder to save the output images
#     filename_prefix (str): 前綴添加到檔案名稱
#     """
#     # Ensure output folder exists
#     os.makedirs(output_folder, exist_ok=True)
    
#     # Get base filename for saving
#     base_filename = os.path.basename(radar_path).replace('.csv', '')
#     if filename_prefix:
#         filename = f"{filename_prefix}{base_filename}"
#     else:
#         filename = base_filename
    
#     # Read radar data
#     radar_data = read_radar_data(radar_path)
#     if radar_data is None:
#         return False
    
#     line1, line2, line3 = radar_data
    
#     # Ensure we have enough packets
#     if len(line1) < num_packets:
#         print(f"Warning: Only {len(line1)} packets available, using all of them")
#         num_packets = len(line1)
    
#     # Take the last num_packets
#     line1_subset = line1[-num_packets:]
#     line2_subset = line2[-num_packets:]
#     line3_subset = line3[-num_packets:]
    
#     # Create sample points axis
#     sample_points = np.arange(512)
    
#     # Create figure
#     fig = plt.figure(figsize=(15, 10))
    
#     # Plot title with clear description
#     plt.title(f'All Three Channels - {num_packets} Packets Stacked (Different Colors)')
    
#     # Create color maps for each channel (deeper colors)
#     colors1 = cm.Blues(np.linspace(1.0, 1.0, num_packets))
#     colors2 = cm.Greens(np.linspace(1.0, 1.0, num_packets))
#     colors3 = cm.Purples(np.linspace(1.0, 1.0, num_packets))
    
#     # Plot all packets for Channel 1 with different colors
#     for i in range(num_packets):
#         plt.plot(sample_points, line1_subset[i], color=colors1[i], linewidth=2.0)
        
#     # Plot all packets for Channel 2 with different colors
#     for i in range(num_packets):
#         plt.plot(sample_points, line2_subset[i], color=colors2[i], linewidth=2.0)
        
#     # Plot all packets for Channel 3 with different colors
#     for i in range(num_packets):
#         plt.plot(sample_points, line3_subset[i], color=colors3[i], linewidth=2.0)
    
#     # Add legend examples for the color ranges
#     plt.plot([], [], color=colors1[0], linewidth=2, label='Channel 1 (Blue shades)')
#     plt.plot([], [], color=colors2[0], linewidth=2, label='Channel 2 (Green shades)')
#     plt.plot([], [], color=colors3[0], linewidth=2, label='Channel 3 (Purple shades)')
    
#     plt.xlabel('Sample Points')
#     plt.ylabel('ADC Value')
#     plt.legend()
#     plt.grid(True)
    
#     plt.tight_layout()
    
#     # Save the figure
#     save_path = os.path.join(output_folder, f"{filename}_all_channels_colored_in_one.png")
#     plt.savefig(save_path, dpi=900)
#     print(f"Saved figure to: {save_path}")
    
#     # Close the figure to free memory
#     plt.close(fig)
    
#     return True

# def process_radar_files(base_path, folder_list, output_folder, num_packets=100):
#     """
#     批量處理雷達檔案並生成視覺化
    
#     Parameters:
#     base_path (str): 基礎路徑
#     folder_list (list): 資料夾列表
#     output_folder (str): 輸出資料夾
#     num_packets (int): 用於繪圖的封包數量
#     """
#     # 創建輸出資料夾
#     os.makedirs(output_folder, exist_ok=True)
    
#     # 記錄處理紀錄
#     log_file = os.path.join(output_folder, "visualization_log.txt")
#     with open(log_file, "w") as f:
#         f.write(f"批量處理開始時間: {pd.Timestamp.now()}\n")
#         f.write(f"處理的資料夾: {folder_list}\n")
#         f.write(f"使用的封包數量: {num_packets}\n\n")
    
#     # 計數器
#     success_count = 0
#     fail_count = 0
    
#     # 遍歷每個資料夾
#     for folder in folder_list:
#         folder_path = os.path.join(base_path, folder)
#         if not os.path.exists(folder_path):
#             print(f"警告: 資料夾 {folder_path} 不存在，將跳過")
#             with open(log_file, "a") as f:
#                 f.write(f"警告: 資料夾 {folder_path} 不存在，已跳過\n")
#             continue
        
#         # 尋找資料夾中的所有雷達CSV檔案
#         radar_files = glob.glob(os.path.join(folder_path, "*radar*.csv"))
        
#         if not radar_files:
#             print(f"警告: 在 {folder_path} 中找不到雷達CSV檔案，將跳過")
#             with open(log_file, "a") as f:
#                 f.write(f"警告: 在 {folder_path} 中找不到雷達CSV檔案，已跳過\n")
#             continue
        
#         print(f"開始處理資料夾 {folder}，找到 {len(radar_files)} 個雷達檔案")
        
#         # 處理每個雷達檔案
#         for radar_file in radar_files:
#             try:
#                 print(f"處理檔案: {radar_file}")
                
#                 # 添加資料夾名稱到檔案名前綴，全部存放在同一個資料夾
#                 filename_prefix = f"{folder}_"
                
#                 # 處理並保存圖像
#                 success1 = plot_colored_stacked_waveforms(radar_file, num_packets=num_packets, output_folder=output_folder, filename_prefix=filename_prefix)
#                 success2 = plot_all_channels_colored_in_one(radar_file, num_packets=num_packets, output_folder=output_folder, filename_prefix=filename_prefix)
                
#                 if success1 and success2:
#                     success_count += 1
#                     with open(log_file, "a") as f:
#                         f.write(f"成功: {radar_file}\n")
#                 else:
#                     fail_count += 1
#                     with open(log_file, "a") as f:
#                         f.write(f"失敗: {radar_file}\n")
#             except Exception as e:
#                 fail_count += 1
#                 print(f"處理 {radar_file} 時發生錯誤: {e}")
#                 with open(log_file, "a") as f:
#                     f.write(f"錯誤: {radar_file}, 原因: {str(e)}\n")
#                     import traceback
#                     f.write(traceback.format_exc() + "\n")
    
#     # 記錄處理結束時間和統計
#     with open(log_file, "a") as f:
#         f.write(f"\n批量處理結束時間: {pd.Timestamp.now()}\n")
#         f.write(f"成功處理: {success_count} 個檔案\n")
#         f.write(f"失敗處理: {fail_count} 個檔案\n")
    
#     print(f"批量處理完成! 成功處理: {success_count} 個檔案, 失敗處理: {fail_count} 個檔案")
#     print(f"處理紀錄已保存到: {log_file}")

# if __name__ == '__main__':
#     # 基礎路徑和輸出路徑
#     # path_folder = 'D:/new_wei_radar_dataset/'
#     # path_folder = 'D:/test_radar_dataset/'
#     path_folder = 'D:/wc_radar_dataset/'
#     output_base_path = 'ADC_data/'
    
#     # 讀取資料夾列表從JSON檔案
#     # with open('./new_dataset_split.json', "r") as f:
#     # with open('./test_dataset_split.json', "r") as f:
#     with open('./dataset_split_thesis_wc.json', "r") as f:
#         json_split = json.load(f)
    
#     # 使用驗證集的資料夾列表
#     folder_list_filter = json_split['train']
    
#     # 批量處理所有資料夾
#     process_radar_files(path_folder, folder_list_filter, output_base_path, num_packets=1)

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
import matplotlib.cm as cm
import os
import json
import glob
warnings.filterwarnings("ignore")

def read_radar_data(radar_path):
    """
    Read radar data CSV file and reshape it to correct dimensions
    """
    try:
        radar_data_csv = pd.read_csv(radar_path, header=None)
        print("read_radar_data", len(radar_data_csv)/512/20)
        
        # Using the original column indices
        line1_np = np.reshape(radar_data_csv[1], (int(len(radar_data_csv)/512), 512))
        line2_np = np.reshape(radar_data_csv[2], (int(len(radar_data_csv)/512), 512))
        line3_np = np.reshape(radar_data_csv[3], (int(len(radar_data_csv)/512), 512))
        
        return line1_np, line2_np, line3_np
    except Exception as e:
        print(f"Error reading {radar_path}: {e}")
        return None

def plot_colored_stacked_waveforms(radar_path, num_packets=100, output_folder='bin/', filename_prefix=''):
    """
    Plot stacked waveforms using different colors for each packet without transparency
    Save each channel as a separate figure
    
    Parameters:
    radar_path (str): Path to the radar data file
    num_packets (int): Number of packets to stack
    output_folder (str): Folder to save the output images
    filename_prefix (str): 前綴添加到檔案名稱
    """
    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)
    
    # Get base filename for saving
    base_filename = os.path.basename(radar_path).replace('.csv', '')
    if filename_prefix:
        filename = f"{filename_prefix}{base_filename}"
    else:
        filename = base_filename
    
    # Read radar data
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    line1, line2, line3 = radar_data
    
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
    
    # Create color maps for each channel (blue, green, red)
    colors1 = ['blue'] * num_packets  # Channel 1: Blue
    colors2 = ['green'] * num_packets  # Channel 2: Green  
    colors3 = ['red'] * num_packets    # Channel 3: Red
    
    # Save Channel 1 separately
    fig1 = plt.figure(figsize=(15, 6))
    plt.title(f'Stacked Waveforms of {num_packets} Packets - Channel 1')
    for i in range(num_packets):
        plt.plot(sample_points, line1_subset[i], color=colors1[i], linewidth=2.0)
    plt.xlabel('Sample Points')
    plt.ylabel('ADC Value')
    plt.grid(True)
    plt.tight_layout()
    save_path1 = os.path.join(output_folder, f"{filename}_channel1.png")
    plt.savefig(save_path1, dpi=900)
    print(f"Saved Channel 1 figure to: {save_path1}")
    plt.close(fig1)
    
    # Save Channel 2 separately
    fig2 = plt.figure(figsize=(15, 6))
    plt.title(f'Stacked Waveforms of {num_packets} Packets - Channel 2')
    for i in range(num_packets):
        plt.plot(sample_points, line2_subset[i], color=colors2[i], linewidth=2.0)
    plt.xlabel('Sample Points')
    plt.ylabel('ADC Value')
    plt.grid(True)
    plt.tight_layout()
    save_path2 = os.path.join(output_folder, f"{filename}_channel2.png")
    plt.savefig(save_path2, dpi=900)
    print(f"Saved Channel 2 figure to: {save_path2}")
    plt.close(fig2)
    
    # Save Channel 3 separately
    fig3 = plt.figure(figsize=(15, 6))
    plt.title(f'Stacked Waveforms of {num_packets} Packets - Channel 3')
    for i in range(num_packets):
        plt.plot(sample_points, line3_subset[i], color=colors3[i], linewidth=2.0)
    plt.xlabel('Sample Points')
    plt.ylabel('ADC Value')
    plt.grid(True)
    plt.tight_layout()
    save_path3 = os.path.join(output_folder, f"{filename}_channel3.png")
    plt.savefig(save_path3, dpi=900)
    print(f"Saved Channel 3 figure to: {save_path3}")
    plt.close(fig3)
    
    return True

def plot_all_channels_colored_in_one(radar_path, num_packets=100, output_folder='bin/', filename_prefix=''):
    """
    Plot all three channels with different colored packets stacked on a single plot
    
    Parameters:
    radar_path (str): Path to the radar data file
    num_packets (int): Number of packets to stack
    output_folder (str): Folder to save the output images
    filename_prefix (str): 前綴添加到檔案名稱
    """
    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)
    
    # Get base filename for saving
    base_filename = os.path.basename(radar_path).replace('.csv', '')
    if filename_prefix:
        filename = f"{filename_prefix}{base_filename}"
    else:
        filename = base_filename
    
    # Read radar data
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    line1, line2, line3 = radar_data
    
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
    fig = plt.figure(figsize=(15, 10))
    
    # Plot title with clear description
    # plt.title(f'All Three Channels - {num_packets} Packets Stacked (Different Colors)')
    plt.title(f'All Three Channels - Raw Signal')
    
    # Create color arrays for each channel (blue, green, red)
    colors1 = ['blue'] * num_packets  # Channel 1: Blue
    colors2 = ['green'] * num_packets  # Channel 2: Green  
    colors3 = ['red'] * num_packets    # Channel 3: Red
    
    # Plot all packets for Channel 1 with blue color
    for i in range(num_packets):
        plt.plot(sample_points, line1_subset[i], color=colors1[i], linewidth=3.0)
        
    # Plot all packets for Channel 2 with green color
    for i in range(num_packets):
        plt.plot(sample_points, line2_subset[i], color=colors2[i], linewidth=3.0)
        
    # Plot all packets for Channel 3 with red color
    for i in range(num_packets):
        plt.plot(sample_points, line3_subset[i], color=colors3[i], linewidth=3.0)
    
    # Add legend examples for the color ranges
    plt.plot([], [], color='blue', linewidth=3, label='Channel 1 (Blue)')
    plt.plot([], [], color='green', linewidth=3, label='Channel 2 (Green)')
    plt.plot([], [], color='red', linewidth=3, label='Channel 3 (Red)')
    
    plt.xlabel('Sample Points')
    plt.ylabel('ADC Value')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    
    # Save the figure
    save_path = os.path.join(output_folder, f"{filename}_all_channels_colored_in_one.png")
    plt.savefig(save_path, dpi=900)
    print(f"Saved figure to: {save_path}")
    
    # Close the figure to free memory
    plt.close(fig)
    
    return True

def process_radar_files(base_path, folder_list, output_folder, num_packets=100):
    """
    批量處理雷達檔案並生成視覺化
    
    Parameters:
    base_path (str): 基礎路徑
    folder_list (list): 資料夾列表
    output_folder (str): 輸出資料夾
    num_packets (int): 用於繪圖的封包數量
    """
    # 創建輸出資料夾
    os.makedirs(output_folder, exist_ok=True)
    
    # 記錄處理紀錄
    log_file = os.path.join(output_folder, "visualization_log.txt")
    with open(log_file, "w") as f:
        f.write(f"批量處理開始時間: {pd.Timestamp.now()}\n")
        f.write(f"處理的資料夾: {folder_list}\n")
        f.write(f"使用的封包數量: {num_packets}\n\n")
    
    # 計數器
    success_count = 0
    fail_count = 0
    
    # 遍歷每個資料夾
    for folder in folder_list:
        folder_path = os.path.join(base_path, folder)
        if not os.path.exists(folder_path):
            print(f"警告: 資料夾 {folder_path} 不存在，將跳過")
            with open(log_file, "a") as f:
                f.write(f"警告: 資料夾 {folder_path} 不存在，已跳過\n")
            continue
        
        # 尋找資料夾中的所有雷達CSV檔案
        radar_files = glob.glob(os.path.join(folder_path, "*radar*.csv"))
        
        if not radar_files:
            print(f"警告: 在 {folder_path} 中找不到雷達CSV檔案，將跳過")
            with open(log_file, "a") as f:
                f.write(f"警告: 在 {folder_path} 中找不到雷達CSV檔案，已跳過\n")
            continue
        
        print(f"開始處理資料夾 {folder}，找到 {len(radar_files)} 個雷達檔案")
        
        # 處理每個雷達檔案
        for radar_file in radar_files:
            try:
                print(f"處理檔案: {radar_file}")
                
                # 添加資料夾名稱到檔案名前綴，全部存放在同一個資料夾
                filename_prefix = f"{folder}_"
                
                # 處理並保存圖像
                success1 = plot_colored_stacked_waveforms(radar_file, num_packets=num_packets, output_folder=output_folder, filename_prefix=filename_prefix)
                success2 = plot_all_channels_colored_in_one(radar_file, num_packets=num_packets, output_folder=output_folder, filename_prefix=filename_prefix)
                
                if success1 and success2:
                    success_count += 1
                    with open(log_file, "a") as f:
                        f.write(f"成功: {radar_file}\n")
                else:
                    fail_count += 1
                    with open(log_file, "a") as f:
                        f.write(f"失敗: {radar_file}\n")
            except Exception as e:
                fail_count += 1
                print(f"處理 {radar_file} 時發生錯誤: {e}")
                with open(log_file, "a") as f:
                    f.write(f"錯誤: {radar_file}, 原因: {str(e)}\n")
                    import traceback
                    f.write(traceback.format_exc() + "\n")
    
    # 記錄處理結束時間和統計
    with open(log_file, "a") as f:
        f.write(f"\n批量處理結束時間: {pd.Timestamp.now()}\n")
        f.write(f"成功處理: {success_count} 個檔案\n")
        f.write(f"失敗處理: {fail_count} 個檔案\n")
    
    print(f"批量處理完成! 成功處理: {success_count} 個檔案, 失敗處理: {fail_count} 個檔案")
    print(f"處理紀錄已保存到: {log_file}")

if __name__ == '__main__':
    # 基礎路徑和輸出路徑
    # path_folder = 'D:/new_wei_radar_dataset/'
    # path_folder = 'D:/test_radar_dataset/'
    path_folder = 'D:/wc_radar_dataset/'
    output_base_path = 'ADC_data/'
    
    # 讀取資料夾列表從JSON檔案
    # with open('./new_dataset_split.json', "r") as f:
    # with open('./test_dataset_split.json', "r") as f:
    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
    
    # 使用驗證集的資料夾列表
    # 如果你想要累加多個資料集
    folder_list_filter = []
    folder_list_filter += json_split['train']
    folder_list_filter += json_split['val']
    folder_list_filter += json_split['run_4']  # 如果這個key存在
    
    # 批量處理所有資料夾
    process_radar_files(path_folder, folder_list_filter, output_base_path, num_packets=1)