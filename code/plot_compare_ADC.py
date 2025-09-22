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
    try:
        radar_data_csv = pd.read_csv(radar_path, header=None)
        print(f"Reading {radar_path}... Length: {len(radar_data_csv)/512/20:.2f} seconds")
        
        # Using the original column indices
        line1_np = np.reshape(radar_data_csv[1], (int(len(radar_data_csv)/512), 512))
        line2_np = np.reshape(radar_data_csv[2], (int(len(radar_data_csv)/512), 512))
        line3_np = np.reshape(radar_data_csv[3], (int(len(radar_data_csv)/512), 512))
        
        return line1_np, line2_np, line3_np
    except Exception as e:
        print(f"Error reading {radar_path}: {e}")
        return None

def plot_same_channel_from_multiple_files(radar_paths, channel_index, num_packets=100, output_folder='bin/', filename_prefix='', show_plot=True):
    """
    將多個檔案的同一通道資料疊在一起顯示
    
    Parameters:
    radar_paths (list): 多個雷達CSV檔案的路徑列表
    channel_index (int): 要顯示的通道索引 (0, 1, 2 分別代表第1, 2, 3通道)
    num_packets (int): 每個檔案要顯示的封包數量
    output_folder (str): 輸出資料夾
    filename_prefix (str): 檔案名稱前綴
    show_plot (bool): 是否顯示圖形
    
    Returns:
    bool: 是否成功處理
    """
    if len(radar_paths) == 0:
        print("No radar files provided")
        return False
    
    # 確保輸出資料夾存在
    os.makedirs(output_folder, exist_ok=True)
    
    # 準備顏色方案 - 為每個檔案使用不同的顏色範圍
    color_maps = [
        cm.Blues,   # 第一個檔案使用藍色系
        cm.Greens,  # 第二個檔案使用綠色系 
        cm.Purples, # 第三個檔案使用紫色系
        cm.Reds,    # 額外顏色，以防有更多檔案
        cm.Oranges,
        cm.YlOrBr
    ]
    
    # 為每個檔案載入資料
    file_data = []
    file_names = []
    
    for i, radar_path in enumerate(radar_paths):
        data = read_radar_data(radar_path)
        if data is None:
            print(f"Skipping file {radar_path} due to read error")
            continue
            
        file_data.append(data)
        file_names.append(os.path.basename(radar_path).replace('.csv', ''))
    
    if len(file_data) == 0:
        print("Could not read any of the provided radar files")
        return False
        
    # 創建圖表
    fig = plt.figure(figsize=(15, 10))
    
    # 設定標題
    channel_names = ["Channel 1", "Channel 2", "Channel 3"]
    plt.title(f'Comparison of {channel_names[channel_index]} from Multiple Files ({num_packets} Packets per File)')
    
    # 準備X軸
    sample_points = np.arange(512)
    
    # 為每個檔案繪製資料
    for i, (data, file_name) in enumerate(zip(file_data, file_names)):
        if i >= len(color_maps):
            print(f"Warning: Only the first {len(color_maps)} files will have distinct color schemes")
            continue
            
        # 選擇對應通道的資料
        channel_data = data[channel_index]
        
        # 確保我們有足夠的封包
        if len(channel_data) < num_packets:
            print(f"Warning: {file_name} only has {len(channel_data)} packets, using all of them")
            packets_to_use = len(channel_data)
        else:
            packets_to_use = num_packets
        
        # 取最後的num_packets個封包
        subset_data = channel_data[-packets_to_use:]
        
        # 建立顏色漸層
        colors = color_maps[i](np.linspace(0.3, 1.0, packets_to_use))
        
        # 繪製每個封包
        for j, packet in enumerate(subset_data):
            plt.plot(sample_points, packet, color=colors[j], linewidth=0.8)
        
        # 為每個檔案添加圖例
        plt.plot([], [], color=colors[0], linewidth=2, label=f'{file_name}')
    
    # 添加軸標籤和圖例
    plt.xlabel('Sample Points')
    plt.ylabel('ADC Value')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    
    # 生成輸出檔案名稱
    if filename_prefix:
        save_filename = f"{filename_prefix}_channel{channel_index+1}_comparison.png"
    else:
        save_filename = f"channel{channel_index+1}_comparison.png"
    
    # 保存圖像
    save_path = os.path.join(output_folder, save_filename)
    plt.savefig(save_path, dpi=900)
    print(f"Saved figure to: {save_path}")
    
    # 如果需要顯示圖形
    if show_plot:
        plt.show()
    else:
        # 關閉圖表釋放記憶體
        plt.close(fig)
    
    return True

def compare_all_channels_from_multiple_files(radar_paths, num_packets=100, output_folder='bin/', filename_prefix='', show_plot=True):
    """
    比較多個檔案的所有通道，為每個通道生成單獨的對比圖
    
    Parameters:
    radar_paths (list): 多個雷達CSV檔案的路徑列表
    num_packets (int): 每個檔案要顯示的封包數量
    output_folder (str): 輸出資料夾
    filename_prefix (str): 檔案名稱前綴
    show_plot (bool): 是否顯示圖形
    
    Returns:
    bool: 是否全部成功處理
    """
    # 確保輸出資料夾存在
    os.makedirs(output_folder, exist_ok=True)
    
    # 處理每個通道
    success = True
    for channel_idx in range(3):  # 3個通道
        channel_success = plot_same_channel_from_multiple_files(
            radar_paths, channel_idx, num_packets, output_folder, filename_prefix, show_plot
        )
        if not channel_success:
            success = False
            print(f"Failed to process channel {channel_idx+1}")
    
    return success

if __name__ == '__main__':
    # 三個要比較的檔案路徑
    # radar_path1 = r'D:\new_wei_radar_dataset\0312bed01\BESTradar_0312bed01_2025-03-11 13_58_20.csv'  # 鐵床上
    # radar_path2 = r'D:\new_wei_radar_dataset\0312bed04\BESTradar_0312bed04_2025-03-11 14_36_00.csv'  # 無
    # radar_path3 = r'D:\new_wei_radar_dataset\0312bed07\BESTradar_0312bed07_2025-03-11 14_53_10.csv'  # 鐵床下

    # 鐵床上
    # radar_path1 = r'D:/test_radar_dataset/bed_40m_01/BESTradar_bed_40m_01_2025-03-12 16_33_00.csv'  # 鐵床上
    # radar_path2 = r'D:/test_radar_dataset/bed_60m_01/BESTradar_bed_60m_01_2025-03-12 15_58_20.csv'  # 無
    # radar_path3 = r'D:/test_radar_dataset/bed_75m_01/BESTradar_bed_75m_01_2025-03-12 15_22_30.csv'  # 鐵床下

    # 純床墊
    # radar_path1 = r'D:/test_radar_dataset/bed_40b_01/BESTradar_bed_40b_01_2025-03-12 16_50_30.csv'  # 鐵床上
    # radar_path2 = r'D:/test_radar_dataset/bed_60b_01/BESTradar_bed_60b_01_2025-03-12 16_09_10.csv'  # 無
    # radar_path3 = r'D:/test_radar_dataset/bed_75b_01/BESTradar_bed_75b_01_2025-03-12 15_32_40.csv'  # 鐵床下

    # 鐵床下
    # radar_path1 = r'D:/test_radar_dataset/bed_40bm_01/BESTradar_bed_40bm_01_2025-03-12 17_01_40.csv'  # 鐵床上
    # radar_path2 = r'D:/test_radar_dataset/bed_60bm_01/BESTradar_bed_60bm_01_2025-03-12 16_20_00.csv'  # 無
    # radar_path3 = r'D:/test_radar_dataset/bed_75bm_01/BESTradar_bed_75bm_01_2025-03-12 15_43_20.csv'  # 鐵床下

    # 40公分
    # radar_path1 = r'D:/test_radar_dataset/bed_40m_01/BESTradar_bed_40m_01_2025-03-12 16_33_00.csv'  # 鐵床上
    # radar_path2 = r'D:/test_radar_dataset/bed_40b_01/BESTradar_bed_40b_01_2025-03-12 16_50_30.csv'  # 鐵床上
    # radar_path3 = r'D:/test_radar_dataset/bed_40bm_01/BESTradar_bed_40bm_01_2025-03-12 17_01_40.csv'  # 鐵床上

    # 60公分
    # radar_path1 = r'D:/test_radar_dataset/bed_60m_01/BESTradar_bed_60m_01_2025-03-12 15_58_20.csv'  # 無
    # radar_path2 = r'D:/test_radar_dataset/bed_60b_01/BESTradar_bed_60b_01_2025-03-12 16_09_10.csv'  # 無
    # radar_path3 = r'D:/test_radar_dataset/bed_60bm_01/BESTradar_bed_60bm_01_2025-03-12 16_20_00.csv'  # 無

    # 75公分
    radar_path1 = r'D:/test_radar_dataset/bed_75m_01/BESTradar_bed_75m_01_2025-03-12 15_22_30.csv'  # 鐵床下
    radar_path2 = r'D:/test_radar_dataset/bed_75b_01/BESTradar_bed_75b_01_2025-03-12 15_32_40.csv'  # 鐵床下
    radar_path3 = r'D:/test_radar_dataset/bed_75bm_01/BESTradar_bed_75bm_01_2025-03-12 15_43_20.csv'  # 鐵床下


    # 將三個檔案路徑放入列表
    radar_paths = [radar_path1, radar_path2, radar_path3]
    
    # 輸出資料夾
    output_folder = 'bin/'
    
    # 比較所有通道，並顯示圖形
    compare_all_channels_from_multiple_files(
        radar_paths, 
        num_packets=100, 
        output_folder=output_folder, 
        filename_prefix='multi_file_comparison',
        show_plot=True  # 設為True表示要顯示圖形
    )