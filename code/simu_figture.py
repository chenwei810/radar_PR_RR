import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 全局設置（與你的原始程式碼一致）
plt.rcParams.update({'font.size': 14})

def plot_simulation_three_channels(csv_path, start_time=0, duration=None, sampling_rate=20):
    """
    繪製雷達模擬數據的三個通道圖表
    
    Parameters:
    csv_path (str): CSV文件的路徑
    start_time (float): 起始時間點（秒）
    duration (float): 持續時間（秒），None表示使用全部數據
    sampling_rate (int): 採樣頻率（Hz）
    """
    try:
        # 讀取CSV數據
        print(f"Reading {csv_path}...")
        csv_data = pd.read_csv(csv_path, header=None)
        
        # 提取三個通道的數據
        channel1 = csv_data.iloc[:, 0].dropna().values
        channel2 = csv_data.iloc[:, 1].dropna().values  
        channel3 = csv_data.iloc[:, 2].dropna().values
        
        # 確保三個通道長度一致
        min_length = min(len(channel1), len(channel2), len(channel3))
        channel1 = channel1[:min_length]
        channel2 = channel2[:min_length]
        channel3 = channel3[:min_length]
        
        # 計算總時長
        total_seconds = len(channel1) / sampling_rate
        print(f"Total length: {total_seconds:.2f} seconds ({len(channel1)} data points)")
        
        # 處理時間範圍
        if duration is None:
            duration = total_seconds - start_time
        
        # 計算起始和結束的樣本點
        start_sample = int(start_time * sampling_rate)
        end_sample = int((start_time + duration) * sampling_rate)
        
        # 檢查範圍有效性
        if start_sample < 0 or end_sample > len(channel1) or start_sample >= end_sample:
            print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
            return False
        
        # 截取指定範圍的數據
        channel1_plot = channel1[start_sample:end_sample]
        channel2_plot = channel2[start_sample:end_sample]
        channel3_plot = channel3[start_sample:end_sample]
        
        # 創建時間軸（相對時間，從0開始）
        time_axis = np.arange(len(channel1_plot)) / sampling_rate
        
        print(f"正在繪製時間範圍 {start_time}-{start_time+duration}秒，共 {len(channel1_plot)} 個數據點...")
        
        # 創建圖形 - 三個子圖（與你的原始程式碼風格一致）
        plt.figure(figsize=(18, 12))
        
        # 第一個子圖：Channel 1
        plt.subplot(3, 1, 1)
        plt.plot(time_axis, channel1_plot, linewidth=1.5)
        plt.title("Radar Simulation Data Channel 1", fontsize=18)
        plt.ylabel("Amplitude", fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.xlim(0, duration)
        
        # 第二個子圖：Channel 2
        plt.subplot(3, 1, 2)
        plt.plot(time_axis, channel2_plot, linewidth=1.5)
        plt.title("Radar Simulation Data Channel 2", fontsize=18)
        plt.ylabel("Amplitude", fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.xlim(0, duration)
        
        # 第三個子圖：Channel 3
        plt.subplot(3, 1, 3)
        plt.plot(time_axis, channel3_plot, linewidth=1.5)
        plt.title("Radar Simulation Data Channel 3", fontsize=18)
        plt.ylabel("Amplitude", fontsize=16)
        plt.xlabel("Time(s)", fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.xlim(0, duration)
        
        # 調整圖形佈局
        plt.tight_layout(pad=2.0)
        plt.show()
        
        # 打印統計信息
        print(f"\n統計信息:")
        print(f"Channel 1 - 範圍: {np.min(channel1_plot):.3f} ~ {np.max(channel1_plot):.3f}")
        print(f"Channel 2 - 範圍: {np.min(channel2_plot):.3f} ~ {np.max(channel2_plot):.3f}")
        print(f"Channel 3 - 範圍: {np.min(channel3_plot):.3f} ~ {np.max(channel3_plot):.3f}")
        
        return True
        
    except Exception as e:
        print(f"Error reading or plotting {csv_path}: {e}")
        return False

def plot_simulation_single_channel(csv_path, channel=0, start_time=0, duration=None, sampling_rate=20):
    """
    繪製雷達模擬數據的單個通道圖表
    
    Parameters:
    csv_path (str): CSV文件的路徑
    channel (int): 要繪製的通道 (0, 1, or 2)
    start_time (float): 起始時間點（秒）
    duration (float): 持續時間（秒），None表示使用全部數據
    sampling_rate (int): 採樣頻率（Hz）
    """
    try:
        # 讀取CSV數據
        csv_data = pd.read_csv(csv_path, header=None)
        
        # 提取指定通道的數據
        if channel == 0:
            channel_data = csv_data.iloc[:, 0].dropna().values
            channel_name = "Channel 1"
        elif channel == 1:
            channel_data = csv_data.iloc[:, 1].dropna().values
            channel_name = "Channel 2"
        elif channel == 2:
            channel_data = csv_data.iloc[:, 2].dropna().values
            channel_name = "Channel 3"
        else:
            print("錯誤：通道編號必須是 0, 1, 或 2")
            return False
        
        # 計算總時長
        total_seconds = len(channel_data) / sampling_rate
        
        # 處理時間範圍
        if duration is None:
            duration = total_seconds - start_time
        
        # 計算起始和結束的樣本點
        start_sample = int(start_time * sampling_rate)
        end_sample = int((start_time + duration) * sampling_rate)
        
        # 檢查範圍有效性
        if start_sample < 0 or end_sample > len(channel_data) or start_sample >= end_sample:
            print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
            return False
        
        # 截取指定範圍的數據
        channel_plot = channel_data[start_sample:end_sample]
        
        # 創建時間軸（相對時間，從0開始）
        time_axis = np.arange(len(channel_plot)) / sampling_rate
        
        # 創建圖形
        plt.figure(figsize=(15, 4))
        plt.plot(time_axis, channel_plot, linewidth=1.5)
        plt.title(f"Radar Simulation Data {channel_name}", fontsize=18)
        plt.ylabel("Amplitude", fontsize=16)
        plt.xlabel("Time(s)", fontsize=16)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.xlim(0, duration)
        
        plt.tight_layout()
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"Error reading or plotting {csv_path}: {e}")
        return False

if __name__ == '__main__':
    # 使用範例
    csv_path = r'C:\Users\Best\Workspace\radar_PR_RR 工作一\deeplearning\dataset_10s\simu\simu_50_76.csv'  # 你的CSV文件路徑

    
    # 繪製三個通道的完整圖表
    print("繪製三個通道的完整數據...")
    plot_simulation_three_channels(csv_path)
    
    # 也可以繪製指定時間範圍的數據
    # plot_simulation_three_channels(csv_path, start_time=2, duration=6)
    
    # 或者只繪製單個通道
    # plot_simulation_single_channel(csv_path, channel=0, start_time=0, duration=10)