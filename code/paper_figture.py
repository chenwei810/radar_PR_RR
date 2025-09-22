import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import traceback

# 全局設置
plt.rcParams.update({'font.size': 14})

# 雷達相位提取類
class radar_extract_phase:
    def __init__(self, fixed_bin=None, max_buffer_size=1000):
        self.fft_data_amp = []
        self.angle_fft = []
        self.low_distance_list = []
        self.max_loc = 0
        self.breathing_rate = []
        self.heart_rate = []
        self.max_energy_bin = None
        self.max_energy_values = []
        self.fixed_bin = fixed_bin  # 新增固定bin參數
        self.max_buffer_size = max_buffer_size  # 增加緩衝區大小參數
        
    def update(self, data, distance):
        radar_fft = np.fft.fft(data[-1][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 計算FFT振幅
        current_fft_amp = np.abs(radar_fft)
        self.fft_data_amp.append(current_fft_amp)
        self.angle_fft.append(np.arctan2(imag_part, real_part))
        
        # 控制資料量，根據自訂的最大緩衝區大小
        if len(self.fft_data_amp) > self.max_buffer_size:
            del self.fft_data_amp[0]
            del self.angle_fft[0]
        
        # 如果有指定固定bin，則使用該bin
        if self.fixed_bin is not None:
            self.max_loc = self.fixed_bin
        else:
            # 尋找能量最大的bin
            if len(self.fft_data_amp) > 20:
                # 使用滑動窗口計算，只取最近10秒(200個樣本)的數據
                window_size = min(200, len(self.fft_data_amp))
                recent_data = np.array(self.fft_data_amp)[-window_size:]
                
                # 計算每個bin的平均能量
                avg_energy = np.mean(recent_data[:, 10:50], axis=0)
                self.max_energy_bin = np.argmax(avg_energy) + 10
                self.max_energy_values = avg_energy
            else:
                # 如果資料不夠，直接使用最新的一筆資料
                energy_bins = current_fft_amp[10:50]
                self.max_energy_bin = np.argmax(energy_bins) + 10
                self.max_energy_values = energy_bins
            
            # 使用能量最大的bin作為目標bin
            self.max_loc = self.max_energy_bin
            
        # 計算相位
        angle_fft_last = np.array(self.angle_fft)[:, self.max_loc]
        angle_fft_last = np.unwrap(angle_fft_last)
        
        # 計算相位差
        angle_fft_last2 = []
        try:
            for i in range(1, len(angle_fft_last), 1):
                angle_fft_last2.append(angle_fft_last[i] - angle_fft_last[i-1])
        except:
            print('order1 error')
            
        angle_fft_last_ma = np.array(angle_fft_last2)
        
        if len(angle_fft_last_ma) == 0:
            return [0]
        return angle_fft_last_ma

# 讀取雷達數據函數
def read_radar_data(radar_path):
    try:
        radar_data_csv = pd.read_csv(radar_path, header=None)
        total_seconds = len(radar_data_csv)/512/20
        print(f"Reading {radar_path}... Length: {total_seconds:.2f} seconds ({int(len(radar_data_csv)/512)} time points)")
        line1_np = np.reshape(radar_data_csv[1].values, (int(len(radar_data_csv)/512), 512))
        line2_np = np.reshape(radar_data_csv[2].values, (int(len(radar_data_csv)/512), 512))
        line3_np = np.reshape(radar_data_csv[3].values, (int(len(radar_data_csv)/512), 512))
        return line1_np, line2_np, line3_np
    except Exception as e:
        print(f"Error reading {radar_path}: {e}")
        print(traceback.format_exc())
        return None

# 繪製Phase Wrapped和Phase Unwrapped圖
def plot_phase_wrap_unwrap(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    繪製雷達Phase Wrapped和Unwrapped圖，使用固定bin並處理指定時間範圍
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 創建圖形 - 兩個子圖
    plt.figure(figsize=(18, 10))
    
    # 第一個子圖：Phase Wrapped
    plt.subplot(2, 1, 1)
    plt.plot(relative_times, all_wrapped_phases)
    plt.title(f"Phase (radar) - Channel 3", fontsize=18)
    plt.ylabel("Radian", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 第二個子圖：Phase Unwrapped
    plt.subplot(2, 1, 2)
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    plt.plot(relative_times, unwrapped_phase)
    plt.title(f"Unwrap (radar) - Channel 3", fontsize=18)
    plt.ylabel("Radian", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 調整圖形佈局
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True

def plot_zero_padding(radar_path, channel=0, start_time=30, duration=20, fixed_bin=14):
    """
    繪製呼吸率信號經零填充至1024點的效果圖
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 定義z_score函數
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)
        std = np.std(data)
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算濾波後的RR信號（呼吸率）
    import filter
    filtered_RR = filter.butter_bandpass_filter(unwrapped_phase, 0.05, 0.6, samples_per_second, 4)
    
    # Z-Score標準化處理
    normalized_RR = z_score(filtered_RR)
    
    # 創建零填充效果
    # 假設我們取前400點有效數據，後面補0到1024點
    target_length = 1024
    actual_data_length = min(400, len(normalized_RR))  # 使用前400點或全部數據（如果不足400點）
    
    zero_padded_data = np.zeros(target_length)
    zero_padded_data[:actual_data_length] = normalized_RR[:actual_data_length]
    
    # 繪製零填充效果圖
    plt.figure(figsize=(12, 6))
    plt.title("Zero Padding", fontsize=16)
    plt.plot(range(target_length), zero_padded_data)
    plt.xlabel("Points", fontsize=14)
    plt.ylabel("Power", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 設置刻度大小
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # 顯示圖表
    plt.tight_layout()
    plt.show()
    
    return True

# 新增函數：繪製phase信號和FFT頻譜
def plot_phase_and_fft(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    繪製雷達Phase信號及其FFT頻譜
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 獲取解包的相位數據
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 創建圖形 - 兩個子圖
    plt.figure(figsize=(14, 10))
    
    # 第一張圖：時域相位信號
    plt.subplot(2, 1, 1)
    plt.title("Radar Phase Signal")
    plt.plot(relative_times, unwrapped_phase)
    plt.ylabel("Radian")
    plt.xlabel("Time(s)")
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xlim(0, duration)
    
    # 第二張圖：頻域 FFT 分析
    plt.subplot(2, 1, 2)
    plt.title("Radar Phase Signal FFT")
    
    # 計算FFT
    fft_result = np.abs(np.fft.fft(unwrapped_phase))
    freq = np.linspace(0.0, samples_per_second/2.0, len(fft_result)//2)*60  # 轉換為 BPM
    
    # 修改這裡的截斷值 - 找出對應 150 BPM 的索引
    max_bpm = 150
    max_index = np.where(freq <= max_bpm)[0][-1]  # 找出最接近 150 BPM 的索引
    
    # 建立修改後的 FFT 結果 - 將前10個點歸零
    modified_fft = fft_result.copy()
    modified_fft[:10] = 0  # 將前10個點歸零
    
    # 從索引3開始繪製
    plt.plot(freq[3:max_index+1], modified_fft[3:max_index+1])
    plt.ylabel("Amplitude")
    plt.xlabel("BPM")
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 調整圖表之間的距離，避免重疊
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True

def plot_unwrap_and_phase_derivative(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    繪製雷達Unwrapped Phase和Phase Derivative圖，使用固定bin並處理指定時間範圍
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算相位微分
    phase_derivative = []
    for i in range(1, len(unwrapped_phase)):
        phase_derivative.append(unwrapped_phase[i] - unwrapped_phase[i-1])
    
    # 微分時間點比原始時間點少一個
    derivative_times = relative_times[1:]
    
    # 創建圖形 - 兩個子圖
    plt.figure(figsize=(18, 10))
    
    # 第一個子圖：Unwrap Phase
    plt.subplot(2, 1, 1)
    plt.plot(relative_times, unwrapped_phase)
    plt.title(f"Unwrap (radar) - Channel 3", fontsize=18)
    plt.ylabel("Radian", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 第二個子圖：Phase Differentiation
    plt.subplot(2, 1, 2)
    plt.plot(derivative_times, phase_derivative)
    plt.title(f"Differentiation (radar) - Channel 3", fontsize=18)
    plt.ylabel("Radian/sample", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 調整圖形佈局
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True

def plot_differentiation_and_filtered_signals(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    繪製雷達相位微分以及濾波後的RR和PR信號
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算相位微分
    phase_derivative = []
    for i in range(1, len(unwrapped_phase)):
        phase_derivative.append(unwrapped_phase[i] - unwrapped_phase[i-1])
    
    # 微分時間點比原始時間點少一個
    derivative_times = relative_times[1:]
    
    # 計算濾波後的RR和PR信號
    # 使用butter_bandpass_filter進行帶通濾波
    import filter  # 確認這個模塊已被導入
    
    # 由於微分信號現在是相位差分，為了讓所有信號長度一致，我們將使用unwrapped_phase數據進行濾波
    # RR信號 - 典型呼吸頻率範圍 0.05-0.6 Hz (3-36 bpm)
    filtered_RR = filter.butter_bandpass_filter(unwrapped_phase, 0.05, 0.6, samples_per_second, 4)
    
    # PR信號 - 典型心率頻率範圍 1-2 Hz (60-120 bpm)
    filtered_PR = filter.butter_bandpass_filter(unwrapped_phase, 1, 1.5, samples_per_second, 6)
    
    # 創建圖形 - 三個子圖
    plt.figure(figsize=(18, 12))
    
    # 第一個子圖：Phase Differentiation
    plt.subplot(3, 1, 1)
    plt.plot(derivative_times, phase_derivative)
    plt.title(f"Phase Differentiation (radar) - Channel 3", fontsize=18)
    plt.ylabel("Radian/sample", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 第二個子圖：Filtered RR Signal
    plt.subplot(3, 1, 2)
    plt.plot(relative_times, filtered_RR)
    plt.title(f"Filtered RR Signal (radar) - Channel 3", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 第三個子圖：Filtered PR Signal
    plt.subplot(3, 1, 3)
    plt.plot(relative_times, filtered_PR)
    plt.title(f"Filtered PR Signal (radar) - Channel 3", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 調整圖形佈局
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True

def plot_raw_vs_normalized_signals(radar_path, channel=0, start_time=30, duration=20, fixed_bin=14):
    """
    繪製原始濾波信號與標準化後信號的對比圖，展示Z-Score標準化的效果
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 先定義z_score函數（直接從您的程式碼複製）
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)  # 平均值
        std = np.std(data)  # 標準差
        # 標準化後之結果
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算濾波後的RR和PR信號
    import filter  # 確認這個模塊已被導入
    
    # RR信號 - 典型呼吸頻率範圍 0.05-0.6 Hz (3-36 bpm)
    filtered_RR = filter.butter_bandpass_filter(unwrapped_phase, 0.05, 0.6, samples_per_second, 4)
    
    # PR信號 - 典型心率頻率範圍 1-2 Hz (60-120 bpm)
    filtered_PR = filter.butter_bandpass_filter(unwrapped_phase, 1, 1.5, samples_per_second, 6)
    
    # Z-Score標準化處理
    # 使用自定義的z_score函數進行標準化
    RR_normalized = z_score(filtered_RR)
    PR_normalized = z_score(filtered_PR)
    
    # 創建圖形 - 四個子圖
    plt.figure(figsize=(18, 12))
    
    # 第一個子圖：Filtered RR Signal
    plt.subplot(4, 1, 1)
    plt.plot(relative_times, filtered_RR)
    plt.title(f"Filtered_RR (radar) - Channel 3", fontsize=14)
    plt.ylabel("Amplitude", fontsize=12)
    plt.xlim(0, duration)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 第二個子圖：Normalized RR Signal (Z-Score)
    plt.subplot(4, 1, 2)
    plt.plot(relative_times, RR_normalized)
    plt.title(f"RR_raw (radar) - Channel 3", fontsize=14)
    plt.ylabel("Amplitude", fontsize=12)
    plt.xlim(0, duration)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 第三個子圖：Filtered PR Signal
    plt.subplot(4, 1, 3)
    plt.plot(relative_times, filtered_PR)
    plt.title(f"Filtered_PR (radar) - Channel 3", fontsize=14)
    plt.ylabel("Amplitude", fontsize=12)
    plt.xlim(0, duration)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 第四個子圖：Normalized PR Signal (Z-Score)
    plt.subplot(4, 1, 4)
    plt.plot(relative_times, PR_normalized)
    plt.title(f"PR_raw (radar) - Channel 3", fontsize=14)
    plt.ylabel("Amplitude", fontsize=12)
    plt.xlabel("Time(s)", fontsize=12)
    plt.xlim(0, duration)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 調整圖形佈局
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True

def plot_zero_padding_enhanced(radar_path, channel=1, start_time=30, duration=20, fixed_bin=16, normalization=True):
    """
    繪製呼吸率信號經零填充至1024點的效果圖 (增強版)
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    normalization (bool): 是否對信號進行Z-score標準化
    """
    # 定義z_score函數 (直接在函數內部重新定義)
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)
        std = np.std(data)
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算相位差分 - 這一步可能會產生更接近示例的結果
    phase_diff = np.diff(unwrapped_phase)
    phase_diff = np.append(phase_diff, 0)  # 補齊長度
    
    # 計算濾波後的RR信號（呼吸率）
    import filter
    # 根據您提到的主頻率為0.20 Hz (11.72 BPM)，設計適合的濾波器
    filtered_RR = filter.butter_bandpass_filter(phase_diff, 0.05, 0.3, samples_per_second, 4)
    
    # Z-Score標準化處理
    if normalization:
        normalized_RR = z_score(filtered_RR)
    else:
        normalized_RR = filtered_RR
    
    # 創建零填充效果
    target_length = 1024
    actual_data_length = min(400, len(normalized_RR))  # 使用前400點或全部數據
    
    zero_padded_data = np.zeros(target_length)
    zero_padded_data[:actual_data_length] = normalized_RR[:actual_data_length]
    
    # 繪製零填充效果圖
    plt.figure(figsize=(12, 6))
    plt.title("Zero Padding", fontsize=16)
    plt.plot(range(target_length), zero_padded_data)
    plt.xlabel("Points", fontsize=14)
    plt.ylabel("Power", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 添加標記實際數據範圍的垂直線
    plt.axvline(x=actual_data_length, color='r', linestyle='--', label=f'Actual Data Length: {actual_data_length}')
    # plt.axvline(x=actual_data_length, color='r', linestyle='--')
    plt.legend()
    
    # 設置刻度大小
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    
    # 顯示圖表
    plt.tight_layout()
    plt.show()
    
    return zero_padded_data

def plot_signal_fft_enhanced(radar_path, channel=1, start_time=30, duration=20, fixed_bin=14, signal_type='RR', show_peaks=True):
    """
    繪製信號的FFT頻譜圖 (增強版)
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    signal_type (str): 信號類型，'RR' 為呼吸率信號，'PR' 為心率信號
    show_peaks (bool): 是否在圖表上標記峰值
    """
    # 定義z_score函數
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)
        std = np.std(data)
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算濾波後的信號
    import filter
    if signal_type == 'RR':
        # 呼吸率信號 - 典型頻率範圍 0.05-0.6 Hz (3-36 bpm)
        filtered_signal = filter.butter_bandpass_filter(unwrapped_phase, 0.05, 0.6, samples_per_second, 4)
        title_prefix = "Respiratory Rate"
        max_display_freq = 2.5  # Hz
    else:  # PR
        # 心率信號 - 典型頻率範圍 1-2 Hz (60-120 bpm)
        filtered_signal = filter.butter_bandpass_filter(unwrapped_phase, 0.05, 2.5, samples_per_second, 6)
        title_prefix = "Pulse Rate"
        max_display_freq = 2.5  # Hz
    
    # Z-Score標準化處理
    normalized_signal = z_score(filtered_signal)
    
    # 建立1024點的信號 (零填充)
    target_length = 1024
    actual_data_length = min(400, len(normalized_signal))  
    zero_padded_data = np.zeros(target_length)
    zero_padded_data[:actual_data_length] = normalized_signal[:actual_data_length]
    
    # 計算FFT
    fft_result = np.fft.fft(zero_padded_data)
    fft_magnitude = np.abs(fft_result)
    
    # 計算頻率軸
    freq_axis = np.fft.fftfreq(target_length, d=1/samples_per_second)
    
    # 只取正頻率部分
    positive_freq_indices = np.where(freq_axis >= 0)
    positive_freqs = freq_axis[positive_freq_indices]
    positive_magnitude = fft_magnitude[positive_freq_indices]
    
    # 限制頻率範圍
    freq_indices = np.where(positive_freqs <= max_display_freq)
    plot_freqs = positive_freqs[freq_indices]
    plot_magnitude = positive_magnitude[freq_indices]
    
    # 畫FFT圖
    plt.figure(figsize=(8, 6))
    plt.plot(plot_freqs, plot_magnitude)
    plt.title("Radar Signal FFT", fontsize=16)  # 可以根據需要改為 f"{title_prefix} FFT"
    plt.xlabel("Frequency(Hz)", fontsize=14)  # 注意這裡沒有空格
    plt.ylabel("Power", fontsize=14)
    # 移除格線
    plt.grid(True, linestyle='-', alpha=0.5)

    # 確保顯示到指定的最大頻率
    plt.xlim(0, max_display_freq)

    # 設置y軸範圍，確保有足夠的頂部空間
    max_y = max(plot_magnitude)
    plt.ylim(0, max_y * 1.1)  # 頂部增加10%的空間

    # 設置刻度大小
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 調整圖表布局，增加邊距
    plt.tight_layout(pad=1.2)  # 增加內邊距

    # 設置圖表的邊界
    # plt.gcf().subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95)

    plt.show()
    
    # 返回找到的主要頻率
    peak_freq_index = np.argmax(plot_magnitude[1:]) + 1  # 忽略0頻率
    peak_freq = plot_freqs[peak_freq_index]
    peak_bpm = peak_freq * 60
    print(f"主要頻率: {peak_freq:.2f} Hz ({peak_bpm:.2f} BPM)")
    
    # 返回頻率和強度
    return peak_freq, plot_freqs, plot_magnitude

def plot_signal_fft_enhanced(radar_path, channel=1, start_time=30, duration=20, fixed_bin=14, signal_type='RR', show_peaks=True):
    """
    繪製信號的FFT頻譜圖 (增強版)
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    signal_type (str): 信號類型，'RR' 為呼吸率信號，'PR' 為心率信號
    show_peaks (bool): 是否在圖表上標記峰值
    """
    # 定義z_score函數
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)
        std = np.std(data)
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算濾波後的信號
    import filter
    if signal_type == 'RR':
        # 呼吸率信號 - 典型頻率範圍 0.05-0.6 Hz (3-36 bpm)
        filtered_signal = filter.butter_bandpass_filter(unwrapped_phase, 0.05, 0.6, samples_per_second, 4)
        title_prefix = "Respiratory Rate"
        max_display_freq = 2.5  # Hz
    else:  # PR
        # 心率信號 - 典型頻率範圍 1-2 Hz (60-120 bpm)
        filtered_signal = filter.butter_bandpass_filter(unwrapped_phase, 0.05, 2.5, samples_per_second, 6)
        title_prefix = "Pulse Rate"
        max_display_freq = 2.5  # Hz
    
    # Z-Score標準化處理
    normalized_signal = z_score(filtered_signal)
    
    # 建立1024點的信號 (零填充)
    target_length = 1024
    actual_data_length = min(400, len(normalized_signal))  
    zero_padded_data = np.zeros(target_length)
    zero_padded_data[:actual_data_length] = normalized_signal[:actual_data_length]
    
    # 計算FFT
    fft_result = np.fft.fft(zero_padded_data)
    fft_magnitude = np.abs(fft_result)
    
    # 計算頻率軸
    freq_axis = np.fft.fftfreq(target_length, d=1/samples_per_second)
    
    # 只取正頻率部分
    positive_freq_indices = np.where(freq_axis >= 0)
    positive_freqs = freq_axis[positive_freq_indices]
    positive_magnitude = fft_magnitude[positive_freq_indices]
    
    # 限制頻率範圍
    freq_indices = np.where(positive_freqs <= max_display_freq)
    plot_freqs = positive_freqs[freq_indices]
    plot_magnitude = positive_magnitude[freq_indices]
    
    # 將頻率轉換為BPM
    plot_bpm = plot_freqs * 60
    
    # 畫FFT圖
    plt.figure(figsize=(8, 6))
    plt.plot(plot_bpm, plot_magnitude)
    plt.title("Radar Signal FFT", fontsize=16)  # 可以根據需要改為 f"{title_prefix} FFT"
    plt.xlabel("BPM", fontsize=14)
    plt.ylabel("Power", fontsize=14)
    # 移除格線
    plt.grid(True, linestyle='-', alpha=0.5)

    # 確保顯示到指定的最大頻率對應的BPM
    plt.xlim(0, max_display_freq * 60)

    # 設置y軸範圍，確保有足夠的頂部空間
    max_y = max(plot_magnitude)
    plt.ylim(0, max_y * 1.1)  # 頂部增加10%的空間

    # 設置刻度大小
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # 調整圖表布局，增加邊距
    plt.tight_layout(pad=1.2)  # 增加內邊距

    # 設置圖表的邊界
    # plt.gcf().subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.95)

    plt.show()
    
    # 返回找到的主要頻率
    peak_freq_index = np.argmax(plot_magnitude[1:]) + 1  # 忽略0頻率
    peak_freq = plot_freqs[peak_freq_index]
    peak_bpm = peak_freq * 60
    print(f"主要頻率: {peak_freq:.2f} Hz ({peak_bpm:.2f} BPM)")
    
    # 返回頻率和強度
    return peak_freq, plot_freqs, plot_magnitude


def plot_heart_rate_signals_comparison(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    繪製心率訊號的寬頻帶(1-2.5Hz)與窄頻帶(1.1-1.6Hz)濾波對比圖
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 定義z_score函數
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)
        std = np.std(data)
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算濾波後的心率信號
    import filter  # 確認這個模塊已被導入
    
    # 寬頻帶心率信號 1-2.5 Hz (60-150 bpm)
    filtered_HR_wide = filter.butter_bandpass_filter(unwrapped_phase, 1.0, 2.5, samples_per_second, 6)
    
    # 窄頻帶心率信號 1.1-1.6 Hz (66-96 bpm)
    filtered_HR_narrow = filter.butter_bandpass_filter(unwrapped_phase, 1.1, 1.6, samples_per_second, 6)
    
    # Z-Score標準化處理
    HR_wide_normalized = z_score(filtered_HR_wide)
    HR_narrow_normalized = z_score(filtered_HR_narrow)
    
    # 創建圖形 - 兩個子圖
    plt.figure(figsize=(18, 10))
    
    # 第一個子圖：寬頻帶心率信號 (1-2.5Hz)
    plt.subplot(2, 1, 1)
    plt.plot(relative_times, HR_wide_normalized)
    plt.title(f"PR Signal (1.0-2.5 Hz)", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 第二個子圖：窄頻帶心率信號 (1.1-1.6Hz)
    plt.subplot(2, 1, 2)
    plt.plot(relative_times, HR_narrow_normalized)
    plt.title(f"PR Signal (1.1-1.6 Hz)", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 調整圖形佈局
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True

def plot_heart_rate_signals_single(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    在單張圖上繪製心率訊號的寬頻帶(1-2.5Hz)與窄頻帶(1.1-1.6Hz)濾波對比
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 定義z_score函數
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)
        std = np.std(data)
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算濾波後的心率信號
    import filter  # 確認這個模塊已被導入
    
    # 寬頻帶心率信號 1-2.5 Hz (60-150 bpm)
    filtered_HR_wide = filter.butter_bandpass_filter(unwrapped_phase, 1.0, 2.5, samples_per_second, 6)
    
    # 窄頻帶心率信號 1.1-1.6 Hz (66-96 bpm)
    filtered_HR_narrow = filter.butter_bandpass_filter(unwrapped_phase, 1.1, 1.6, samples_per_second, 6)
    
    # Z-Score標準化處理
    HR_wide_normalized = z_score(filtered_HR_wide)
    HR_narrow_normalized = z_score(filtered_HR_narrow)
    
    # 創建單張圖形
    plt.figure(figsize=(18, 8))
    
    # 繪製兩條信號線
    plt.plot(relative_times, HR_wide_normalized, label='Wide Band (1.0-2.5 Hz)', linewidth=2, alpha=0.8)
    plt.plot(relative_times, HR_narrow_normalized, label='Narrow Band (1.1-1.6 Hz)', linewidth=2, alpha=0.8)
    
    plt.title(f"PR Signals Comparison", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 添加圖例
    plt.legend(fontsize=14, loc='upper right')
    
    # 調整圖形佈局
    plt.tight_layout()
    plt.show()
    
    return True


def plot_heart_rate_signals_narrow_with_peaks(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    在單張圖上繪製心率訊號的窄頻帶(1.1-1.6Hz)並標示峰值
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    def radar_peak_detection(data):
        if len(data)>50:
            crossing_time_curr=0
            total_cnt=0
            crossing_time_pre=0
            RR_cycle_time_buf=[]
            peak_record=[]
            PR_output=0
            RR_cycle_time_avg=0
            peak=0
            for i in range(1,len(data)-2,1):
                total_cnt+=1
                if data[i]-data[i-1]>0 and data[i+1]-data[i]<0:
                    peak=1
                else:
                    peak=0
                
                if peak:
                    
                    crossing_time_curr=total_cnt
                    RR_cycle_time=crossing_time_curr-crossing_time_pre
                    if len(RR_cycle_time_buf)<3:
                        condition=RR_cycle_time>4 and data[i]>0
                    else:
                        condition=(RR_cycle_time>(RR_cycle_time_avg*0.4))and data[i]>0 and RR_cycle_time>4
                    if crossing_time_pre==0:
                        crossing_time_pre=total_cnt
                        condition=0
                    if condition:
                        peak_record.append(i)
                        crossing_time_pre=crossing_time_curr
                        crossing=1
                        RR_cycle_time_buf.append(RR_cycle_time)
                        RR_cycle_time_avg=np.mean(RR_cycle_time_buf)
                        # print(self.RR_cycle_time_avg)
                        PR_output=60/(RR_cycle_time_avg/20)
            return peak_record,PR_output
        else:
            return [],0
    
    # 定義z_score函數
    def z_score(data):
        data = np.array(data)
        mu = np.mean(data)
        std = np.std(data)
        if std == 0:
            z_score_normalized = [0 for i in range(len(data))]
        else:
            z_score_normalized = (data - mu) / std
        return z_score_normalized
    
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 所有相位數據容器
    all_wrapped_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數的wrapped phase
        current_phase = np.arctan2(imag_part[fixed_bin], real_part[fixed_bin])
        all_wrapped_phases.append(current_phase)
    
    # 獲取相對時間點（從0開始）
    relative_times = np.array([i / samples_per_second for i in range(process_points)])
    
    # 計算unwrapped phase
    unwrapped_phase = np.unwrap(all_wrapped_phases)
    
    # 計算濾波後的心率信號
    import filter  # 確認這個模塊已被導入
    
    # 窄頻帶心率信號 1.1-1.6 Hz (66-96 bpm)
    filtered_HR_narrow = filter.butter_bandpass_filter(unwrapped_phase, 1.1, 1.6, samples_per_second, 6)
    
    # Z-Score標準化處理
    HR_narrow_normalized = z_score(filtered_HR_narrow)
    HR_narrow_normalized = np.array(HR_narrow_normalized)
    
    # 峰值檢測
    peaks, PR_output = radar_peak_detection(HR_narrow_normalized)
    
    # 創建單張圖形
    plt.figure(figsize=(18, 4))
    
    # 繪製窄頻帶信號線
    plt.plot(relative_times, HR_narrow_normalized, linewidth=2, alpha=0.8)
    
    # 標示峰值點
    if len(peaks) > 0:
        plt.plot(relative_times[peaks], HR_narrow_normalized[peaks], 'rx', markersize=8, markeredgewidth=2)
    
    plt.title(f"PR_Peak_Detection ", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 調整圖形佈局
    plt.tight_layout()
    plt.show()
    
    return True



def plot_fft_real_imaginary(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    繪製雷達FFT變換後的實部和虛部信號
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 儲存FFT實部和虛部數據
    all_real_parts = []
    all_imag_parts = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數固定bin的實部和虛部
        all_real_parts.append(real_part[fixed_bin])
        all_imag_parts.append(imag_part[fixed_bin])
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 創建圖形 - 兩個子圖
    plt.figure(figsize=(18, 10))
    
    # 第一個子圖：FFT實部
    plt.subplot(2, 1, 1)
    plt.plot(relative_times, all_real_parts)
    plt.title(f"FFT Real Part (radar)", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 第二個子圖：FFT虛部
    plt.subplot(2, 1, 2)
    plt.plot(relative_times, all_imag_parts)
    plt.title(f"FFT Imaginary Part (radar)", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 調整圖形佈局
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True

def plot_fft_real_imaginary_comparison(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    在單張圖上同時繪製FFT實部和虛部的對比
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 儲存FFT實部和虛部數據
    all_real_parts = []
    all_imag_parts = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數固定bin的實部和虛部
        all_real_parts.append(real_part[fixed_bin])
        all_imag_parts.append(imag_part[fixed_bin])
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 創建單張圖形
    plt.figure(figsize=(18, 8))
    
    # 繪製實部和虛部
    plt.plot(relative_times, all_real_parts, label='Real Part', linewidth=2, alpha=0.8)
    plt.plot(relative_times, all_imag_parts, label='Imaginary Part', linewidth=2, alpha=0.8)
    
    plt.title(f"FFT Real & Imaginary Parts (radar)", fontsize=18)
    plt.ylabel("Amplitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    
    # 設定X軸範圍，從0到持續時間
    plt.xlim(0, duration)
    
    # 添加圖例
    plt.legend(fontsize=14, loc='upper right')
    
    # 調整圖形佈局
    plt.tight_layout()
    plt.show()
    
    return True

def plot_fft_magnitude_phase_realimag(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14):
    """
    繪製FFT的幅度、相位、實部、虛部四合一圖表
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 採樣頻率
    samples_per_second = 20
    
    # 計算起始和結束的針數
    start_frame = int(start_time * samples_per_second) + 1
    end_frame = int((start_time + duration) * samples_per_second)
    
    # 檢查指定範圍的有效性
    if start_frame < 1 or end_frame > len(radar_data[0]) or start_frame >= end_frame:
        print(f"錯誤：指定的時間範圍({start_time}-{start_time+duration}秒)無效！")
        return False
    
    # 調整為0-based索引
    start_index = start_frame - 1
    end_index = end_frame - 1
    
    # 計算需要處理的點數
    process_points = end_index - start_index + 1
    
    print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
    print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
    
    # 儲存FFT相關數據
    all_real_parts = []
    all_imag_parts = []
    all_magnitudes = []
    all_phases = []
    
    # 處理指定範圍的雷達數據
    for i in range(start_index, end_index + 1):
        if (i - start_index) % 100 == 0:
            print(f"處理進度: {(i - start_index) / process_points * 100:.1f}%")
        
        # 處理雷達FFT
        radar_fft = np.fft.fft(radar_data[channel][i][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 保存當前針數固定bin的數據
        all_real_parts.append(real_part[fixed_bin])
        all_imag_parts.append(imag_part[fixed_bin])
        all_magnitudes.append(np.abs(radar_fft[fixed_bin]))
        all_phases.append(np.arctan2(imag_part[fixed_bin], real_part[fixed_bin]))
    
    # 獲取相對時間點（從0開始）
    relative_times = [i / samples_per_second for i in range(process_points)]
    
    # 創建圖形 - 四個子圖
    plt.figure(figsize=(18, 16))
    
    # 第一個子圖：FFT幅度
    plt.subplot(4, 1, 1)
    plt.plot(relative_times, all_magnitudes)
    plt.title(f"FFT Magnitude (radar)", fontsize=18)
    plt.ylabel("Magnitude", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(0, duration)
    
    # 第二個子圖：FFT相位
    plt.subplot(4, 1, 2)
    plt.plot(relative_times, all_phases)
    plt.title(f"FFT Phase (radar)", fontsize=18)
    plt.ylabel("Phase (rad)", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(0, duration)
    
    # 第三個子圖：FFT實部
    plt.subplot(4, 1, 3)
    plt.plot(relative_times, all_real_parts)
    plt.title(f"FFT Real Part (radar)", fontsize=18)
    plt.ylabel("Real", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(0, duration)
    
    # 第四個子圖：FFT虛部
    plt.subplot(4, 1, 4)
    plt.plot(relative_times, all_imag_parts)
    plt.title(f"FFT Imaginary Part (radar)", fontsize=18)
    plt.ylabel("Imaginary", fontsize=16)
    plt.xlabel("Time(s)", fontsize=16)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.xlim(0, duration)
    
    # 調整圖形佈局
    plt.tight_layout(pad=2.0)
    plt.show()
    
    return True


if __name__ == '__main__':
    # 指定要處理的雷達檔案路徑
    radar_path = r'D:\wc_radar_dataset\Sub_4_1_l2\BESTradar_Sub_4_1_l2_2025-03-27 15-18-44.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_1_1_l1\BESTradar_Sub_1_1_l1_2025-02-19 15_08_00.csv'
    # radar_path = r'x:\hsp_radar_thermal_dataset\Sub_0_nomask_front_1\BESTradar_Sub_0_nomask_front_1_2024-01-19 14_17_40.csv'

    # 設定要處理的通道（0, 1, 或 2）
    channel = 1
    
    # # 繪製相位圖，指定時間範圍和固定bin
    # plot_phase_wrap_unwrap(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=30,    # 起始時間（秒）
    #     duration=40,      # 持續時間（秒）
    #     fixed_bin=14      # 固定使用的bin (索引為14，對應距離約52.5cm)
    # )
    
    # # 也繪製相位信號和FFT圖
    # plot_phase_and_fft(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=30,    # 起始時間（秒）
    #     duration=40,      # 持續時間（秒）
    #     fixed_bin=14      # 固定使用的bin
    # )

    # # 繪製unwrap和相位微分圖
    # plot_unwrap_and_phase_derivative(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=30,    # 起始時間（秒）
    #     duration=40,      # 持續時間（秒）
    #     fixed_bin=14      # 固定使用的bin (索引為14，對應距離約52.5cm)
    # )

    # 繪製微分和濾波信號圖
    plot_differentiation_and_filtered_signals(
        radar_path=radar_path,
        channel=channel,
        start_time=30,    # 起始時間（秒）
        duration=40,      # 持續時間（秒）
        fixed_bin=14      # 固定使用的bin (索引為14，對應距離約52.5cm)
    )

    # # 繪製原始與標準化訊號對比圖
    # plot_raw_vs_normalized_signals(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=50,    # 起始時間（秒）
    #     duration=40,      # 持續時間（秒）
    #     fixed_bin=14      # 固定使用的bin (索引為14，對應距離約52.5cm)
    # )

    # # 繪製零填充效果圖
    # plot_zero_padding_enhanced(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=100,    # 起始時間（秒）
    #     duration=20,      # 持續時間（秒）
    #     fixed_bin=14      # 固定使用的bin (索引為14，對應距離約52.5cm)
    # )

    # # 繪製心率信號的FFT頻譜圖
    # plot_signal_fft_enhanced(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=90,    # 起始時間（秒）
    #     duration=20,      # 持續時間（秒）
    #     fixed_bin=15,     # 固定使用的bin (索引為14，對應距離約52.5cm)
    #     signal_type='PR'  # 'PR'為心率信號，'RR'為呼吸率信號
    # )

    # # 兩張子圖版本
    # plot_heart_rate_signals_comparison(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=30,
    #     duration=40,
    #     fixed_bin=14
    # )

    # # 單張圖版本
    # plot_heart_rate_signals_single(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=30,
    #     duration=40,
    #     fixed_bin=14
    # )

    # plot_heart_rate_signals_narrow_with_peaks(
    #     radar_path=radar_path,
    #     channel=channel,
    #     start_time=80,
    #     duration=40,
    #     fixed_bin=14
    # )

# # 繪製FFT實部和虛部（兩個子圖）
#     plot_fft_real_imaginary(
#         radar_path=radar_path,
#         channel=channel,
#         start_time=30,
#         duration=40,
#         fixed_bin=14
#     )
    
#     # 繪製FFT實部和虛部對比（單張圖）
#     plot_fft_real_imaginary_comparison(
#         radar_path=radar_path,
#         channel=channel,
#         start_time=30,
#         duration=40,
#         fixed_bin=14
#     )
    
#     # 繪製FFT的幅度、相位、實部、虛部四合一圖表
#     plot_fft_magnitude_phase_realimag(
#         radar_path=radar_path,
#         channel=channel,
#         start_time=30,
#         duration=40,
#         fixed_bin=14
#     )