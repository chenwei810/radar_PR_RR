# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy import signal
# from scipy.fft import fft, fftfreq
# import os
# import json
# import glob
# from datetime import datetime
# import traceback

# def find_max_loc(fft_data_amp, start, rang):
#     diff_list = []
#     for i in range(rang):
#         max_val = -9999
#         min_val = 99999
#         for j in range(len(fft_data_amp)):
#             if fft_data_amp[j][i+start] > max_val:
#                 max_val = fft_data_amp[j][i+start]
#             if fft_data_amp[j][i+start] < min_val:
#                 min_val = fft_data_amp[j][i+start]
#         diff_list.append(max_val-min_val)
#     return diff_list

# def find_max_loc_val(fft_data_amp, start, rang):
#     diff_list = []
#     for i in range(rang):
#         max_val = -9999
#         for j in range(len(fft_data_amp)):
#             if fft_data_amp[j][i+start] > max_val:
#                 max_val = fft_data_amp[j][i+start]
#         diff_list.append(max_val)
#     return diff_list

# # 設計濾波器函數
# def design_bandpass_filter(lowcut, highcut, fs, order=4):
#     """
#     設計帶通濾波器
    
#     Parameters:
#     lowcut (float): 低切頻率 (Hz)
#     highcut (float): 高切頻率 (Hz)
#     fs (float): 採樣頻率 (Hz)
#     order (int): 濾波器階數
    
#     Returns:
#     tuple: (濾波器分子係數, 濾波器分母係數)
#     """
#     nyq = 0.5 * fs
#     low = lowcut / nyq
#     high = highcut / nyq
#     b, a = signal.butter(order, [low, high], btype='band')
#     return b, a

# def apply_bandpass_filter(data, lowcut, highcut, fs, order=4):
#     """
#     應用帶通濾波器到數據
    
#     Parameters:
#     data (array): 輸入數據
#     lowcut (float): 低切頻率 (Hz)
#     highcut (float): 高切頻率 (Hz)
#     fs (float): 採樣頻率 (Hz)
#     order (int): 濾波器階數
    
#     Returns:
#     array: 濾波後的數據
#     """
#     b, a = design_bandpass_filter(lowcut, highcut, fs, order)
#     y = signal.filtfilt(b, a, data)
#     return y

# class radar_extract_phase:
#     def __init__(self):
#         self.fft_data_amp = []
#         self.angle_fft = []
#         self.low_distance_list = []
#         self.max_loc = 0
#         self.breathing_rate = []
#         self.heart_rate = []
#         self.max_energy_bin = None  # 新增: 用於保存能量最大的bin
#         self.max_energy_values = []  # 新增: 用於追蹤每個bin的能量值
        
#     def update(self, data, distance):
#         radar_fft = np.fft.fft(data[-1][12:])
#         real_part = np.real(radar_fft)
#         real_part[0:3] = 0
#         imag_part = np.imag(radar_fft)
#         imag_part[0:3] = 0
        
#         # 計算FFT振幅
#         current_fft_amp = np.abs(radar_fft)
#         self.fft_data_amp.append(current_fft_amp)
#         self.angle_fft.append(np.arctan2(real_part, imag_part))
        
#         # 控制資料量，保持最多400筆資料（保持原來的設定）
#         if len(self.fft_data_amp) > 400:
#             del self.fft_data_amp[0]
#             del self.angle_fft[0]
        
#         # 尋找能量最大的bin (限制在有意義的距離範圍內，例如10-40)
#         if len(self.fft_data_amp) > 20:
#             # 使用滑動窗口計算，只取最近10秒(200個樣本)的數據
#             window_size = min(200, len(self.fft_data_amp))  # 10秒 = 20Hz * 10 = 200個樣本
#             recent_data = np.array(self.fft_data_amp)[-window_size:]
            
#             # 計算每個bin的平均能量
#             avg_energy = np.mean(recent_data[:, 10:50], axis=0)
#             self.max_energy_bin = np.argmax(avg_energy) + 10
#             self.max_energy_values = avg_energy
#         else:
#             # 如果資料不夠，直接使用最新的一筆資料
#             energy_bins = current_fft_amp[10:50]
#             self.max_energy_bin = np.argmax(energy_bins) + 10
#             self.max_energy_values = energy_bins

#         # 使用能量最大的bin作為目標bin
#         self.max_loc = self.max_energy_bin
            
#         # 更新distance_list (僅用於保持與原程式碼兼容性)
#         if len(self.fft_data_amp) > 20 and distance == 0:
#             diff_list = find_max_loc(self.fft_data_amp, 10, 40)
#             self.low_distance_list.append(np.argmax(diff_list[:]) + 10)
        
#         # 計算相位
#         angle_fft_last = np.array(self.angle_fft)[:, self.max_loc]
#         angle_fft_last = np.unwrap(angle_fft_last)
        
#         # 計算相位差
#         angle_fft_last2 = []
#         try:
#             for i in range(1, len(angle_fft_last), 1):
#                 angle_fft_last2.append(angle_fft_last[i] - angle_fft_last[i-1])
#         except:
#             print('order1 error')
            
#         angle_fft_last_ma = np.array(angle_fft_last2)
        
#         # 如果有足夠的數據，提取生命跡象
#         if len(self.fft_data_amp) > 200:
#             self._extract_vital_signs()
            
#         if len(angle_fft_last_ma) == 0:
#             return [0]
#         return angle_fft_last_ma
    
#     def _extract_vital_signs(self):
#         """Extract breathing and heart rates from the FFT data"""
#         # Get the latest 10 seconds of data (200 samples at 20Hz)
#         recent_data = np.array(self.fft_data_amp)[-200:]
        
#         # Calculate frequency spectrum
#         freq = np.linspace(0.0, 20*1.0/(2.0), recent_data.shape[1])
#         freq_bpm = freq * 60  # Convert to BPM
        
#         # Average across time dimension
#         avg_spectrum = np.mean(recent_data, axis=0)
        
#         # Find breathing rate (6-24 BPM)
#         breath_mask = (freq_bpm >= 6) & (freq_bpm <= 24)
#         breath_spectrum = avg_spectrum[breath_mask]
#         breath_freqs = freq_bpm[breath_mask]
#         if len(breath_spectrum) > 0:
#             breath_peak = breath_freqs[np.argmax(breath_spectrum)]
#             self.breathing_rate.append(breath_peak)
        
#         # Find heart rate (60-120 BPM)
#         heart_mask = (freq_bpm >= 60) & (freq_bpm <= 120)
#         heart_spectrum = avg_spectrum[heart_mask]
#         heart_freqs = freq_bpm[heart_mask]
#         if len(heart_spectrum) > 0:
#             heart_peak = heart_freqs[np.argmax(heart_spectrum)]
#             self.heart_rate.append(heart_peak)

# def read_radar_data(radar_path):
#     try:
#         radar_data_csv = pd.read_csv(radar_path, header=None)
#         total_seconds = len(radar_data_csv)/512/20
#         print(f"Reading {radar_path}... Length: {total_seconds:.2f} seconds ({int(len(radar_data_csv)/512)} time points)")
#         line1_np = np.reshape(radar_data_csv[1].values, (int(len(radar_data_csv)/512), 512))
#         line2_np = np.reshape(radar_data_csv[2].values, (int(len(radar_data_csv)/512), 512))
#         line3_np = np.reshape(radar_data_csv[3].values, (int(len(radar_data_csv)/512), 512))
#         return line1_np, line2_np, line3_np
#     except Exception as e:
#         print(f"Error reading {radar_path}: {e}")
#         print(traceback.format_exc())
#         return None

# def PR_flow(radar_path, output_folder, seconds=180, channels=[0, 1, 2], filename_prefix=None):
#     """
#     主要的雷達處理流程函數
    
#     Parameters:
#     radar_path (str): 雷達CSV文件的路徑
#     output_folder (str): 輸出圖形的資料夾路徑
#     seconds (float): 要處理的時間長度（秒）
#     channels (list): 要處理的通道列表
#     filename_prefix (str): 自定義的檔名前綴，用於確保檔案名稱唯一
    
#     Returns:
#     bool: 處理是否成功
#     """
#     # 讀取雷達數據
#     radar_data = read_radar_data(radar_path)
#     if radar_data is None:
#         return False
    
#     # 創建輸出資料夾（如果不存在）
#     os.makedirs(output_folder, exist_ok=True)
    
#     # 獲取檔案名稱作為圖片前綴
#     if filename_prefix:
#         filename = filename_prefix
#     else:
#         filename = os.path.basename(radar_path).replace('.csv', '')
    
#     # 為每個通道創建處理器
#     radar_processors = [radar_extract_phase() for _ in channels]
    
#     # 取得最大可能的秒數（基於第一個通道）
#     max_possible_seconds = len(radar_data[0]) / 20
#     print(f"數據最大可以顯示 {max_possible_seconds:.2f} 秒 ({len(radar_data[0])} 個時間點)")
    
#     # 如果要求的秒數超過了數據長度，則調整為最大可能值
#     if seconds > max_possible_seconds:
#         print(f"警告：要求的時間（{seconds}秒 = {int(seconds*20)}個時間點）超過數據長度，將使用最大可能值：{max_possible_seconds:.2f}秒")
#         seconds = max_possible_seconds
    
#     # 計算目標處理的時間點數量
#     target_timepoints = int(seconds * 20)  # 目標是180秒 × 20Hz = 3600個時間點
#     actual_timepoints = min(target_timepoints, len(radar_data[0]))
#     print(f"目標處理時間點：{target_timepoints}，實際將處理：{actual_timepoints} 個時間點 ({actual_timepoints/20:.2f}秒)")
    
#     # 為每個通道創建數據存儲列表
#     channel_data = [{
#         'spectrogram': [],
#         'distance_spectrogram': [],
#         'phase_wrapped': [],
#         'phase_unwrapped': [],
#         'phase_diff': [],
#         'times': [],
#         'energy_profile': [],  # 新增: 用於記錄能量分布
#         'max_loc_history': []  # 新增: 用於記錄每個時間點的max_loc
#     } for _ in channels]
    
#     freq = np.linspace(0.0, 20*1.0/(2.0), 512)
#     distances = np.array([i * 3.75 for i in range(50)])
    
#     # 處理每個時間點的數據，確保恰好處理3600個時間點（如果可能）
#     for i in range(actual_timepoints):
#         for ch_idx, channel in enumerate(channels):
#             radar_phase = radar_processors[ch_idx].update([radar_data[channel][i]], 0)
            
#             ch_data = channel_data[ch_idx]
#             ch_data['spectrogram'].append(radar_processors[ch_idx].fft_data_amp[-1][:256])
#             ch_data['distance_spectrogram'].append(radar_processors[ch_idx].fft_data_amp[-1][:50])
#             ch_data['times'].append(i/20)
#             # 記錄當前的max_loc
#             ch_data['max_loc_history'].append(radar_processors[ch_idx].max_loc)
            
#             # 記錄最新的能量分布數據
#             if radar_processors[ch_idx].max_energy_values is not None:
#                 ch_data['energy_profile'] = radar_processors[ch_idx].max_energy_values
            
#             current_phase = radar_processors[ch_idx].angle_fft[-1][radar_processors[ch_idx].max_loc]
#             ch_data['phase_wrapped'].append(current_phase)
            
#             # 计算并存储相位解卷繞
#             if len(ch_data['phase_wrapped']) > 0:
#                 phase_unwrapped = np.unwrap(ch_data['phase_wrapped'])
#                 ch_data['phase_unwrapped'] = phase_unwrapped
                
#                 # 计算相位差分
#                 if len(phase_unwrapped) > 1:
#                     ch_data['phase_diff'].append(phase_unwrapped[-1] - phase_unwrapped[-2])
    
#     # 所有數據處理完畢後，為每個通道創建圖形並保存
#     for ch_idx, channel in enumerate(channels):
#         ch_data = channel_data[ch_idx]
        
#         # 第一个图 - 相位信息
#         fig1 = plt.figure(figsize=(16, 10))
#         plt.suptitle(f'{filename}', fontsize=16)
        
#         # 包裹相位信息
#         plt.subplot(3, 1, 1)
#         plt.title(f"Wrapped Phase - Channel {channel+1} ({len(ch_data['times'])} time points = {len(ch_data['times'])/20:.2f}s)")
#         plt.plot(ch_data['times'], ch_data['phase_wrapped'], 
#                 label='Wrapped Phase', color='blue', alpha=0.7)
#         plt.ylabel('Phase (radians)')
#         plt.legend()
#         plt.grid(True)
        
#         # 解卷繞相位信息
#         plt.subplot(3, 1, 2)
#         plt.title(f"Unwrapped Phase - Channel {channel+1}")
#         plt.plot(ch_data['times'], ch_data['phase_unwrapped'], 
#                 label='Unwrapped Phase', color='green', alpha=0.7)
#         plt.ylabel('Phase (radians)')
#         plt.legend()
#         plt.grid(True)
        
#         # 相位差分
#         plt.subplot(3, 1, 3)
#         plt.title(f"Phase Difference - Channel {channel+1}")
#         plt.plot(ch_data['times'][1:], ch_data['phase_diff'], 
#                 label='Phase Difference', color='red', alpha=0.7)
#         plt.ylabel('Phase Difference (radians)')
#         plt.legend()
#         plt.grid(True)
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(output_folder, f"{filename}_ch{channel+1}_phase.png"), dpi=300)
#         plt.close(fig1)
        
#         # 第二个图 - 距离信息
#         fig2 = plt.figure(figsize=(16, 10))
#         plt.suptitle(f'{filename}', fontsize=16)

        
#         # 距離-能量分布曲線
#         plt.subplot(2, 1, 1)
#         plt.title(f"Distance-Energy Profile - Channel {channel+1}")
#         plt.plot(distances[10:50], ch_data['energy_profile'], label='Energy Profile', color='purple')
        
#         # 標記選中的bin位置
#         selected_bin = radar_processors[ch_idx].max_loc
#         selected_distance = distances[selected_bin]
#         plt.axvline(x=selected_distance, color='red', linestyle='--')
#         plt.text(selected_distance + 5, np.max(ch_data['energy_profile'])*0.8, 
#                  f'Max Energy Bin: {selected_bin} ({selected_distance:.1f} cm)',
#                  color='red', backgroundcolor='white')
        
#         plt.xlabel('Distance (cm)')
#         plt.ylabel('Energy')
#         plt.legend()
#         plt.grid(True)
        
#         # 距離-時間頻譜圖
#         plt.subplot(2, 1, 2)
#         plt.title(f"Distance-Time Spectrogram - Channel {channel+1}")
#         plt.pcolormesh(ch_data['times'], distances, np.array(ch_data['distance_spectrogram']).T)

#         # 在頻譜圖上標記目標bin隨時間的變化 (使用x標記)
#         for t_idx, t in enumerate(ch_data['times']):
#             if t_idx % 20 == 0:  # 每秒標記一次 (假設20Hz採樣)
#                 current_bin = ch_data['max_loc_history'][t_idx]
#                 current_distance = distances[current_bin]
#                 plt.plot(t, current_distance, 'rx', markersize=8, markeredgewidth=2)

#         # 文字說明
#         final_bin = ch_data['max_loc_history'][-1]
#         final_distance = distances[final_bin]
#         plt.text(ch_data['times'][-1]/2, final_distance + 2, 
#                 f'Selected Bin: {final_bin} ({final_distance:.1f} cm)',
#                 color='red', backgroundcolor='white')

#         plt.colorbar(label='Intensity')
#         plt.ylabel('Distance (cm)')
#         plt.xlabel('Time (seconds)')
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(output_folder, f"{filename}_ch{channel+1}_distance.png"), dpi=300)
#         plt.close(fig2)
        
#         # 第三个图 - 生命体征分析
#         fig3 = plt.figure(figsize=(16, 10))
#         plt.suptitle(f'Vital Signs Analysis - {filename} - Channel {channel+1}', fontsize=16)
        
#         # 取得最新数据用于分析
#         fs = 20  # 采样频率20Hz
        
#         # 使用解卷绕相位数据
#         phase_data = np.array(ch_data['phase_unwrapped'])
        
#         # 去趋势
#         detrended_phase = signal.detrend(phase_data)
        
#         # 滤波提取呼吸信号 (0.1-0.5 Hz, 即6-30 bpm)
#         respiration_signal = apply_bandpass_filter(detrended_phase, 0.1, 0.5, fs)
        
#         # 滤波提取心跳信号 (1.0-2.5 Hz, 即60-150 bpm)
#         heartbeat_signal = apply_bandpass_filter(detrended_phase, 1.0, 2.5, fs)
        
#         # 绘制呼吸波
#         plt.subplot(3, 1, 1)
#         plt.title(f"Respiration Signal - Channel {channel+1}")
#         plt.plot(ch_data['times'], respiration_signal, label='Respiration', color='blue')
#         plt.ylabel('Amplitude')
#         plt.legend()
#         plt.grid(True)
        
#         # 绘制心跳波
#         plt.subplot(3, 1, 2)
#         plt.title(f"Heartbeat Signal - Channel {channel+1}")
#         plt.plot(ch_data['times'], heartbeat_signal, label='Heartbeat', color='red')
#         plt.ylabel('Amplitude')
#         plt.legend()
#         plt.grid(True)
        
#         # 计算并绘制频域图
#         plt.subplot(3, 1, 3)
#         plt.title(f"Frequency Domain Analysis - Channel {channel+1}")
        
#         # 使用最近的60秒数据进行FFT分析（如果可用）
#         samples_60s = min(60 * fs, len(detrended_phase))
#         recent_data = detrended_phase[-samples_60s:]
        
#         # 应用窗函数减少泄漏
#         windowed_data = recent_data * signal.windows.hann(len(recent_data))
        
#         # 计算FFT
#         yf = fft(windowed_data)
#         xf = fftfreq(len(windowed_data), 1/fs)
        
#         # 只显示正频率部分
#         pos_mask = xf > 0
#         xf_pos = xf[pos_mask]
#         yf_pos = np.abs(yf[pos_mask])
        
#         # 转换为BPM显示
#         xf_bpm = xf_pos * 60
        
#         # 绘制频谱图
#         plt.plot(xf_bpm, yf_pos, label='FFT Magnitude', color='green')
        
#         # 标记呼吸频率范围（6-24 BPM）
#         plt.axvspan(6, 24, alpha=0.2, color='blue', label='Respiration Range (6-24 BPM)')
        
#         # 标记心跳频率范围（60-120 BPM）
#         plt.axvspan(60, 120, alpha=0.2, color='red', label='Heartbeat Range (60-120 BPM)')
        
#         # 检测并标记可能的呼吸率和心率
#         resp_range_mask = (xf_bpm >= 6) & (xf_bpm <= 24)
#         if any(resp_range_mask):
#             resp_peak_idx = np.argmax(yf_pos[resp_range_mask])
#             resp_peak_freq = xf_bpm[resp_range_mask][resp_peak_idx]
#             plt.plot(resp_peak_freq, yf_pos[resp_range_mask][resp_peak_idx], 'bo', markersize=8)
#             plt.text(resp_peak_freq, yf_pos[resp_range_mask][resp_peak_idx], 
#                      f'{resp_peak_freq:.1f} BPM', color='blue')
        
#         heart_range_mask = (xf_bpm >= 60) & (xf_bpm <= 120)
#         if any(heart_range_mask):
#             heart_peak_idx = np.argmax(yf_pos[heart_range_mask])
#             heart_peak_freq = xf_bpm[heart_range_mask][heart_peak_idx]
#             plt.plot(heart_peak_freq, yf_pos[heart_range_mask][heart_peak_idx], 'ro', markersize=8)
#             plt.text(heart_peak_freq, yf_pos[heart_range_mask][heart_peak_idx], 
#                      f'{heart_peak_freq:.1f} BPM', color='red')
        
#         plt.xlabel('Frequency (BPM)')
#         plt.ylabel('Magnitude')
#         plt.legend()
#         plt.grid(True)
        
#         # 限制X轴范围到有意义的生命体征范围
#         plt.xlim(0, 150)
        
#         plt.tight_layout()
#         plt.savefig(os.path.join(output_folder, f"{filename}_ch{channel+1}_vitals.png"), dpi=300)
#         plt.close(fig3)
    
#     print(f"已完成 {radar_path} 的處理和圖像儲存 ({actual_timepoints} 個時間點 = {actual_timepoints/20:.2f}秒)")
#     return True

# def batch_process_folders(base_path, folder_list, output_base_path, seconds=180, channels=[0, 1, 2]):
#     """
#     批量處理多個資料夾中的雷達文件
    
#     Parameters:
#     base_path (str): 基礎路徑，包含所有數據資料夾
#     folder_list (list): 要處理的資料夾列表
#     output_base_path (str): 輸出的基礎路徑 (bin資料夾)
#     seconds (float): 每個檔案要處理的時間長度（秒）
#     channels (list): 要處理的通道列表
#     """
#     # 創建輸出基礎資料夾
#     os.makedirs(output_base_path, exist_ok=True)
    
#     # 記錄處理紀錄
#     log_file = os.path.join(output_base_path, "processing_log.txt")
#     with open(log_file, "w") as f:
#         f.write(f"批量處理開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#         f.write(f"處理的資料夾: {folder_list}\n")
#         f.write(f"目標處理時間: {seconds}秒 ({int(seconds*20)}個時間點)\n\n")
    
#     # 記錄成功和失敗的檔案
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
#                 # 將資料夾名稱添加到檔名中，確保唯一性
#                 output_filename_prefix = f"{folder}_" + os.path.basename(radar_file).replace('.csv', '')
#                 success = PR_flow(radar_file, output_base_path, seconds=seconds, channels=channels, filename_prefix=output_filename_prefix)
                
#                 if success:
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
#                     f.write(traceback.format_exc() + "\n")
    
#     # 記錄處理結束時間和統計
#     with open(log_file, "a") as f:
#         f.write(f"\n批量處理結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#         f.write(f"成功處理: {success_count} 個檔案\n")
#         f.write(f"失敗處理: {fail_count} 個檔案\n")
    
#     print(f"批量處理完成! 成功處理: {success_count} 個檔案, 失敗處理: {fail_count} 個檔案")
#     print(f"處理紀錄已保存到: {log_file}")

# if __name__ == '__main__':
#     # 基礎路徑和輸出路徑
#     # path_folder = 'D:/new_wei_radar_dataset/'
#     # path_folder = 'D:/hsp_wei_radar_dataset/'
#     path_folder = 'D:/wc_radar_dataset/'
#     # path_folder = 'D:/test_radar_dataset/'
#     output_base_path = 'bin_old/'
    
#     # 讀取資料夾列表從JSON檔案
#     # with open('./new_dataset_split.json', "r") as f:
#     # with open('./new_dataset_split.json', "r") as f:
#     with open('./dataset_split_thesis_wc.json', "r") as f:
#     # with open('./test_dataset_split.json', "r") as f:
#         json_split = json.load(f)
    
#     # 使用驗證集的資料夾列表

#     folder_list_filter = []
#     # folder_list_filter += json_split['train']
#     # folder_list_filter += json_split['val']
#     folder_list_filter += json_split['run_4']  # 如果這個key存在
    
#     # 批量處理所有資料夾（處理180秒 = 3600個時間點）
#     batch_process_folders(path_folder, folder_list_filter, output_base_path, seconds=240, channels=[0, 1, 2])
    
#     print("所有處理已完成!")


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq
import os
import json
import glob
from datetime import datetime
import traceback

def find_max_loc(fft_data_amp, start, rang):
    diff_list = []
    for i in range(rang):
        max_val = -9999
        min_val = 99999
        for j in range(len(fft_data_amp)):
            if fft_data_amp[j][i+start] > max_val:
                max_val = fft_data_amp[j][i+start]
            if fft_data_amp[j][i+start] < min_val:
                min_val = fft_data_amp[j][i+start]
        diff_list.append(max_val-min_val)
    return diff_list

def find_max_loc_val(fft_data_amp, start, rang):
    diff_list = []
    for i in range(rang):
        max_val = -9999
        for j in range(len(fft_data_amp)):
            if fft_data_amp[j][i+start] > max_val:
                max_val = fft_data_amp[j][i+start]
        diff_list.append(max_val)
    return diff_list

def determine_best_distance(dist0, dist1, dist2, threshold=7):
    """
    比較三個距離值，如果它們相差不大，則取平均值；
    否則，找出兩個相近的距離取平均。
    
    參數:
    dist0, dist1, dist2: 三個通道的距離估計
    threshold: 認為兩個距離相近的閾值(單位與距離相同，可能是厘米)
    
    返回:
    最終確定的距離值
    """
    diffs = [
        abs(dist0 - dist1),
        abs(dist0 - dist2),
        abs(dist1 - dist2)
    ]
    
    # 如果所有距離都相差不大，取平均值
    if all(diff < threshold for diff in diffs):
        return (dist0 + dist1 + dist2) / 3
    
    # 找出相差最小的兩個距離
    min_diff_idx = np.argmin(diffs)
    
    if min_diff_idx == 0:  # dist0和dist1相近
        return (dist0 + dist1) / 2
    elif min_diff_idx == 1:  # dist0和dist2相近
        return (dist0 + dist2) / 2
    else:  # dist1和dist2相近
        return (dist1 + dist2) / 2

# 設計濾波器函數
def design_bandpass_filter(lowcut, highcut, fs, order=4):
    """
    設計帶通濾波器
    
    Parameters:
    lowcut (float): 低切頻率 (Hz)
    highcut (float): 高切頻率 (Hz)
    fs (float): 採樣頻率 (Hz)
    order (int): 濾波器階數
    
    Returns:
    tuple: (濾波器分子係數, 濾波器分母係數)
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """
    應用帶通濾波器到數據
    
    Parameters:
    data (array): 輸入數據
    lowcut (float): 低切頻率 (Hz)
    highcut (float): 高切頻率 (Hz)
    fs (float): 採樣頻率 (Hz)
    order (int): 濾波器階數
    
    Returns:
    array: 濾波後的數據
    """
    b, a = design_bandpass_filter(lowcut, highcut, fs, order)
    y = signal.filtfilt(b, a, data)
    return y

class radar_extract_phase:
    def __init__(self):
        self.fft_data_amp = []
        self.angle_fft = []
        self.low_distance_list = []
        self.max_loc = 0
        self.breathing_rate = []
        self.heart_rate = []
        self.max_energy_bin = None  # 新增: 用於保存能量最大的bin
        self.max_energy_values = []  # 新增: 用於追蹤每個bin的能量值
        
    def update(self, data, distance):
        radar_fft = np.fft.fft(data[-1][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 計算FFT振幅
        current_fft_amp = np.abs(radar_fft)
        self.fft_data_amp.append(current_fft_amp)
        self.angle_fft.append(np.arctan2(real_part, imag_part))
        
        # 控制資料量，保持最多400筆資料（保持原來的設定）
        if len(self.fft_data_amp) > 400:
            del self.fft_data_amp[0]
            del self.angle_fft[0]
        
        # 尋找能量最大的bin (限制在有意義的距離範圍內，例如10-40)
        if len(self.fft_data_amp) > 20:
            # 使用滑動窗口計算，只取最近10秒(200個樣本)的數據
            window_size = min(200, len(self.fft_data_amp))  # 10秒 = 20Hz * 10 = 200個樣本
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
            
        # 更新distance_list (僅用於保持與原程式碼兼容性)
        if len(self.fft_data_amp) > 20 and distance == 0:
            diff_list = find_max_loc(self.fft_data_amp, 10, 40)
            self.low_distance_list.append(np.argmax(diff_list[:]) + 10)
        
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
        
        # 如果有足夠的數據，提取生命跡象
        if len(self.fft_data_amp) > 200:
            self._extract_vital_signs()
            
        if len(angle_fft_last_ma) == 0:
            return [0]
        return angle_fft_last_ma
    
    def _extract_vital_signs(self):
        """Extract breathing and heart rates from the FFT data"""
        # Get the latest 10 seconds of data (200 samples at 20Hz)
        recent_data = np.array(self.fft_data_amp)[-200:]
        
        # Calculate frequency spectrum
        freq = np.linspace(0.0, 20*1.0/(2.0), recent_data.shape[1])
        freq_bpm = freq * 60  # Convert to BPM
        
        # Average across time dimension
        avg_spectrum = np.mean(recent_data, axis=0)
        
        # Find breathing rate (6-24 BPM)
        breath_mask = (freq_bpm >= 6) & (freq_bpm <= 24)
        breath_spectrum = avg_spectrum[breath_mask]
        breath_freqs = freq_bpm[breath_mask]
        if len(breath_spectrum) > 0:
            breath_peak = breath_freqs[np.argmax(breath_spectrum)]
            self.breathing_rate.append(breath_peak)
        
        # Find heart rate (60-120 BPM)
        heart_mask = (freq_bpm >= 60) & (freq_bpm <= 120)
        heart_spectrum = avg_spectrum[heart_mask]
        heart_freqs = freq_bpm[heart_mask]
        if len(heart_spectrum) > 0:
            heart_peak = heart_freqs[np.argmax(heart_spectrum)]
            self.heart_rate.append(heart_peak)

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

def PR_flow(radar_path, output_folder, seconds=180, channels=[0, 1, 2], filename_prefix=None, distance_threshold=7):
    """
    主要的雷達處理流程函數，使用三通道距離融合方法
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    output_folder (str): 輸出圖形的資料夾路徑
    seconds (float): 要處理的時間長度（秒）
    channels (list): 要處理的通道列表
    filename_prefix (str): 自定義的檔名前綴，用於確保檔案名稱唯一
    distance_threshold (float): 距離融合的閾值
    
    Returns:
    bool: 處理是否成功
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 創建輸出資料夾（如果不存在）
    os.makedirs(output_folder, exist_ok=True)
    
    # 獲取檔案名稱作為圖片前綴
    if filename_prefix:
        filename = filename_prefix
    else:
        filename = os.path.basename(radar_path).replace('.csv', '')
    
    # 為每個通道創建處理器
    radar_processors = [radar_extract_phase() for _ in channels]
    
    # 取得最大可能的秒數（基於第一個通道）
    max_possible_seconds = len(radar_data[0]) / 20
    print(f"數據最大可以顯示 {max_possible_seconds:.2f} 秒 ({len(radar_data[0])} 個時間點)")
    
    # 如果要求的秒數超過了數據長度，則調整為最大可能值
    if seconds > max_possible_seconds:
        print(f"警告：要求的時間（{seconds}秒 = {int(seconds*20)}個時間點）超過數據長度，將使用最大可能值：{max_possible_seconds:.2f}秒")
        seconds = max_possible_seconds
    
    # 計算目標處理的時間點數量
    target_timepoints = int(seconds * 20)  # 目標是180秒 × 20Hz = 3600個時間點
    actual_timepoints = min(target_timepoints, len(radar_data[0]))
    print(f"目標處理時間點：{target_timepoints}，實際將處理：{actual_timepoints} 個時間點 ({actual_timepoints/20:.2f}秒)")
    
    # 為每個通道創建數據存儲列表
    channel_data = [{
        'spectrogram': [],
        'distance_spectrogram': [],
        'phase_wrapped': [],
        'phase_unwrapped': [],
        'phase_diff': [],
        'times': [],
        'energy_profile': [],  # 新增: 用於記錄能量分布
        'max_loc_history': []  # 新增: 用於記錄每個時間點的max_loc
    } for _ in channels]
    
    freq = np.linspace(0.0, 20*1.0/(2.0), 512)
    distances = np.array([i * 3.75 for i in range(50)])
    
    # 處理每個時間點的數據，使用距離融合演算法
    for i in range(actual_timepoints):
        # 收集三個通道的距離估計
        channel_distances = []
        
        for ch_idx, channel in enumerate(channels):
            radar_phase = radar_processors[ch_idx].update([radar_data[channel][i]], 0)
            
            # 將距離從bin轉換為cm
            distance_cm = radar_processors[ch_idx].max_loc * 3.75
            channel_distances.append(distance_cm)
        
        # 使用距離融合演算法確定最佳距離
        if len(channel_distances) >= 3:
            best_distance_cm = determine_best_distance(
                channel_distances[0], 
                channel_distances[1], 
                channel_distances[2], 
                threshold=distance_threshold
            )
            # 將最佳距離轉換回bin
            best_distance_bin = int(best_distance_cm / 3.75)
        else:
            # 如果沒有三個通道，使用第一個通道的距離
            best_distance_bin = radar_processors[0].max_loc
        
        # 更新所有通道的max_loc為融合後的距離
        for ch_idx, channel in enumerate(channels):
            radar_processors[ch_idx].max_loc = best_distance_bin
            
            ch_data = channel_data[ch_idx]
            ch_data['spectrogram'].append(radar_processors[ch_idx].fft_data_amp[-1][:256])
            ch_data['distance_spectrogram'].append(radar_processors[ch_idx].fft_data_amp[-1][:50])
            ch_data['times'].append(i/20)
            # 記錄融合後的max_loc
            ch_data['max_loc_history'].append(best_distance_bin)
            
            # 記錄最新的能量分布數據
            if radar_processors[ch_idx].max_energy_values is not None:
                ch_data['energy_profile'] = radar_processors[ch_idx].max_energy_values
            
            # 重新計算相位，使用融合後的距離bin
            current_phase = radar_processors[ch_idx].angle_fft[-1][best_distance_bin]
            ch_data['phase_wrapped'].append(current_phase)
            
            # 计算并存储相位解卷繞
            if len(ch_data['phase_wrapped']) > 0:
                phase_unwrapped = np.unwrap(ch_data['phase_wrapped'])
                ch_data['phase_unwrapped'] = phase_unwrapped
                
                # 计算相位差分
                if len(phase_unwrapped) > 1:
                    ch_data['phase_diff'].append(phase_unwrapped[-1] - phase_unwrapped[-2])
    
    # 輸出距離融合信息
    print(f"\n=== 距離融合信息 ===")
    print(f"距離融合閾值: {distance_threshold} cm")
    if len(channel_data[0]['max_loc_history']) > 0:
        final_distance_bin = channel_data[0]['max_loc_history'][-1]
        final_distance_cm = final_distance_bin * 3.75
        print(f"最終選定距離: bin {final_distance_bin} ({final_distance_cm:.2f} cm)")
    
    # 所有數據處理完畢後，為每個通道創建圖形並保存
    for ch_idx, channel in enumerate(channels):
        ch_data = channel_data[ch_idx]
        
        # 第一个图 - 相位信息
        fig1 = plt.figure(figsize=(16, 10))
        plt.suptitle(f'{filename}', fontsize=16)
        
        # 包裹相位信息
        plt.subplot(3, 1, 1)
        plt.title(f"Wrapped Phase - Channel {channel+1} ({len(ch_data['times'])} time points = {len(ch_data['times'])/20:.2f}s)")
        plt.plot(ch_data['times'], ch_data['phase_wrapped'], 
                label='Wrapped Phase', color='blue', alpha=0.7)
        plt.ylabel('Phase (radians)')
        plt.legend()
        plt.grid(True)
        
        # 解卷繞相位信息
        plt.subplot(3, 1, 2)
        plt.title(f"Unwrapped Phase - Channel {channel+1}")
        plt.plot(ch_data['times'], ch_data['phase_unwrapped'], 
                label='Unwrapped Phase', color='green', alpha=0.7)
        plt.ylabel('Phase (radians)')
        plt.legend()
        plt.grid(True)
        
        # 相位差分
        plt.subplot(3, 1, 3)
        plt.title(f"Phase Difference - Channel {channel+1}")
        plt.plot(ch_data['times'][1:], ch_data['phase_diff'], 
                label='Phase Difference', color='red', alpha=0.7)
        plt.ylabel('Phase Difference (radians)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f"{filename}_ch{channel+1}_phase.png"), dpi=300)
        plt.close(fig1)
        
        # 第二个图 - 距離信息
        fig2 = plt.figure(figsize=(16, 10))
        plt.suptitle(f'{filename}', fontsize=16)

        
        # 距離-能量分布曲線
        plt.subplot(2, 1, 1)
        plt.title(f"Distance-Energy Profile - Channel {channel+1}")
        plt.plot(distances[10:50], ch_data['energy_profile'], label='Energy Profile', color='purple')
        
        # 標記選中的bin位置（融合後的距離）
        selected_bin = ch_data['max_loc_history'][-1] if ch_data['max_loc_history'] else 0
        selected_distance = distances[selected_bin]
        plt.axvline(x=selected_distance, color='red', linestyle='--')
        plt.text(selected_distance + 5, np.max(ch_data['energy_profile'])*0.8, 
                 f'Fused Distance Bin: {selected_bin} ({selected_distance:.1f} cm)',
                 color='red', backgroundcolor='white')
        
        plt.xlabel('Distance (cm)')
        plt.ylabel('Energy')
        plt.legend()
        plt.grid(True)
        
        # 距離-時間頻譜圖
        plt.subplot(2, 1, 2)
        plt.title(f"Distance-Time Spectrogram - Channel {channel+1}")
        plt.pcolormesh(ch_data['times'], distances, np.array(ch_data['distance_spectrogram']).T)

        # 在頻譜圖上標記目標bin隨時間的變化 (使用x標記，顯示融合後的距離)
        for t_idx, t in enumerate(ch_data['times']):
            if t_idx % 20 == 0:  # 每秒標記一次 (假設20Hz採樣)
                current_bin = ch_data['max_loc_history'][t_idx]
                current_distance = distances[current_bin]
                plt.plot(t, current_distance, 'rx', markersize=8, markeredgewidth=2)

        # 文字說明
        final_bin = ch_data['max_loc_history'][-1]
        final_distance = distances[final_bin]
        plt.text(ch_data['times'][-1]/2, final_distance + 2, 
                f'Fused Distance Bin: {final_bin} ({final_distance:.1f} cm)',
                color='red', backgroundcolor='white')

        plt.colorbar(label='Intensity')
        plt.ylabel('Distance (cm)')
        plt.xlabel('Time (seconds)')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f"{filename}_ch{channel+1}_distance.png"), dpi=300)
        plt.close(fig2)
        
        # 第三个图 - 生命体征分析
        fig3 = plt.figure(figsize=(16, 10))
        plt.suptitle(f'Vital Signs Analysis - {filename} - Channel {channel+1}', fontsize=16)
        
        # 取得最新数据用于分析
        fs = 20  # 采样频率20Hz
        
        # 使用解卷绕相位数据
        phase_data = np.array(ch_data['phase_unwrapped'])
        
        # 去趋势
        detrended_phase = signal.detrend(phase_data)
        
        # 滤波提取呼吸信号 (0.1-0.5 Hz, 即6-30 bpm)
        respiration_signal = apply_bandpass_filter(detrended_phase, 0.1, 0.5, fs)
        
        # 滤波提取心跳信号 (1.0-2.5 Hz, 即60-150 bpm)
        heartbeat_signal = apply_bandpass_filter(detrended_phase, 1.0, 2.5, fs)
        
        # 绘制呼吸波
        plt.subplot(3, 1, 1)
        plt.title(f"Respiration Signal - Channel {channel+1}")
        plt.plot(ch_data['times'], respiration_signal, label='Respiration', color='blue')
        plt.ylabel('Amplitude')
        plt.legend()
        plt.grid(True)
        
        # 绘制心跳波
        plt.subplot(3, 1, 2)
        plt.title(f"Heartbeat Signal - Channel {channel+1}")
        plt.plot(ch_data['times'], heartbeat_signal, label='Heartbeat', color='red')
        plt.ylabel('Amplitude')
        plt.legend()
        plt.grid(True)
        
        # 计算并绘制频域图
        plt.subplot(3, 1, 3)
        plt.title(f"Frequency Domain Analysis - Channel {channel+1}")
        
        # 使用最近的60秒数据进行FFT分析（如果可用）
        samples_60s = min(60 * fs, len(detrended_phase))
        recent_data = detrended_phase[-samples_60s:]
        
        # 应用窗函数减少泄漏
        windowed_data = recent_data * signal.windows.hann(len(recent_data))
        
        # 计算FFT
        yf = fft(windowed_data)
        xf = fftfreq(len(windowed_data), 1/fs)
        
        # 只显示正频率部分
        pos_mask = xf > 0
        xf_pos = xf[pos_mask]
        yf_pos = np.abs(yf[pos_mask])
        
        # 转换为BPM显示
        xf_bpm = xf_pos * 60
        
        # 绘制频谱图
        plt.plot(xf_bpm, yf_pos, label='FFT Magnitude', color='green')
        
        # 标记呼吸频率范围（6-24 BPM）
        plt.axvspan(6, 24, alpha=0.2, color='blue', label='Respiration Range (6-24 BPM)')
        
        # 标记心跳频率范围（60-120 BPM）
        plt.axvspan(60, 120, alpha=0.2, color='red', label='Heartbeat Range (60-120 BPM)')
        
        # 检测并标记可能的呼吸率和心率
        resp_range_mask = (xf_bpm >= 6) & (xf_bpm <= 24)
        if any(resp_range_mask):
            resp_peak_idx = np.argmax(yf_pos[resp_range_mask])
            resp_peak_freq = xf_bpm[resp_range_mask][resp_peak_idx]
            plt.plot(resp_peak_freq, yf_pos[resp_range_mask][resp_peak_idx], 'bo', markersize=8)
            plt.text(resp_peak_freq, yf_pos[resp_range_mask][resp_peak_idx], 
                     f'{resp_peak_freq:.1f} BPM', color='blue')
        
        heart_range_mask = (xf_bpm >= 60) & (xf_bpm <= 120)
        if any(heart_range_mask):
            heart_peak_idx = np.argmax(yf_pos[heart_range_mask])
            heart_peak_freq = xf_bpm[heart_range_mask][heart_peak_idx]
            plt.plot(heart_peak_freq, yf_pos[heart_range_mask][heart_peak_idx], 'ro', markersize=8)
            plt.text(heart_peak_freq, yf_pos[heart_range_mask][heart_peak_idx], 
                     f'{heart_peak_freq:.1f} BPM', color='red')
        
        plt.xlabel('Frequency (BPM)')
        plt.ylabel('Magnitude')
        plt.legend()
        plt.grid(True)
        
        # 限制X轴范围到有意义的生命体征范围
        plt.xlim(0, 150)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, f"{filename}_ch{channel+1}_vitals.png"), dpi=300)
        plt.close(fig3)
    
    print(f"已完成 {radar_path} 的處理和圖像儲存 ({actual_timepoints} 個時間點 = {actual_timepoints/20:.2f}秒)")
    return True

def batch_process_folders(base_path, folder_list, output_base_path, seconds=180, channels=[0, 1, 2], distance_threshold=7):
    """
    批量處理多個資料夾中的雷達文件，使用距離融合演算法
    
    Parameters:
    base_path (str): 基礎路徑，包含所有數據資料夾
    folder_list (list): 要處理的資料夾列表
    output_base_path (str): 輸出的基礎路徑 (bin資料夾)
    seconds (float): 每個檔案要處理的時間長度（秒）
    channels (list): 要處理的通道列表
    distance_threshold (float): 距離融合的閾值
    """
    # 創建輸出基礎資料夾
    os.makedirs(output_base_path, exist_ok=True)
    
    # 記錄處理紀錄
    log_file = os.path.join(output_base_path, "processing_log.txt")
    with open(log_file, "w") as f:
        f.write(f"批量處理開始時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"處理的資料夾: {folder_list}\n")
        f.write(f"目標處理時間: {seconds}秒 ({int(seconds*20)}個時間點)\n")
        f.write(f"距離融合閾值: {distance_threshold} cm\n\n")
    
    # 記錄成功和失敗的檔案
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
                # 將資料夾名稱添加到檔名中，確保唯一性
                output_filename_prefix = f"{folder}_" + os.path.basename(radar_file).replace('.csv', '')
                success = PR_flow(radar_file, output_base_path, seconds=seconds, channels=channels, 
                                filename_prefix=output_filename_prefix, distance_threshold=distance_threshold)
                
                if success:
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
                    f.write(traceback.format_exc() + "\n")
    
    # 記錄處理結束時間和統計
    with open(log_file, "a") as f:
        f.write(f"\n批量處理結束時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"成功處理: {success_count} 個檔案\n")
        f.write(f"失敗處理: {fail_count} 個檔案\n")
        f.write(f"使用距離融合演算法，閾值: {distance_threshold} cm\n")
    
    print(f"批量處理完成! 成功處理: {success_count} 個檔案, 失敗處理: {fail_count} 個檔案")
    print(f"處理紀錄已保存到: {log_file}")

if __name__ == '__main__':
    # 基礎路徑和輸出路徑
    # path_folder = 'D:/new_wei_radar_dataset/'
    # path_folder = 'D:/hsp_wei_radar_dataset/'
    path_folder = 'D:/wc_radar_dataset/'
    # path_folder = 'D:/test_radar_dataset/'
    output_base_path = 'bin_old/'
    
    # 讀取資料夾列表從JSON檔案
    # with open('./new_dataset_split.json', "r") as f:
    # with open('./new_dataset_split.json', "r") as f:
    with open('./dataset_split_thesis_wc.json', "r") as f:
    # with open('./test_dataset_split.json', "r") as f:
        json_split = json.load(f)
    
    # 使用驗證集的資料夾列表
    folder_list_filter = []
    # folder_list_filter += json_split['train']
    folder_list_filter += json_split['val']
    # folder_list_filter += json_split['run_4']  # 如果這個key存在
    
    # 批量處理所有資料夾（處理240秒，使用距離融合演算法，閾值7cm）
    batch_process_folders(path_folder, folder_list_filter, output_base_path, 
                         seconds=240, channels=[0, 1, 2], distance_threshold=7)
    
    print("所有處理已完成!")