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
    def __init__(self, distance_cm=75):
        self.fft_data_amp = []
        self.angle_fft = []
        self.max_loc = int(distance_cm / 3.75)  # 根據距離計算bin值
        self.breathing_rate = []
        self.heart_rate = []
        
    def update(self, data):
        radar_fft = np.fft.fft(data[-1][12:])
        real_part = np.real(radar_fft)
        real_part[0:3] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0:3] = 0
        
        # 計算FFT振幅
        current_fft_amp = np.abs(radar_fft)
        self.fft_data_amp.append(current_fft_amp)
        self.angle_fft.append(np.arctan2(real_part, imag_part))
        
        # 控制資料量，保持最多400筆資料
        if len(self.fft_data_amp) > 400:
            del self.fft_data_amp[0]
            del self.angle_fft[0]
        
        # 計算相位 - 使用設定的距離bin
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

def PR_flow(radar_path, output_folder, seconds=180, channels=[0, 1, 2], filename_prefix=None, show_plots=True, distance_cm=75, use_last_seconds=None):
    """
    主要的雷達處理流程函數，使用固定距離
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    output_folder (str): 輸出圖形的資料夾路徑
    seconds (float): 要處理的時間長度（秒）
    channels (list): 要處理的通道列表
    filename_prefix (str): 自定義的檔名前綴，用於確保檔案名稱唯一
    show_plots (bool): 是否顯示圖表（除了保存外）
    distance_cm (float): 要分析的距離（公分）
    use_last_seconds (float): 如果指定，則只使用最後N秒的數據進行分析
    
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
    distance_bin = int(distance_cm / 3.75)
    radar_processors = [radar_extract_phase(distance_cm) for _ in channels]
    
    # 取得最大可能的秒數（基於第一個通道）
    max_possible_seconds = len(radar_data[0]) / 20
    print(f"數據總長度: {max_possible_seconds:.2f} 秒 ({len(radar_data[0])} 個時間點)")
    
    # 決定實際要處理的時間範圍
    if use_last_seconds is not None:
        # 使用最後N秒的數據
        if use_last_seconds > max_possible_seconds:
            print(f"警告：要求的最後{use_last_seconds}秒超過數據長度，將使用全部數據：{max_possible_seconds:.2f}秒")
            start_time_point = 0
            actual_seconds = max_possible_seconds
        else:
            start_time_point = len(radar_data[0]) - int(use_last_seconds * 20)
            actual_seconds = use_last_seconds
        print(f"使用最後 {actual_seconds:.2f} 秒的數據進行分析")
    else:
        # 使用前N秒的數據（原來的邏輯）
        if seconds > max_possible_seconds:
            print(f"警告：要求的時間（{seconds}秒）超過數據長度，將使用最大可能值：{max_possible_seconds:.2f}秒")
            seconds = max_possible_seconds
        start_time_point = 0
        actual_seconds = seconds
        print(f"使用前 {actual_seconds:.2f} 秒的數據進行分析")
    
    # 計算實際處理的時間點數量
    actual_timepoints = int(actual_seconds * 20)
    end_time_point = start_time_point + actual_timepoints
    
    print(f"實際處理時間點：{actual_timepoints} 個時間點 ({actual_timepoints/20:.2f}秒)")
    print(f"處理範圍：第 {start_time_point} 到第 {end_time_point-1} 個時間點")
    
    # 為每個通道創建數據存儲列表
    channel_data = [{
        'spectrogram': [],
        'distance_spectrogram': [],
        'phase_wrapped': [],
        'phase_unwrapped': [],
        'phase_diff': [],
        'times': []
    } for _ in channels]
    
    freq = np.linspace(0.0, 20*1.0/(2.0), 512)
    distances = np.array([i * 3.75 for i in range(50)])
    
    # 處理指定範圍的數據
    for i in range(start_time_point, end_time_point):
        for ch_idx, channel in enumerate(channels):
            radar_phase = radar_processors[ch_idx].update([radar_data[channel][i]])
            
            ch_data = channel_data[ch_idx]
            ch_data['spectrogram'].append(radar_processors[ch_idx].fft_data_amp[-1][:256])
            ch_data['distance_spectrogram'].append(radar_processors[ch_idx].fft_data_amp[-1][:50])
            # 調整時間軸，讓它從0開始
            ch_data['times'].append((i - start_time_point)/20)
            
            # 計算相位，使用設定的距離bin
            current_phase = radar_processors[ch_idx].angle_fft[-1][distance_bin]
            ch_data['phase_wrapped'].append(current_phase)
            
            # 计算并存储相位解卷繞
            if len(ch_data['phase_wrapped']) > 0:
                phase_unwrapped = np.unwrap(ch_data['phase_wrapped'])
                ch_data['phase_unwrapped'] = phase_unwrapped
                
                # 计算相位差分
                if len(phase_unwrapped) > 1:
                    ch_data['phase_diff'].append(phase_unwrapped[-1] - phase_unwrapped[-2])
    
    # 輸出距離設定信息
    print(f"\n=== 距離設定信息 ===")
    print(f"設定距離: {distance_cm:.1f} cm (bin {distance_bin})")
    
    # 儲存所有生成的圖像路徑
    saved_image_paths = []
    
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
        
        # 儲存圖像
        phase_img_path = os.path.join(output_folder, f"{filename}_ch{channel+1}_phase.png")
        plt.savefig(phase_img_path, dpi=300)
        saved_image_paths.append(phase_img_path)
        
        # 如果需要顯示圖表
        if show_plots:
            plt.show()
        else:
            plt.close(fig1)
        
        # 第二个图 - 距離信息
        fig2 = plt.figure(figsize=(16, 10))
        plt.suptitle(f'{filename}', fontsize=16)
        
        # 距離-時間頻譜圖
        plt.subplot(1, 1, 1)
        plt.title(f"Distance-Time Spectrogram - Channel {channel+1}")
        plt.pcolormesh(ch_data['times'], distances, np.array(ch_data['distance_spectrogram']).T)

        # 標記固定的距離線
        plt.axhline(y=distance_cm, color='red', linestyle='--', linewidth=2, label=f'Fixed Distance: {distance_cm}cm')
        
        # 文字說明
        plt.text(ch_data['times'][-1]/2, distance_cm + 2, 
                f'Fixed Distance: bin {distance_bin} ({distance_cm:.1f} cm)',
                color='red', backgroundcolor='white')

        plt.colorbar(label='Intensity')
        plt.ylabel('Distance (cm)')
        plt.xlabel('Time (seconds)')
        plt.legend()
        
        plt.tight_layout()
        
        # 儲存圖像
        distance_img_path = os.path.join(output_folder, f"{filename}_ch{channel+1}_distance.png")
        plt.savefig(distance_img_path, dpi=300)
        saved_image_paths.append(distance_img_path)
        
        # 如果需要顯示圖表
        if show_plots:
            plt.show()
        else:
            plt.close(fig2)
        
        # 第三个图 - 生命體征分析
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
        
        # 儲存圖像
        vitals_img_path = os.path.join(output_folder, f"{filename}_ch{channel+1}_vitals.png")
        plt.savefig(vitals_img_path, dpi=300)
        saved_image_paths.append(vitals_img_path)
        
        # 如果需要顯示圖表
        if show_plots:
            plt.show()
        else:
            plt.close(fig3)
    
    print(f"已完成 {radar_path} 的處理和圖像儲存 ({actual_timepoints} 個時間點 = {actual_timepoints/20:.2f}秒)")
    print(f"所有圖像已儲存在: {output_folder}")
    
    # 列出所有生成的圖像
    print("生成的圖像檔案:")
    for idx, img_path in enumerate(saved_image_paths):
        print(f"{idx+1}. {img_path}")
    
    return True

if __name__ == '__main__':
    # 單一檔案處理
    # 指定要處理的雷達檔案路徑
    # radar_path = r'D:\new_wei_radar_dataset\Sub_2_1_l3\BESTradar_Sub_2_1_l3_2025-02-20 13_59_10.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_1_2_h2\BESTradar_Sub_1_2_h2_2025-07-09 14-24-13.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_1_2_h12\BESTradar_Sub_1_2_h12_2025-07-23 14-56-28.csv'
    radar_path = r'D:\wc_radar_dataset\Sub_1_2_h14\BESTradar_Sub_1_2_h14_2025-07-23 16-03-45.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_1_2_h1\BESTradar_Sub_1_2_h1_2025-07-09 14-16-46.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_3_2_h1\BESTradar_Sub_3_2_h1_2025-07-09 11-58-40.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_3_2_h2\BESTradar_Sub_3_2_h2_2025-07-09 12-10-26.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_7_2_h1\BESTradar_Sub_7_2_h1_2025-05-05 14-37-55.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_7_2_h2\BESTradar_Sub_7_2_h2_2025-05-05 14-48-18.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_9_2_h6\BESTradar_Sub_9_2_h6_2025-06-18 15-27-15.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_9_2_h7\BESTradar_Sub_9_2_h7_2025-06-18 13-41-27.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_15_2_h1\BESTradar_Sub_15_2_h1_2025-07-17 17-44-19.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_15_2_h2\BESTradar_Sub_15_2_h2_2025-07-17 17-52-18.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_18_2_h1\BESTra。。dar_Sub_18_2_h1_2025-07-17 15-23-14.csv'
    # radar_path = r'D:\wc_radar_dataset\Sub_18_2_h2\BESTradar_Sub_18_2_h2_2025-07-17 15-30-44.csv'
    # 指定輸出資料夾
    output_folder = 'bin/'
    
    # 確保輸出資料夾存在
    os.makedirs(output_folder, exist_ok=True)
    
    # 處理單一檔案並顯示圖形
    print(f"開始處理單一檔案: {radar_path}")
    print("範例用法:")
    
    # 範例1: 使用75cm距離，分析180秒數據的最後120秒
    # print("\n=== 範例1: 180秒數據使用最後120秒，距離75cm ===")
    # success1 = PR_flow(radar_path, output_folder, channels=[0, 1, 2], 
    #                    show_plots=False, distance_cm=75, use_last_seconds=120)
    
    # 範例2: 使用60cm距離，分析240秒數據的最後180秒  
    # print("\n=== 範例2: 240秒數據使用最後180秒，距離60cm ===")
    success2 = PR_flow(radar_path, output_folder, channels=[0, 1, 2], 
                       show_plots=True, distance_cm=52, use_last_seconds=180)
    
    # 範例3: 使用90cm距離，分析前180秒數據
    # print("\n=== 範例3: 使用前180秒，距離90cm ===")
    # success3 = PR_flow(radar_path, output_folder, seconds=180, channels=[0, 1, 2], 
    #                    show_plots=True, distance_cm=90)
 