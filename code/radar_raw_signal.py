
import numpy as np
import filter
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt

import signal_process

def PR_flow(file_path, visualization_config=None):
    """
    雷達信號處理和視覺化流程
    Args:
        file_path (str): 雷達數據檔案路徑
        visualization_config (dict): 配置要顯示的圖表
    """
    if visualization_config is None:
        visualization_config = {
            'raw_radar': True,          # 原始雷達信號
            'raw_phase': True,          # 原始相位信號
            'fft_analysis': True,       # FFT分析
            'distance_fft': True,       # 距離-FFT分析
            'filtered_signals': True,    # 濾波後的信號
            'filtered_rr': True,        # 濾波後的呼吸信號
            'filtered_pr': True,        # 濾波後的脈搏信號
            'phase_wrapped': True,      # 相位包絡圖
            'movement_analysis': True,   # 運動分析圖
            'spectrogram': True         # 頻譜圖
        }

    # 讀取數據
    radar_data_raw = signal_process.read_radar_data(file_path)[1]
    radar_extract_phase_0 = signal_process.radar_extract_phase()
    
    # 初始化數據儲存列表
    spectrogram = []
    times = []
    raw_phase_data = []  # 儲存原始相位數據
    
    # 處理每一幀數據並收集完整資料
    all_filtered_rr = []
    all_filtered_pr = []
    all_raw_signals = []
    all_fft_data = []
    all_distance_fft = []
    all_phase_data = []
    
    # 處理每一幀數據
    for i in range(len(radar_data_raw)):
        radar_phase = radar_extract_phase_0.update([radar_data_raw[i]], 0)
        
        try:
            raw_phase_data.append(radar_phase[-1])  # 儲存原始相位數據
        except:
            pass
            
        # 收集所有數據
        if i >= 399:  # 確保有足夠的數據進行濾波
            # 收集濾波後的呼吸信號
            filtered_rr = filter.butter_bandpass_filter(radar_phase, 0.05, 0.6, 20, 4)
            all_filtered_rr.append(filtered_rr[-1])
            
            # 收集濾波後的脈搏信號
            filtered_pr = filter.butter_bandpass_filter(radar_phase, 1, 2, 20, 4)
            all_filtered_pr.append(filtered_pr[-1])
            
        # 收集原始信號和FFT數據
        all_raw_signals.append(radar_data_raw[i][12:])
        all_fft_data.append(radar_extract_phase_0.fft_data_amp[-1][:50])
        all_distance_fft.append([i*3.75 for i in range(50)])
        
        # 收集相位數據
        if len(radar_extract_phase_0.angle_fft) > 0:
            all_phase_data.append(radar_extract_phase_0.angle_fft[-1][radar_extract_phase_0.max_loc])
        
        # 收集頻譜圖數據
        spectrogram.append(radar_extract_phase_0.fft_data_amp[-1][:50])
        times.append(i/20)
        print(f"Processing frame {i}/{len(radar_data_raw)}")

    # 顯示原始相位信號
    if visualization_config.get('raw_phase', True):
        plt.figure(figsize=(15, 5))
        plt.title("Raw Phase Signal")
        plt.plot([i/20 for i in range(len(raw_phase_data))], raw_phase_data)
        plt.ylabel("Phase")
        plt.xlabel("Time(s)")
        plt.grid(True)
        plt.show()

    # 繪製濾波前後的訊號比較
    if visualization_config['filtered_signals']:
        plt.figure(figsize=(15, 15))
        
        # 原始相位信號
        plt.subplot(3, 1, 1)
        plt.title("Raw Phase Signal")
        plt.plot([i/20 for i in range(len(raw_phase_data))], raw_phase_data)
        plt.ylabel("Phase")
        plt.xlabel("Time(s)")
        plt.grid(True)
        
        # 濾波後的呼吸信號
        plt.subplot(3, 1, 2)
        plt.title("Filtered RR Signal")
        plt.plot([i/20 for i in range(len(all_filtered_rr))], all_filtered_rr)
        plt.ylabel("Amplitude")
        plt.xlabel("Time(s)")
        plt.grid(True)
        
        # 濾波後的脈搏信號
        plt.subplot(3, 1, 3)
        plt.title("Filtered PR Signal")
        plt.plot([i/20 for i in range(len(all_filtered_pr))], all_filtered_pr)
        plt.ylabel("Amplitude")
        plt.xlabel("Time(s)")
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()

    # 相位包絡圖
    if visualization_config.get('phase_wrapped', True):
        plt.figure(figsize=(15, 5))
        plt.title('Complete Phase Wrapped')
        plt.plot([i/20 for i in range(len(all_phase_data))], all_phase_data)
        plt.xlabel('Time(s)')
        plt.ylabel('Phase')
        plt.grid(True)
        plt.show()

    # 運動分析圖
    if visualization_config.get('movement_analysis', True):
        plt.figure(figsize=(15, 8))
        
        plt.subplot(2, 1, 1)
        plt.title("Movement Analysis (FFT)")
        freq = np.linspace(0.0, 20*1.0/(2.0), 200)*60
        fft_result = np.abs(np.fft.fft(raw_phase_data))
        plt.plot(freq[:50], fft_result[:50])
        plt.ylabel("Amplitude")
        plt.xlabel("BPM")
        plt.grid(True)

        plt.subplot(2, 1, 2)
        plt.title("Filtered Signal")
        filtered_data = filter.butter_bandpass_filter(raw_phase_data, 1, 2.5, 20, 4)
        plt.plot([i/20 for i in range(len(filtered_data))], filtered_data)
        plt.ylabel("Amplitude")
        plt.xlabel("Time(s)")
        plt.grid(True)
        
        plt.tight_layout()
        plt.show()

    # 頻譜圖
    if visualization_config['spectrogram']:
        plt.figure(figsize=(15, 6))
        plt.pcolormesh(times, [i*3.75 for i in range(50)], np.array(spectrogram).T)
        color_bar = plt.colorbar(plt.cm.ScalarMappable(norm=None, cmap='viridis'))
        color_bar.set_label('Intensity')
        plt.xlabel('Time(s)')
        plt.ylabel('Distance(cm)')
        plt.title('Radar Signal Spectrogram')
        plt.show()
    
    return radar_extract_phase_0

if __name__ == '__main__':
    # 方法1：使用所有預設值
    # file_path = r'x:\hsp_radar_thermal_dataset\Sub_0_nomask_front_0\BESTradar_Sub_0_nomask_front_0_2024-01-19 14_01_40.csv'
    # file_path = r'D:\wei_radar_thermal_dataset2\Sub_0_0_l2\BESTradar_Sub_0_0_l2_2024-11-13 15_31_40.csv'
    
    # file_path = r'D:\data_1204\bed_01\BESTradar_bed_01_2024-12-04 16_06_40.csv'
    # file_path = r'D:\data_1204\sit_01\BESTradar_sit_01_2024-12-04 14_18_10.csv'
    # file_path = r'D:\data_1204\sit_nobelt_01\BESTradar_sit_nobelt_01_2024-12-04 14_36_30.csv'
    # file_path = r'D:\data_1204\wall_01\BESTradar_wall_01_2024-12-04 15_21_40.csv'
    # file_path = r'D:\data_1205\wei_out6mm_3min\BESTradar_wei_out6mm_3min_2024-12-05 16_18_40.csv'
    # file_path = r'D:\data_1205\out6mm_3min\BESTradar_out6mm_3min_2024-12-05 16_09_20.csv'
    file_path = r'D:\new_wei_radar_dataset\Sub_2_1_l3\BESTradar_Sub_2_1_l3_2025-02-20 13_59_10.csv'
    
    # 自定義要顯示的圖表
    viz_config = {
        'raw_radar': True,           # 顯示原始雷達信號
        'fft_analysis': True,        # 顯示FFT分析
        'distance_fft': True,        # 顯示距離-FFT分析
        'filtered_signals': True,    # 顯示濾波後的信號
        'filtered_rr': True,         # 顯示呼吸信號
        'filtered_pr': True,         # 顯示脈搏信號
        'phase_wrapped': True,       # 顯示相位包絡圖
        'movement_analysis': True,   # 顯示運動分析圖
        'spectrogram': True          # 顯示頻譜圖
    }
    # PR_flow(file_path)
    PR_flow(file_path, viz_config)