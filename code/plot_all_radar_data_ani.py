import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq
import os
import glob
import traceback
import matplotlib.animation as animation
from IPython.display import HTML
from datetime import datetime
import json

# 重用現有的函數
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

class radar_extract_phase:
    def __init__(self):
        self.fft_data_amp = []
        self.angle_fft = []
        self.low_distance_list = []
        self.max_loc = 0
        self.breathing_rate = []
        self.heart_rate = []
        self.max_energy_bin = None
        self.max_energy_values = []
        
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
        
        # 控制資料量，保持最多400筆資料
        if len(self.fft_data_amp) > 400:
            del self.fft_data_amp[0]
            del self.angle_fft[0]
        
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
        
        if len(angle_fft_last_ma) == 0:
            return [0]
        return angle_fft_last_ma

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

def animate_radar_processing(radar_path, output_folder, seconds=180, channels=[0, 1, 2], fps=10, save_animation=True, filename_prefix=""):
    """
    創建雷達數據處理的動畫
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    output_folder (str): 輸出動畫的資料夾路徑
    seconds (int): 要處理的時間長度（秒）
    channels (list): 要處理的通道列表
    fps (int): 動畫的每秒幀數
    save_animation (bool): 是否保存動畫為MP4文件
    filename_prefix (str): 文件名前綴
    
    Returns:
    list: 創建的動畫文件路徑列表
    """
    # 讀取雷達數據
    radar_data = read_radar_data(radar_path)
    if radar_data is None:
        return False
    
    # 創建輸出資料夾（如果不存在）
    os.makedirs(output_folder, exist_ok=True)
    
    # 獲取檔案名稱作為圖片前綴
    base_filename = os.path.basename(radar_path).replace('.csv', '')
    if filename_prefix:
        base_filename = f"{filename_prefix}_{base_filename}"
    
    # 計算資料的最大可能秒數
    max_possible_seconds = len(radar_data[0]) / 20
    print(f"Data can display up to {max_possible_seconds:.2f} seconds ({len(radar_data[0])} time points)")
    
    # 調整處理的秒數（如果需要）
    if seconds > max_possible_seconds:
        print(f"Warning: Requested time ({seconds}s) exceeds data length, using max value: {max_possible_seconds:.2f}s")
        seconds = max_possible_seconds
    
    # 為每個通道設置處理
    animations_created = []
    
    for ch_idx, channel in enumerate(channels):
        print(f"Processing channel {channel+1}...")
        
        # 設置圖形 - 只包含我們要的兩個圖表
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))
        fig.suptitle(f'Radar Analysis - {base_filename} - Channel {channel+1}', fontsize=16)
        
        # 設置雷達處理器
        radar_processor = radar_extract_phase()
        
        # 設置距離資料
        distances = np.array([i * 3.75 for i in range(50)])
        
        # 設置頻譜圖資料存儲
        spectrogram_data = []
        energy_profile = np.zeros(40)  # 初始化為0
        times = []
        max_loc_history = []
        
        # 設置計算每秒所需的樣本數
        samples_per_second = 20
        
        # 計算總共需要處理的時間點
        target_timepoints = int(seconds * samples_per_second)
        actual_timepoints = min(target_timepoints, len(radar_data[0]))
        
        # 初始化圖形
        energy_line, = ax1.plot(distances[10:50], energy_profile, label='Energy Profile', color='purple')
        max_loc_line = ax1.axvline(x=0, color='red', linestyle='--')
        max_loc_text = ax1.text(0, 0, '', color='red', backgroundcolor='white')
        
        # 初始化頻譜圖
        spectrogram_img = ax2.pcolormesh([[0]], cmap='viridis')
        max_loc_marker, = ax2.plot([], [], 'rx', markersize=8, markeredgewidth=2)
        
        # 設置軸標籤和標題
        ax1.set_title("Distance-Energy Profile")
        ax1.set_xlabel("Distance (cm)")
        ax1.set_ylabel("Energy")
        ax1.grid(True)
        
        ax2.set_title("Distance-Time Spectrogram")
        ax2.set_xlabel("Time (seconds)")
        ax2.set_ylabel("Distance (cm)")
        ax2.set_ylim(distances[10], distances[49])
        
        # 初始化一個colorbar
        cbar = fig.colorbar(spectrogram_img, ax=ax2, label='Intensity')
        
        # 設置緊湊佈局
        plt.tight_layout()

        # 定義動畫初始化函數
        def init():
            energy_line.set_ydata(np.zeros_like(distances[10:50]))
            max_loc_line.set_xdata([0])
            max_loc_text.set_position((0, 0))
            max_loc_text.set_text('')
            spectrogram_img.set_array(np.zeros_like([[0]]).ravel())
            max_loc_marker.set_data([], [])
            return energy_line, max_loc_line, max_loc_text, spectrogram_img, max_loc_marker

        # 定義動畫更新函數
        def update(frame):
            nonlocal energy_profile, spectrogram_data, times, max_loc_history
            
            # 現在每個frame處理一批數據點（一秒鐘的數據）
            frame_start = frame * samples_per_second
            frame_end = min(frame_start + samples_per_second, actual_timepoints)
            
            if frame_start >= actual_timepoints:
                return energy_line, max_loc_line, max_loc_text, spectrogram_img, max_loc_marker
            
            # 處理這一批（這一秒）的數據
            for i in range(frame_start, frame_end):
                radar_processor.update([radar_data[channel][i]], 0)
                
                # 存儲時間點
                times.append(i/samples_per_second)
                
                # 存儲頻譜圖數據
                spectrogram_data.append(radar_processor.fft_data_amp[-1][:50])
                
                # 記錄當前的max_loc
                max_loc_history.append(radar_processor.max_loc)
            
            # 獲取最新的能量分布和最大位置
            energy_profile = radar_processor.max_energy_values
            current_max_loc = radar_processor.max_loc
            current_distance = distances[current_max_loc]
            
            # 更新能量分布圖
            energy_line.set_ydata(energy_profile)
            ax1.set_ylim(0, np.max(energy_profile) * 1.1)
            
            # 更新最大位置線和文字
            max_loc_line.set_xdata([current_distance, current_distance])
            max_loc_text.set_position((current_distance + 2, np.max(energy_profile) * 0.8))
            max_loc_text.set_text(f'Max Energy Bin: {current_max_loc} ({current_distance:.1f} cm)')
            
            # 更新頻譜圖
            if len(times) > 1:
                # 轉換為數組並透置以適合pcolormesh
                spec_array = np.array(spectrogram_data).T
                
                # 獲取時間範圍
                time_range = [times[0], times[-1]]
                
                # 更新頻譜圖
                ax2.clear()
                ax2.set_title("Distance-Time Spectrogram")
                ax2.set_xlabel("Time (seconds)")
                ax2.set_ylabel("Distance (cm)")
                
                # 再次繪製頻譜圖
                spectrogram_img = ax2.pcolormesh(times, distances, spec_array, cmap='viridis', shading='auto')
                
                # 在頻譜圖上標記目標bin位置
                current_times = []
                current_max_locs = []
                for t_idx, t in enumerate(times):
                    if t_idx % 20 == 0 or t_idx == len(times)-1:  # 每秒標記一次
                        current_times.append(t)
                        current_bin = max_loc_history[t_idx]
                        current_max_locs.append(distances[current_bin])
                
                max_loc_marker, = ax2.plot(current_times, current_max_locs, 'rx', markersize=8, markeredgewidth=2)
                
                # 設置合適的y軸範圍
                ax2.set_ylim(distances[10], distances[49])
                
                # 設置x軸範圍為當前已處理的時間
                ax2.set_xlim(0, times[-1])
            
            return energy_line, max_loc_line, max_loc_text, spectrogram_img, max_loc_marker

        # 創建動畫
        ani = animation.FuncAnimation(
            fig, update, frames=int(seconds), init_func=init, 
            blit=False, interval=1000/fps, repeat=False
        )
        
        # 保存動畫
        if save_animation:
            # 檢查是否安裝了ffmpeg
            try:
                mp4_path = os.path.join(output_folder, f"{base_filename}_ch{channel+1}_animation.mp4")
                ani.save(mp4_path, writer='ffmpeg', fps=fps, dpi=100)
                print(f"Animation saved to: {mp4_path}")
                animations_created.append(mp4_path)
            except Exception as e:
                print(f"Error saving animation: {e}")
                print("Please make sure ffmpeg is installed and in PATH. Trying with pillow instead...")
                try:
                    gif_path = os.path.join(output_folder, f"{base_filename}_ch{channel+1}_animation.gif")
                    ani.save(gif_path, writer='pillow', fps=fps, dpi=100)
                    print(f"GIF animation saved to: {gif_path}")
                    animations_created.append(gif_path)
                except Exception as e2:
                    print(f"Error saving GIF: {e2}")
        
        plt.close(fig)
    
    # 返回創建的動畫列表
    return animations_created

def process_radar_files(base_path, folder_list, output_folder, seconds=180, channels=[0, 1, 2], fps=5):
    """
    批量處理雷達檔案並生成動畫
    
    Parameters:
    base_path (str): 基礎路徑
    folder_list (list): 資料夾列表
    output_folder (str): 輸出資料夾
    seconds (int): 每個檔案處理的時間長度（秒）
    channels (list): 要處理的通道列表
    fps (int): 動畫的每秒幀數
    """
    # 創建輸出資料夾
    os.makedirs(output_folder, exist_ok=True)
    
    # 記錄處理紀錄
    log_file = os.path.join(output_folder, "animation_processing_log.txt")
    with open(log_file, "w") as f:
        f.write(f"Batch processing started at: {datetime.now()}\n")
        f.write(f"Folders to process: {folder_list}\n")
        f.write(f"Seconds to process per file: {seconds}\n")
        f.write(f"Channels to process: {channels}\n")
        f.write(f"Animation FPS: {fps}\n\n")
    
    # 計數器
    success_count = 0
    fail_count = 0
    
    # 遍歷每個資料夾
    for folder in folder_list:
        folder_path = os.path.join(base_path, folder)
        if not os.path.exists(folder_path):
            print(f"Warning: Folder {folder_path} does not exist, skipping")
            with open(log_file, "a") as f:
                f.write(f"Warning: Folder {folder_path} does not exist, skipped\n")
            continue
        
        # 尋找資料夾中的所有雷達CSV檔案
        radar_files = glob.glob(os.path.join(folder_path, "*radar*.csv"))
        
        if not radar_files:
            print(f"Warning: No radar CSV files found in {folder_path}, skipping")
            with open(log_file, "a") as f:
                f.write(f"Warning: No radar CSV files found in {folder_path}, skipped\n")
            continue
        
        print(f"Starting to process folder {folder}, found {len(radar_files)} radar files")
        
        # 處理每個雷達檔案
        for radar_file in radar_files:
            try:
                print(f"Processing file: {radar_file}")
                
                # 添加資料夾名稱到檔案名前綴
                filename_prefix = f"{folder}"
                
                # 處理並保存動畫
                animations = animate_radar_processing(
                    radar_path=radar_file,
                    output_folder=output_folder,
                    seconds=seconds,
                    channels=channels,
                    fps=fps,
                    save_animation=True,
                    filename_prefix=filename_prefix
                )
                
                if animations:
                    success_count += 1
                    with open(log_file, "a") as f:
                        f.write(f"Success: {radar_file}\n")
                        for anim_path in animations:
                            f.write(f"  Created: {anim_path}\n")
                else:
                    fail_count += 1
                    with open(log_file, "a") as f:
                        f.write(f"Failed: {radar_file}\n")
            
            except Exception as e:
                fail_count += 1
                print(f"Error processing {radar_file}: {e}")
                with open(log_file, "a") as f:
                    f.write(f"Error: {radar_file}, Reason: {str(e)}\n")
                    f.write(traceback.format_exc() + "\n")
    
    # 記錄處理結束時間和統計
    with open(log_file, "a") as f:
        f.write(f"\nBatch processing completed at: {datetime.now()}\n")
        f.write(f"Successfully processed: {success_count} files\n")
        f.write(f"Failed to process: {fail_count} files\n")
    
    print(f"Batch processing complete! Successfully processed: {success_count} files, Failed: {fail_count} files")
    print(f"Processing log saved to: {log_file}")


if __name__ == '__main__':
    # 基礎路徑和輸出路徑
    # 請修改為你的實際路徑
    path_folder = 'D:/hsp_radar_thermal_dataset/'
    # path_folder = 'D:/new_wei_radar_dataset/'
    # path_folder = 'D:/hsp_wei_radar_dataset/'
    # path_folder = 'D:/test_radar_dataset/'
    output_folder = 'radar_animations_hsp/'
    
    # 讀取資料夾列表從JSON檔案
    # with open('./new_dataset_split.json', "r") as f:
    with open('./dataset_split_thesis_hsp.json', "r") as f:
        json_split = json.load(f)
    
    # 使用驗證集的資料夾列表
    folder_list_filter = json_split['val']
    
    # 批量處理所有資料夾（處理180秒 = 3600個時間點）
    process_radar_files(
        base_path=path_folder, 
        folder_list=folder_list_filter, 
        output_folder=output_folder, 
        seconds=180,  # 每個檔案處理3分鐘
        channels=[0, 1, 2],  # 處理所有三個通道
        fps=20  # 使用較低的fps來減少檔案大小
    )
    
    print("所有處理已完成!")