import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import traceback
from datetime import datetime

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

def plot_phase_wrap_unwrap_gif(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14, 
                               gif_path="phase_wrap_unwrap.gif", fps=5):
    """
    繪製雷達Phase Wrapped和Unwrapped動態圖並生成GIF
    
    Parameters:
    radar_path (str): 雷達CSV文件的路徑
    channel (int): 要處理的通道 (0, 1, or 2)
    start_time (int): 起始時間點（秒）
    duration (int): 持續時間（秒）
    fixed_bin (int): 固定使用的bin索引
    gif_path (str): 輸出GIF路徑
    fps (int): 幀率
    """
    try:
        from PIL import Image
        import io
        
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
                print(f"數據處理進度: {(i - start_index) / process_points * 100:.1f}%")
            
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
        
        # 生成動畫幀
        images = []
        total_frames = int(duration * fps)
        
        print(f"生成 GIF 動畫... 總幀數: {total_frames}")
        
        for frame in range(total_frames):
            if frame % 10 == 0:
                print(f"生成進度: {frame/total_frames*100:.1f}%")
            
            # 計算當前要顯示到第幾個數據點
            current_sample = int(frame * len(relative_times) / total_frames)
            current_sample = min(current_sample, len(relative_times) - 1)
            
            # 創建圖形 - 兩個子圖
            fig = plt.figure(figsize=(18, 10))
            
            # 第一個子圖：Phase Wrapped
            plt.subplot(2, 1, 1)
            # 顯示到當前時間點的數據
            plt.plot(relative_times[:current_sample+1], all_wrapped_phases[:current_sample+1], linewidth=2)
            # 添加當前時間線
            plt.axvline(x=relative_times[current_sample], color='red', linestyle='--', linewidth=2, alpha=0.7)
            plt.title(f"Phase (radar) - Channel 3", fontsize=18)
            plt.ylabel("Radian", fontsize=16)
            plt.xlabel("Time(s)", fontsize=16)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            # 設定軸範圍
            plt.xlim(0, duration)
            plt.ylim(np.min(all_wrapped_phases) * 1.1, np.max(all_wrapped_phases) * 1.1)
            
            # 第二個子圖：Phase Unwrapped
            plt.subplot(2, 1, 2)
            # 顯示到當前時間點的數據
            plt.plot(relative_times[:current_sample+1], unwrapped_phase[:current_sample+1], linewidth=2)
            # 添加當前時間線
            plt.axvline(x=relative_times[current_sample], color='red', linestyle='--', linewidth=2, alpha=0.7)
            plt.title(f"Unwrap (radar) - Channel 3", fontsize=18)
            plt.ylabel("Radian", fontsize=16)
            plt.xlabel("Time(s)", fontsize=16)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            # 設定軸範圍
            plt.xlim(0, duration)
            plt.ylim(np.min(unwrapped_phase) * 1.1, np.max(unwrapped_phase) * 1.1)
            
            # 調整圖形佈局
            plt.tight_layout(pad=2.0)
            
            # 將圖形轉換為 PIL Image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=80, bbox_inches='tight')
            buf.seek(0)
            img = Image.open(buf)
            images.append(img.copy())
            buf.close()
            plt.close()
        
        # 保存為 GIF
        duration_ms = int(1000 / fps)
        images[0].save(
            gif_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0
        )
        
        print(f"GIF 動畫已成功保存為: {gif_path}")
        
        if os.path.exists(gif_path):
            file_size = os.path.getsize(gif_path) / (1024 * 1024)
            print(f"檔案大小: {file_size:.2f} MB")
        
        return True
        
    except ImportError:
        print("需要安裝 PIL/Pillow：pip install Pillow")
        return False
    except Exception as e:
        print(f"創建 GIF 失敗: {str(e)}")
        return False

def plot_phase_wrap_unwrap_fullview_gif(radar_path, channel=0, start_time=30, duration=40, fixed_bin=14, 
                                        gif_path="phase_wrap_unwrap_fullview.gif", fps=5):
    """
    繪製雷達Phase Wrapped和Unwrapped動態圖（完整視圖版本）
    顯示完整的時間範圍，線條逐漸繪製
    """
    try:
        from PIL import Image
        import io
        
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
        process_points = end_index - start_index + 1
        
        print(f"正在處理通道 {channel+1}，時間範圍 {start_time}-{start_time+duration}秒，共 {process_points} 個時間點...")
        print(f"使用固定bin：{fixed_bin}，對應距離約 {fixed_bin * 3.75:.2f} cm")
        
        # 所有相位數據容器
        all_wrapped_phases = []
        
        # 處理指定範圍的雷達數據
        for i in range(start_index, end_index + 1):
            if (i - start_index) % 100 == 0:
                print(f"數據處理進度: {(i - start_index) / process_points * 100:.1f}%")
            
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
        
        # 生成動畫幀
        images = []
        total_frames = int(duration * fps)
        
        print(f"生成完整視圖 GIF 動畫... 總幀數: {total_frames}")
        
        for frame in range(total_frames):
            if frame % 10 == 0:
                print(f"生成進度: {frame/total_frames*100:.1f}%")
            
            # 計算當前要顯示到第幾個數據點
            current_sample = int(frame * len(relative_times) / total_frames)
            current_sample = min(current_sample, len(relative_times) - 1)
            
            # 創建圖形 - 兩個子圖
            fig = plt.figure(figsize=(18, 10))
            
            # 第一個子圖：Phase Wrapped
            plt.subplot(2, 1, 1)
            # 背景顯示完整數據（淺色）
            plt.plot(relative_times, all_wrapped_phases, 'lightblue', linewidth=1, alpha=0.3)
            # 前景顯示到當前時間點的數據（深色）
            plt.plot(relative_times[:current_sample+1], all_wrapped_phases[:current_sample+1], linewidth=3)
            # 添加當前時間線
            plt.axvline(x=relative_times[current_sample], color='red', linestyle='--', linewidth=2, alpha=0.8)
            plt.title(f"Phase (radar) - Channel 3", fontsize=18)
            plt.ylabel("Radian", fontsize=16)
            plt.xlabel("Time(s)", fontsize=16)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            # 設定軸範圍
            plt.xlim(0, duration)
            plt.ylim(np.min(all_wrapped_phases) * 1.1, np.max(all_wrapped_phases) * 1.1)
            
            # 第二個子圖：Phase Unwrapped
            plt.subplot(2, 1, 2)
            # 背景顯示完整數據（淺色）
            plt.plot(relative_times, unwrapped_phase, 'lightgreen', linewidth=1, alpha=0.3)
            # 前景顯示到當前時間點的數據（深色）
            plt.plot(relative_times[:current_sample+1], unwrapped_phase[:current_sample+1], linewidth=3)
            # 添加當前時間線
            plt.axvline(x=relative_times[current_sample], color='red', linestyle='--', linewidth=2, alpha=0.8)
            plt.title(f"Unwrap (radar) - Channel 3", fontsize=18)
            plt.ylabel("Radian", fontsize=16)
            plt.xlabel("Time(s)", fontsize=16)
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.xticks(fontsize=14)
            plt.yticks(fontsize=14)
            # 設定軸範圍
            plt.xlim(0, duration)
            plt.ylim(np.min(unwrapped_phase) * 1.1, np.max(unwrapped_phase) * 1.1)
            
            # 調整圖形佈局
            plt.tight_layout(pad=2.0)
            
            # 將圖形轉換為 PIL Image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=80, bbox_inches='tight')
            buf.seek(0)
            img = Image.open(buf)
            images.append(img.copy())
            buf.close()
            plt.close()
        
        # 保存為 GIF
        duration_ms = int(1000 / fps)
        images[0].save(
            gif_path,
            save_all=True,
            append_images=images[1:],
            duration=duration_ms,
            loop=0
        )
        
        print(f"完整視圖 GIF 動畫已成功保存為: {gif_path}")
        
        if os.path.exists(gif_path):
            file_size = os.path.getsize(gif_path) / (1024 * 1024)
            print(f"檔案大小: {file_size:.2f} MB")
        
        return True
        
    except ImportError:
        print("需要安裝 PIL/Pillow：pip install Pillow")
        return False
    except Exception as e:
        print(f"創建 GIF 失敗: {str(e)}")
        return False

# 使用範例
if __name__ == '__main__':
    # 指定要處理的雷達檔案路徑
    radar_path = r'D:\wc_radar_dataset\Sub_4_1_l2\BESTradar_Sub_4_1_l2_2025-03-27 15-18-44.csv'
    
    # 設定要處理的通道（0, 1, 或 2）
    channel = 1
    
    print("選擇 GIF 動畫類型：")
    print("1. 基本版本 - 線條逐漸繪製")
    print("2. 完整視圖版本 - 顯示完整背景 + 前景繪製")
    
    choice = input("請選擇 (1/2): ").strip()
    
    if choice == "2":
        # 完整視圖版本
        success = plot_phase_wrap_unwrap_fullview_gif(
            radar_path=radar_path,
            channel=channel,
            start_time=30,    # 起始時間（秒）
            duration=40,      # 持續時間（秒）
            fixed_bin=14,     # 固定使用的bin
            gif_path="phase_wrap_unwrap_fullview.gif",
            fps=5             # 幀率
        )
    else:
        # 基本版本
        success = plot_phase_wrap_unwrap_gif(
            radar_path=radar_path,
            channel=channel,
            start_time=30,    # 起始時間（秒）
            duration=40,      # 持續時間（秒）
            fixed_bin=14,     # 固定使用的bin
            gif_path="phase_wrap_unwrap.gif",
            fps=5             # 幀率
        )
    
    if success:
        print("Phase Wrapped/Unwrapped GIF 動畫生成完成！")
    else:
        print("GIF 動畫生成失敗！")
        print("請確認已安裝 Pillow: pip install Pillow")