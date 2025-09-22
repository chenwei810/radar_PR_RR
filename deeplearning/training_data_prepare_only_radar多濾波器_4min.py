import cv2
import matplotlib.pyplot as plt
import sys
import pandas as pd
import time
import numpy as np
import os
import json
import glob
from multiprocessing import Process, Manager
from queue import Queue
from itertools import zip_longest
import shutil
sys.path.append('./code/')
import signal_process
import filter
import read_csv
# 移除不需要的import
# import detect_face

# 保留常數以維持兼容性
face_width_real_world = 13.9
lepton_camera_focal_length = 610.5

# 新增: 動態計算濾波器參數函數
def calculate_dynamic_filter_params(previous_bpm, snr_value, is_pr=True, is_fft=False):
    """
    根據前一次測量的心率和當前信號SNR動態計算濾波器參數
    
    參數:
    previous_bpm: 前一次測量的心率(BPM)
    snr_value: 當前信號的SNR值
    is_pr: 是否為心率(PR)濾波器，False表示呼吸率(RR)濾波器
    is_fft: 是否為FFT專用（若是，則會使用較寬的頻帶）
    
    返回:
    tuple: (low_cutoff, high_cutoff) 頻率範圍(Hz)
    """
    if is_pr:  # 心率濾波器
        if previous_bpm <= 40 or previous_bpm >= 200:
            # 無效的前一次心率，使用預設範圍
            return 1.0, 2.5  # 預設範圍 60-150 BPM
        
        # 將BPM轉換為Hz
        center_freq = previous_bpm / 60.0
        
        # 根據是否為FFT和SNR調整頻帶寬度
        if is_fft:
            # FFT傾向於更寬的頻帶
            bandwidth = 1.2  # 較寬頻帶適合FFT
        else:
            # P2P傾向於更窄的頻帶
            if snr_value < 0.3:  # 低SNR情況
                bandwidth = 0.8  # 窄頻帶
            elif snr_value < 0.6:  # 中等SNR
                bandwidth = 0.5  # 更窄
            else:  # 高SNR
                bandwidth = 0.4  # 非常窄，精確鎖定目標頻率
            
        # 計算上下限，確保在合理範圍內
        low_cutoff = max(0.01, center_freq - bandwidth/2)  # 最低不低於0.01Hz
        high_cutoff = min(3.5, center_freq + bandwidth/2)  # 最高不高於3.5Hz
    
    else:  # 呼吸率濾波器
        if previous_bpm <= 3 or previous_bpm >= 60:
            # 無效的前一次呼吸率，使用預設範圍
            return 0.05, 0.8  # 預設範圍
            
        # 將BPM轉換為Hz
        center_freq = previous_bpm / 60.0
        
        # 根據SNR調整頻帶寬度
        if snr_value < 0.3:
            bandwidth = 0.15  # 窄頻帶
        elif snr_value < 0.6:
            bandwidth = 0.25
        else:
            bandwidth = 0.35  # 寬頻帶
            
        # 計算上下限，確保在合理範圍內
        low_cutoff = max(0.01, center_freq - bandwidth/2)  # 最低不低於0.01Hz
        high_cutoff = min(1.0, center_freq + bandwidth/2)  # 最高不高於1.0Hz
    
    return low_cutoff, high_cutoff

# 修改find_best_filter_params函數以確保始終返回有效結果
def find_best_filter_params(radar_data, previous_bpm, sampling_rate=20, predict_sec=10, is_pr=True, is_fft=False):
    """
    測試多組濾波器參數，找出產生最高SNR的參數組合
    
    參數:
    radar_data: 雷達相位數據
    previous_bpm: 前一次測量的心率值
    sampling_rate: 採樣率(Hz)
    predict_sec: 用於分析的時間窗口長度(秒)
    is_pr: 是否為心率(PR)分析，False表示呼吸率(RR)分析
    is_fft: 是否為FFT專用（若是，則會選擇較寬的頻帶候選項）
    
    返回:
    tuple: (最佳濾波後數據, 最佳參數, 最佳SNR值)
    """
    # 定義候選參數組
    if is_pr:  # 心率參數
        if previous_bpm > 40 and previous_bpm < 180:
            # 根據上次心率設定幾組不同寬度的頻帶
            center = previous_bpm / 60.0
            
            if is_fft:
                # 為FFT提供更寬的頻帶選項
                candidates = [
                    (max(0.01, center - 0.7), center + 0.7),    # 寬頻帶適合FFT
                    (max(0.8, center - 0.5), min(3.0, center + 0.5)),  # 中等寬度，但有下限
                    (1.0, 2.5)                                   # 預設寬頻帶
                ]
            else:
                # 為P2P提供更窄的頻帶選項
                candidates = [
                    (max(0.01, center - 0.25), center + 0.25),    # 窄
                    (max(0.01, center - 0.5), center + 0.5),    # 中等
                    (0.8, min(3.0, center + 0.7))               # 預設範圍，但上限受心率影響
                ]
        else:
            # 沒有有效的前一次心率時使用預設參數組
            if is_fft:
                candidates = [
                    (0.8, 2.5),   # 低心率範圍
                    (1.0, 2.5),   # 預設範圍
                    (1.2, 3.0)    # 高心率範圍
                ]
            else:
                candidates = [
                    (0.8, 1.8),   # 低心率範圍
                    (1.0, 2.0),   # 中心率範圍
                    (1.2, 2.5),   # 高心率範圍
                    (1.0, 2.5)    # 預設範圍
                ]
            
        # FFT參數
        fft_range = [30, 256]  # 對應於PR的頻率範圍
        filter_order = 8  # PR濾波器階數
        default_low, default_high = 1.0, 2.5  # PR默認參數
    else:  # 呼吸率參數
        if previous_bpm > 5 and previous_bpm < 40:
            center = previous_bpm / 60.0
            candidates = [
                (max(0.01, center - 0.05), center + 0.05),  # 非常窄
                (max(0.01, center - 0.1), center + 0.1),    # 窄
                (max(0.01, center - 0.2), center + 0.2),    # 中等
                (0.05, 0.8)                                 # 預設寬頻帶
            ]
        else:
            candidates = [
                (0.05, 0.25),  # 低頻範圍
                (0.15, 0.5),   # 中頻範圍
                (0.3, 0.8),    # 高頻範圍
                (0.05, 0.8)    # 預設範圍
            ]
            
        # FFT參數
        fft_range = [3, 50]  # 對應於RR的頻率範圍
        filter_order = 4  # RR濾波器階數
        default_low, default_high = 0.05, 0.8  # RR默認參數
    
    best_snr = -1
    best_filtered = None
    best_params = candidates[-1]  # 預設使用最後一組參數(通常是最寬的頻帶)
    
    # 應用默認濾波器以確保至少有一個結果
    default_filtered = filter.butter_bandpass_filter(radar_data, default_low, default_high, sampling_rate, filter_order)
    
    # 確保有足夠的數據
    if len(default_filtered) >= predict_sec * sampling_rate:
        window_data = default_filtered[-predict_sec * sampling_rate:]
        
        # 標準化處理
        if is_pr:
            best_filtered = signal_process.z_score(window_data)
        else:
            best_filtered = signal_process.normalization_RR3(window_data)
            # 對於RR，確保使用原始濾波數據作為備份
            best_filtered = window_data
    else:
        # 如果數據不足，創建一個零數組作為替代
        best_filtered = np.zeros(predict_sec * sampling_rate)
    
    # 確保best_filtered不是None
    if best_filtered is None:
        best_filtered = np.zeros(predict_sec * sampling_rate)
    
    # 測試每一組參數
    for low_cut, high_cut in candidates:
        try:
            # 添加安全檢查 (新增)
            if low_cut <= 0:
                low_cut = 0.01
            if high_cut <= low_cut:
                high_cut = low_cut + 0.1
                
            # 應用濾波器
            filtered = filter.butter_bandpass_filter(radar_data, low_cut, high_cut, sampling_rate, filter_order)
            
            # 提取預測窗口數據
            if len(filtered) >= predict_sec * sampling_rate:
                window_data = filtered[-predict_sec * sampling_rate:]
                
                # 標準化處理
                if is_pr:
                    normalized = signal_process.z_score(window_data)
                else:
                    normalized = signal_process.normalization_RR3(window_data)
                    # 對於RR，確保使用原始濾波數據作為備份
                    normalized = window_data
                
                # 準備FFT
                data_for_fft = list(normalized).copy()
                # 補零到1024點以提高頻率分辨率
                for i in range(1024 - len(data_for_fft)):
                    data_for_fft.append(0)
                
                # 計算FFT
                fft_result = np.fft.fft(data_for_fft)
                fft_abs = abs(fft_result)
                
                # 計算SNR
                if is_pr:
                    snr = signal_process.SNR_PR_fft(fft_abs, fft_range)
                else:
                    snr = signal_process.SNR_RR_fft(fft_abs, fft_range, 1)
                
                # 更新最佳結果
                if snr > best_snr:
                    best_snr = snr
                    best_filtered = normalized
                    best_params = (low_cut, high_cut)
            else:
                # 數據不足，跳過這次分析
                continue
        except Exception as e:
            print(f"Error in filter parameter testing: {str(e)}")
            continue
    
    # 確保返回的值不是None
    if best_filtered is None:
        if is_pr:
            best_filtered = signal_process.z_score(default_filtered[-predict_sec * sampling_rate:]) if len(default_filtered) >= predict_sec * sampling_rate else np.zeros(predict_sec * sampling_rate)
        else:
            best_filtered = default_filtered[-predict_sec * sampling_rate:] if len(default_filtered) >= predict_sec * sampling_rate else np.zeros(predict_sec * sampling_rate)
    
    # 如果SNR仍為初始值，設置為低值而不是-1
    if best_snr == -1:
        best_snr = 0.1
    
    return best_filtered, best_params, best_snr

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

def read_radar_data(radar_path):
    radar_data_csv=pd.read_csv(radar_path,header=None)
    # print(len(radar_data_csv)/512/20)
    line1=[]
    line2=[]
    line3=[]
    start_time=time.time()
    line1_np=np.reshape(radar_data_csv[1], (4800, 512))
    line2_np=np.reshape(radar_data_csv[2], (4800, 512))
    line3_np=np.reshape(radar_data_csv[3], (4800, 512))
    return line1_np,line2_np,line3_np

def main(thermal_path, radar_path, polar_path, name, object_folder):
    # 讀取雷達數據
    radar_data_raw = read_radar_data(radar_path)
    polar_data = pd.read_csv(polar_path, header=None)[1]
    
    # 初始化相位提取器 - 與第一個程式碼一致使用sensitivity_threshold=0.0
    radar_extract_phase_0 = signal_process.radar_extract_phase(sensitivity_threshold=0.0)
    radar_extract_phase_1 = signal_process.radar_extract_phase(sensitivity_threshold=0.0)
    radar_extract_phase_2 = signal_process.radar_extract_phase(sensitivity_threshold=0.0)
    
    # 初始化數據容器
    radar_data_phase_0 = []
    radar_data_phase_1 = []
    radar_data_phase_2 = []
    radar_data_0 = []
    radar_data_1 = []
    radar_data_2 = []
    radar_data_phase_dis_nor_0_list = []
    radar_data_phase_dis_nor_1_list = []
    radar_data_phase_dis_nor_2_list = []
    
    # 初始化距離值
    distance_radar_0 = 90
    distance_radar_1 = 90
    distance_radar_2 = 90
    distance_radar = 90
    
    # 初始化動態濾波器相關參數
    previous_PR_bpm = 70  # 初始假設心率值
    previous_RR_bpm = 15  # 初始假設呼吸率值
    PR_SNR_0 = 0.1
    PR_SNR_1 = 0.1
    PR_SNR_2 = 0.1
    
    # 區分FFT和P2P的濾波器參數
    PR_low_cut_fft = 1.0
    PR_high_cut_fft = 2.5
    PR_low_cut_p2p = 1.0
    PR_high_cut_p2p = 2.5
    
    # 控制參數
    use_dynamic_filter = True  # 控制是否使用動態濾波器
    predict_sec = 10  # 預測窗口長度
    
    # 處理雷達數據
    for i in range(len(radar_data_raw[0])):
        # 添加雷達數據
        radar_data_0.append(radar_data_raw[0][i])
        radar_data_1.append(radar_data_raw[1][i])
        radar_data_2.append(radar_data_raw[2][i])
        
        # 保持窗口大小
        if len(radar_data_0) > 20:
            del radar_data_0[0]
            del radar_data_1[0]
            del radar_data_2[0]
        
        # 每20個樣本更新一次距離估計
        if i % 20 == 0 and i > 0:
            # 更新各通道距離估計
            distance_radar_0 = radar_extract_phase_0.max_loc * 3.75
            distance_radar_1 = radar_extract_phase_1.max_loc * 3.75
            distance_radar_2 = radar_extract_phase_2.max_loc * 3.75
            
            # 使用較好的距離確定方法
            final_distance = determine_best_distance(distance_radar_0, distance_radar_1, distance_radar_2, threshold=7)
            
            # 更新所有距離變數
            distance_radar_0 = final_distance
            distance_radar_1 = final_distance
            distance_radar_2 = final_distance
            distance_radar = final_distance
            
        try:
            # 使用估算的距離更新相位數據
            radar_data_phase_0 = radar_extract_phase_0.update(radar_data_0, distance_radar)
            radar_data_phase_1 = radar_extract_phase_1.update(radar_data_1, distance_radar)
            radar_data_phase_2 = radar_extract_phase_2.update(radar_data_2, distance_radar)
        except:
            print('error')
            pass
            
        # 處理足夠長度的相位數據
        if len(radar_data_phase_0) >= predict_sec*20+1:
            if i % 20 == 3:  # 每20個樣本處理一次
                if use_dynamic_filter:
                    # 新增：區分FFT和P2P處理路徑
                    # 1. FFT 路徑 - 使用固定較寬頻帶
                    radar_data_phase_fil_fft_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                    radar_data_phase_fil_fft_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                    radar_data_phase_fil_fft_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                    
                    radar_data_phase_dis_fft_0 = signal_process.z_score(radar_data_phase_fil_fft_0[-predict_sec*20:])
                    radar_data_phase_dis_fft_1 = signal_process.z_score(radar_data_phase_fil_fft_1[-predict_sec*20:])
                    radar_data_phase_dis_fft_2 = signal_process.z_score(radar_data_phase_fil_fft_2[-predict_sec*20:])
                    
                    # 2. P2P 路徑 - 使用動態窄頻帶
                    # 計算平均SNR
                    avg_snr = max(0.1, (PR_SNR_0 + PR_SNR_1 + PR_SNR_2) / 3.0)
                    
                    # 當SNR較低時嘗試使用動態濾波器的多頻帶掃描
                    if avg_snr < 0.3:
                        try:
                            # 使用多頻帶掃描找出最佳參數
                            best_filtered_0, best_params_0, best_snr_0 = find_best_filter_params(
                                radar_data_phase_0, previous_PR_bpm, 20, predict_sec, is_pr=True, is_fft=False)
                            best_filtered_1, best_params_1, best_snr_1 = find_best_filter_params(
                                radar_data_phase_1, previous_PR_bpm, 20, predict_sec, is_pr=True, is_fft=False)
                            best_filtered_2, best_params_2, best_snr_2 = find_best_filter_params(
                                radar_data_phase_2, previous_PR_bpm, 20, predict_sec, is_pr=True, is_fft=False)
                            
                            # 更新SNR值
                            PR_SNR_0 = max(0.1, best_snr_0)
                            PR_SNR_1 = max(0.1, best_snr_1)
                            PR_SNR_2 = max(0.1, best_snr_2)
                            
                            # 使用最佳通道的參數作為P2P參數
                            best_channel_idx = np.argmax([best_snr_0, best_snr_1, best_snr_2])
                            if best_channel_idx == 0:
                                PR_low_cut_p2p, PR_high_cut_p2p = best_params_0
                                radar_data_phase_dis_p2p_0 = best_filtered_0
                                radar_data_phase_dis_p2p_1 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)[-predict_sec*20:])
                                radar_data_phase_dis_p2p_2 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)[-predict_sec*20:])
                            elif best_channel_idx == 1:
                                PR_low_cut_p2p, PR_high_cut_p2p = best_params_1
                                radar_data_phase_dis_p2p_0 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)[-predict_sec*20:])
                                radar_data_phase_dis_p2p_1 = best_filtered_1
                                radar_data_phase_dis_p2p_2 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)[-predict_sec*20:])
                            else:
                                PR_low_cut_p2p, PR_high_cut_p2p = best_params_2
                                radar_data_phase_dis_p2p_0 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)[-predict_sec*20:])
                                radar_data_phase_dis_p2p_1 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)[-predict_sec*20:])
                                radar_data_phase_dis_p2p_2 = best_filtered_2
                                
                            # 安全檢查
                            if PR_low_cut_p2p <= 0:
                                PR_low_cut_p2p = 0.01
                            if PR_high_cut_p2p <= PR_low_cut_p2p:
                                PR_high_cut_p2p = PR_low_cut_p2p + 0.1
                        except Exception as e:
                            print(f"Error in dynamic filter selection: {str(e)}")
                            # 如果出錯則使用動態頻率範圍
                            PR_low_cut_p2p, PR_high_cut_p2p = calculate_dynamic_filter_params(previous_PR_bpm, avg_snr, is_pr=True, is_fft=False)
                            radar_data_phase_fil_p2p_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                            radar_data_phase_fil_p2p_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                            radar_data_phase_fil_p2p_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                            
                            radar_data_phase_dis_p2p_0 = signal_process.z_score(radar_data_phase_fil_p2p_0[-predict_sec*20:])
                            radar_data_phase_dis_p2p_1 = signal_process.z_score(radar_data_phase_fil_p2p_1[-predict_sec*20:])
                            radar_data_phase_dis_p2p_2 = signal_process.z_score(radar_data_phase_fil_p2p_2[-predict_sec*20:])
                    else:
                        # 使用簡單的動態頻率範圍
                        PR_low_cut_p2p, PR_high_cut_p2p = calculate_dynamic_filter_params(previous_PR_bpm, avg_snr, is_pr=True, is_fft=False)
                        radar_data_phase_fil_p2p_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                        radar_data_phase_fil_p2p_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                        radar_data_phase_fil_p2p_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                        
                        radar_data_phase_dis_p2p_0 = signal_process.z_score(radar_data_phase_fil_p2p_0[-predict_sec*20:])
                        radar_data_phase_dis_p2p_1 = signal_process.z_score(radar_data_phase_fil_p2p_1[-predict_sec*20:])
                        radar_data_phase_dis_p2p_2 = signal_process.z_score(radar_data_phase_fil_p2p_2[-predict_sec*20:])
                    
                    # 使用P2P結果作為主要輸出
                    radar_data_phase_dis_nor_0 = radar_data_phase_dis_p2p_0
                    radar_data_phase_dis_nor_1 = radar_data_phase_dis_p2p_1
                    radar_data_phase_dis_nor_2 = radar_data_phase_dis_p2p_2
                        
                    # 計算FFT用於SNR評估和心率估算
                    data_for_fft_0 = list(radar_data_phase_dis_fft_0).copy()
                    data_for_fft_1 = list(radar_data_phase_dis_fft_1).copy()
                    data_for_fft_2 = list(radar_data_phase_dis_fft_2).copy()
                    
                    for j in range(1024 - len(radar_data_phase_dis_fft_0)):
                        data_for_fft_0.append(0)
                        data_for_fft_1.append(0)
                        data_for_fft_2.append(0)
                        
                    # 計算FFT
                    freq = np.linspace(0.0, 20*1.0/(2.0), 512)
                    fft_0 = np.fft.fft(data_for_fft_0)
                    fft_1 = np.fft.fft(data_for_fft_1)
                    fft_2 = np.fft.fft(data_for_fft_2)
                    
                    # 計算SNR (使用FFT信號)
                    PR_SNR_0 = max(0.1, signal_process.SNR_PR_fft(abs(fft_0), [30, 256]))
                    PR_SNR_1 = max(0.1, signal_process.SNR_PR_fft(abs(fft_1), [30, 256]))
                    PR_SNR_2 = max(0.1, signal_process.SNR_PR_fft(abs(fft_2), [30, 256]))
                    
                    # 更新心率估算 - 用於下一次濾波器參數計算
                    try:
                        # 使用FFT找出主頻
                        hr_idx_0 = np.argmax(abs(fft_0)[30:256]) + 30
                        hr_idx_1 = np.argmax(abs(fft_1)[30:256]) + 30
                        hr_idx_2 = np.argmax(abs(fft_2)[30:256]) + 30
                        
                        # 計算對應的心率
                        hr_0 = freq[hr_idx_0] * 60
                        hr_1 = freq[hr_idx_1] * 60
                        hr_2 = freq[hr_idx_2] * 60
                        
                        # 簡單檢查心率是否在合理範圍內
                        valid_hrs = []
                        valid_snrs = []
                        
                        if 40 <= hr_0 <= 180:
                            valid_hrs.append(hr_0)
                            valid_snrs.append(PR_SNR_0)
                        if 40 <= hr_1 <= 180:
                            valid_hrs.append(hr_1)
                            valid_snrs.append(PR_SNR_1)
                        if 40 <= hr_2 <= 180:
                            valid_hrs.append(hr_2)
                            valid_snrs.append(PR_SNR_2)
                            
                        if valid_hrs:
                            # 使用SNR加權計算
                            total_snr = sum(valid_snrs)
                            if total_snr > 0:
                                previous_PR_bpm = sum(hr * snr for hr, snr in zip(valid_hrs, valid_snrs)) / total_snr
                            else:
                                previous_PR_bpm = sum(valid_hrs) / len(valid_hrs)
                    except Exception as e:
                        print(f"Error estimating heart rate: {str(e)}")
                        # 保持上一次的值
                else:
                    # 使用固定參數濾波器（原始邏輯）
                    # 但仍然區分FFT和P2P路徑以保持一致性
                    PR_low_cut_fft = 1.0
                    PR_high_cut_fft = 2.5
                    PR_low_cut_p2p = 1.0
                    PR_high_cut_p2p = 2.5
                    
                    # FFT路徑
                    radar_data_phase_fil_fft_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                    radar_data_phase_fil_fft_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                    radar_data_phase_fil_fft_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                    
                    # P2P路徑（使用相同的參數）
                    radar_data_phase_fil_p2p_0 = radar_data_phase_fil_fft_0
                    radar_data_phase_fil_p2p_1 = radar_data_phase_fil_fft_1
                    radar_data_phase_fil_p2p_2 = radar_data_phase_fil_fft_2
                    
                    # 標準化
                    radar_data_phase_dis_nor_0 = signal_process.z_score(radar_data_phase_fil_p2p_0[-predict_sec*20:])
                    radar_data_phase_dis_nor_1 = signal_process.z_score(radar_data_phase_fil_p2p_1[-predict_sec*20:])
                    radar_data_phase_dis_nor_2 = signal_process.z_score(radar_data_phase_fil_p2p_2[-predict_sec*20:])
                    
                # 將標準化後的數據添加到列表中（永遠使用P2P路徑結果）
                radar_data_phase_dis_nor_0_list.append(radar_data_phase_dis_nor_0)
                radar_data_phase_dis_nor_1_list.append(radar_data_phase_dis_nor_1)
                radar_data_phase_dis_nor_2_list.append(radar_data_phase_dis_nor_2)
                
    # 保存處理後的數據
    for i in range(len(radar_data_phase_dis_nor_0_list)):
        data = list(zip_longest(
            radar_data_phase_dis_nor_0_list[i],
            radar_data_phase_dis_nor_1_list[i],
            radar_data_phase_dis_nor_2_list[i],
            [list(polar_data)[10+i]],
            fillvalue=None
        ))
        df = pd.DataFrame(data)
        
        # 寫入CSV文件
        df.to_csv(f'./deeplearning/dataset_10s/{object_folder}/{name}_{i}.csv', index=False, header=False)
    
    pass

if __name__ == '__main__':
    # path_folder = 'D:/WEI_ALL_RADAR_DATA/'
    # path_folder='D:/wc_radar_dataset/'
    path_folder='D:/陳威論文資料集/wc_radar_dataset/'
    # path_folder='D:/wc_radar_dataset_run/'
    # path_folder='D:/wc_radar_dataset_run2/'

    # path_folder = 'D:/0401/'
    folder_list = os.listdir(path_folder)
    folder_list_filter = []
    start_time = time.time()
    ready_queue = Queue()
    runing_queue = Queue()
    
    # 參數設定
    use_dynamic_filter = True  # 控制是否使用動態濾波器
    
    # 從JSON加載數據集分割
    # with open('./new_dataset_split.json', "r") as f:
    # with open('./0401.json', "r") as f:
    with open('./dataset_split_thesis_wc.json', "r") as f:

        json_split = json.load(f)
        
    # 處理訓練集
    object_folder = 'train_4'
    shutil.rmtree(f'./deeplearning/dataset_10s/{object_folder}')
    os.mkdir(f'./deeplearning/dataset_10s/{object_folder}')
    folder_list_filter = json_split[object_folder]
    
    for name in folder_list_filter:
        print(name)
        # 仍然找到相關文件，但不再使用thermal_list
        polar_list = glob.glob(os.path.join(path_folder+name, "*polar*"))
        radar_list = glob.glob(os.path.join(path_folder+name, "*radar*"))
        
        # 為了維持參數兼容性，傳遞空字符串作為thermal_path
        a = Process(target=main, args=("", radar_list[0], polar_list[0], name, object_folder,))
        ready_queue.put(a)
    
    # 處理驗證集
    object_folder = 'val_4'
    shutil.rmtree(f'./deeplearning/dataset_10s/{object_folder}')
    os.mkdir(f'./deeplearning/dataset_10s/{object_folder}')
    folder_list_filter = json_split[object_folder]
    print(folder_list_filter)
    
    for name in folder_list_filter:
        print(name)
        polar_list = glob.glob(os.path.join(path_folder+name, "*polar*"))
        radar_list = glob.glob(os.path.join(path_folder+name, "*radar*"))
        a = Process(target=main, args=("", radar_list[0], polar_list[0], name, object_folder,))
        ready_queue.put(a)
    
    # 處理運行集
    # object_folder = 'run_444'
    # shutil.rmtree(f'./deeplearning/dataset_10s/{object_folder}')
    # os.mkdir(f'./deeplearning/dataset_10s/{object_folder}')
    # folder_list_filter = json_split[object_folder]
    # print(folder_list_filter)
    
    # for name in folder_list_filter:
    #     print(name)
    #     polar_list = glob.glob(os.path.join(path_folder+name, "*polar*"))
    #     radar_list = glob.glob(os.path.join(path_folder+name, "*radar*"))
    #     a = Process(target=main, args=("", radar_list[0], polar_list[0], name, object_folder,))
    #     ready_queue.put(a)
    
    # 多進程控制邏輯保持不變
    for limit in range(6):
        if ready_queue.qsize() > 0:
            process_run = ready_queue.get()
            process_run.start()
            runing_queue.put(process_run)
            
    while ready_queue.qsize() > 0:
        waiting_process = runing_queue.get()
        waiting_process.join()
        process_run = ready_queue.get()
        process_run.start()
        runing_queue.put(process_run)
        
    while runing_queue.qsize() > 0:
        waiting_process = runing_queue.get()
        waiting_process.join()
        
    print(f'total proccess time={time.time()-start_time}')