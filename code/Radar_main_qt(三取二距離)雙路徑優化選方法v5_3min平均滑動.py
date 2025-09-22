import compare
import json
import csv
import signal_process
import filter
import numpy as np
from scipy import signal
from scipy.fft import fftshift
import os
import glob
import matplotlib.pyplot as plt
import matplotlib
# from multiprocessing import Process
from multiprocessing import Process, Manager,Queue, Array
from queue import Queue as normal_Queue
import pandas as pd
matplotlib.rc("font", family='Microsoft YaHei')
import read_csv
import time
import psutil
import torch.nn as nn
import torch
import sys
import cv2
import radar_ui_  # 修改為使用新的radar_ui_
import radar_ui_v2  # 修改為使用新的radar_ui_
from PyQt5 import QtWidgets
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from PyQt5 import QtCore
import struct
import serial
if sys.platform.startswith('win'):
    system_platform='win'
elif sys.platform.startswith('linux') or sys.platform.startswith('cygwin'):
    system_platform='ubuntu'
    from uvcAcquisition import *
    from uvctypes import *
else:
    raise EnvironmentError('Unsupported platform')

sys.path.append('./deeplearning/')
# pyuic5 -x radar_ui.ui -o radar_ui_.py 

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
                    (0.8, min(3.0, center + 0.7))              # 預設範圍，但上限受心率影響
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
                (0.05, 0.8)                                # 預設寬頻帶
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

def key_pressed(key, x, y):
    key = key.decode()
    print(key)
    if key == 'q':
        sys.exit()
        
def read_radar_data(radar_path):
    radar_data_csv=pd.read_csv(radar_path,header=None)
    print(len(radar_data_csv)/512/20)
    line1=[]
    line2=[]
    line3=[]
    start_time=time.time()
    line1_np=np.reshape(radar_data_csv[1], (3600, 512))
    line2_np=np.reshape(radar_data_csv[2], (3600, 512))
    line3_np=np.reshape(radar_data_csv[3], (3600, 512))
    return line1_np,line2_np,line3_np

# 修改offline_init函數，增加FFT和P2P雙路徑參數
def offline_init(radar_path, sub_name, model_affects_filter=False):
    # 加入讀取polar數據
    polar_path = os.path.join(os.path.dirname(radar_path), '*BESTpolar*.csv')
    polar_file = glob.glob(polar_path)[0]  # 獲取polar檔案路徑
    polar_data = pd.read_csv(polar_file, header=None)[1]  # 讀取polar心率數據，取第2欄
    if psutil.users()[0].name=='Best':
        result_path = f'./result_lab_pc(三取二距離)雙路徑優化選方法/'+sub_name+'/'
    else:
        result_path = f'./new_result_personal_pc(三取二距離)雙路徑優化選方法/'+sub_name+'/'
    if not os.path.isdir(result_path):
        os.makedirs(result_path)
    spectrogram_result = open(result_path+sub_name+'_spectrogram_result.csv', 'w', newline='')
    spectrogram_result_writer = csv.writer(spectrogram_result)
    spectrogram_result_writer.writerow(['frame', 'frequency', 'PR_magnitude_ch0', 'PR_magnitude_ch1', 'PR_magnitude_ch2'])
    
    # 修改CSV標頭，增加FFT和P2P分開的濾波器參數
    fp_result = open(result_path+sub_name+'_predict_result(三取二距離)雙路徑優化選方法.csv', 'w', newline='')
    fp_result_writer = csv.writer(fp_result)
    header_row = ['radar_frame','PR','RR','RR_kal','PR_fft_0','PR_fft_1','PR_fft_2','PR_fft_avg',
                  'PR_p2p_0','PR_p2p_1','PR_p2p_2','PR_p2p_avg','RR1','RR2','RR3',
                  'distance_radar_0','distance_radar_1','distance_radar_2','distance_radar_avg','polar',
                  'PR_low_cut_fft','PR_high_cut_fft','PR_low_cut_p2p','PR_high_cut_p2p',
                  'RR_low_cut','RR_high_cut','model_affects_filter',
                  'select_PR','select_channel','best_PR','best_channel','max_p2p_diff','best_pr_reason']
    fp_result_writer.writerow(header_row)
    
    radar_data_csv=read_radar_data(radar_path)
    return radar_data_csv, fp_result_writer, spectrogram_result_writer, polar_data

class myMainWindow(QMainWindow, radar_ui_v2.Ui_thermal_radar):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.setWindowFlags(Qt.FramelessWindowHint )
        self.pushButton_close.clicked.connect(self.close_event_self)
        # self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.close_flag=0
        self.show()
    def close_event_self(self):
        self.close_flag=1
        os._exit(0)
        self.close()
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            # 保存鼠标按下时的位置
            self.drag_position = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if event.buttons() == Qt.LeftButton:
            # 移动窗口
            if self.drag_position is not None:
                self.move(event.globalPos() - self.drag_position)
                event.accept()
                
def display_qt(app, window, cnt, thermal_image,
               graph_radar_pr_1, label_pr_1, label_pr_1_fft, label_pr_snr_1,
               graph_radar_pr_2, label_pr_2, label_pr_2_fft, label_pr_snr_2,
               graph_radar_pr_3, label_pr_3, label_pr_3_fft, label_pr_snr_3,
               graph_radar_rr_1, label_rr_1, label_rr_snr_1,
               graph_radar_rr_2, label_rr_2, label_rr_snr_2,
               graph_radar_rr_3, label_rr_3, label_rr_snr_3,
               graph_radar_rr_4, label_rr_4, label_rr_snr_4,
               label_bt_total, label_rr_total, label_distance_list, label_pr_model,
               label_pr_select=None,  # Add the new parameter with default None
               pr_peaks_1=None, pr_peaks_2=None, pr_peaks_3=None,
               rr_peaks_1=None, rr_peaks_2=None, rr_peaks_3=None, rr_peaks_4=None,
               pr_filter_params=None, rr_filter_params=None, 
               pr_fft_filter_params=None, pr_p2p_filter_params=None):  # 新增分離的濾波器參數顯示
    window.label_pr_model.setText(f'{cnt}')
    timer_sec=cnt/20

    # 顯示PR和RR曲線
    window.graph_radar_pr_1.clear()
    window.graph_radar_pr_2.clear()
    window.graph_radar_pr_3.clear()
    window.graph_radar_pr_1.plot([i/20 for i in range(len(graph_radar_pr_1))],graph_radar_pr_1)
    window.graph_radar_pr_2.plot([i/20 for i in range(len(graph_radar_pr_2))],graph_radar_pr_2)
    window.graph_radar_pr_3.plot([i/20 for i in range(len(graph_radar_pr_3))],graph_radar_pr_3)
    
    # 標記PR1峰值點
    if pr_peaks_1 is not None and len(pr_peaks_1) > 0:
        x_vals = [i/20 for i in pr_peaks_1 if i < len(graph_radar_pr_1)]
        y_vals = [graph_radar_pr_1[i] for i in pr_peaks_1 if i < len(graph_radar_pr_1)]
        if x_vals:  # 確保有點可以繪製
            window.graph_radar_pr_1.plot(x_vals, y_vals, pen=None, symbol='o', symbolSize=4, symbolBrush=(255,0,0))
    
    # 標記PR2峰值點
    if pr_peaks_2 is not None and len(pr_peaks_2) > 0:
        x_vals = [i/20 for i in pr_peaks_2 if i < len(graph_radar_pr_2)]
        y_vals = [graph_radar_pr_2[i] for i in pr_peaks_2 if i < len(graph_radar_pr_2)]
        if x_vals:
            window.graph_radar_pr_2.plot(x_vals, y_vals, pen=None, symbol='o', symbolSize=4, symbolBrush=(255,0,0))
    
    # 標記PR3峰值點
    if pr_peaks_3 is not None and len(pr_peaks_3) > 0:
        x_vals = [i/20 for i in pr_peaks_3 if i < len(graph_radar_pr_3)]
        y_vals = [graph_radar_pr_3[i] for i in pr_peaks_3 if i < len(graph_radar_pr_3)]
        if x_vals:
            window.graph_radar_pr_3.plot(x_vals, y_vals, pen=None, symbol='o', symbolSize=4, symbolBrush=(255,0,0))
            
    # 顯示峰值和FFT心率結果
    window.label_pr_1.setText(f'{label_pr_1:.1f}BPM')
    window.label_pr_2.setText(f'{label_pr_2:.1f}BPM')
    window.label_pr_3.setText(f'{label_pr_3:.1f}BPM')
    
    
    window.label_pr_1_fft.setText(f'{label_pr_1_fft:.1f}BPM')
    window.label_pr_2_fft.setText(f'{label_pr_2_fft:.1f}BPM')
    window.label_pr_3_fft.setText(f'{label_pr_3_fft:.1f}BPM')


    # 添加PR SNR顯示
    window.label_pr_snr_1.setText(f'{label_pr_snr_1:.1f}')
    window.label_pr_snr_2.setText(f'{label_pr_snr_2:.1f}')
    window.label_pr_snr_3.setText(f'{label_pr_snr_3:.1f}')

    # Add this near where other labels are updated
    if label_pr_select is not None:
        window.label_pr_select.setText(f'Final__PR:{label_pr_select[0]:.1f}BPM  ({label_pr_select[1]})')
    
    # 新增: 顯示雙路徑濾波器參數
    if pr_fft_filter_params and pr_p2p_filter_params:
        window.label_pr_model.setText(f'Model_PR:{label_pr_model:.1f}BPM \n(FFT:{pr_fft_filter_params[0]:.1f}-{pr_fft_filter_params[1]:.1f}Hz ,P2P:{pr_p2p_filter_params[0]:.1f}-{pr_p2p_filter_params[1]:.1f}Hz)')
        window.label_pr_model.setText(f'Model_PR:{label_pr_model:.1f}BPM \n(FFT:1.0-2.5Hz ,P2P:{pr_p2p_filter_params[0]:.1f}-{pr_p2p_filter_params[1]:.1f}Hz)')

    # 更新RR相關圖表和標籤
    window.graph_radar_rr_1.clear()
    window.graph_radar_rr_2.clear()
    window.graph_radar_rr_3.clear()
    window.graph_radar_rr_1.plot([i/20 for i in range(len(graph_radar_rr_1))],graph_radar_rr_1)
    window.graph_radar_rr_2.plot([i/20 for i in range(len(graph_radar_rr_2))],graph_radar_rr_2)
    window.graph_radar_rr_3.plot([i/20 for i in range(len(graph_radar_rr_3))],graph_radar_rr_3)
    
    # # 標記RR1峰值點
    # if rr_peaks_1 is not None and len(rr_peaks_1) > 0:
    #     x_vals = [i/20 for i in rr_peaks_1 if i < len(graph_radar_rr_1)]
    #     y_vals = [graph_radar_rr_1[i] for i in rr_peaks_1 if i < len(graph_radar_rr_1)]
    #     if x_vals:
    #         window.graph_radar_rr_1.plot(x_vals, y_vals, pen=None, symbol='o', symbolSize=4, symbolBrush=(255,0,0))
    
    # # 標記RR2峰值點
    # if rr_peaks_2 is not None and len(rr_peaks_2) > 0:
    #     x_vals = [i/20 for i in rr_peaks_2 if i < len(graph_radar_rr_2)]
    #     y_vals = [graph_radar_rr_2[i] for i in rr_peaks_2 if i < len(graph_radar_rr_2)]
    #     if x_vals:
    #         window.graph_radar_rr_2.plot(x_vals, y_vals, pen=None, symbol='o', symbolSize=4, symbolBrush=(255,0,0))
    
    # # 標記RR3峰值點
    # if rr_peaks_3 is not None and len(rr_peaks_3) > 0:
    #     x_vals = [i/20 for i in rr_peaks_3 if i < len(graph_radar_rr_3)]
    #     y_vals = [graph_radar_rr_3[i] for i in rr_peaks_3 if i < len(graph_radar_rr_3)]
    #     if x_vals:
    #         window.graph_radar_rr_3.plot(x_vals, y_vals, pen=None, symbol='o', symbolSize=4, symbolBrush=(255,0,0))
    
    window.label_rr_1.setText(f'{label_rr_1:.1f}BPM')
    window.label_rr_2.setText(f'{label_rr_2:.1f}BPM')
    window.label_rr_3.setText(f'{label_rr_3:.1f}BPM')

    window.label_rr_snr_1.setText(f'{label_rr_snr_1:.1f}')
    window.label_rr_snr_2.setText(f'{label_rr_snr_2:.1f}')
    window.label_rr_snr_3.setText(f'{label_rr_snr_3:.1f}')
    
    # 新增: 顯示RR濾波器參數
    if rr_filter_params:
        # window.label_rr_total.setText(f'RR:{label_rr_total:.1f}BPM (F:{rr_filter_params[0]:.2f}-{rr_filter_params[1]:.2f}Hz)')
        window.label_rr_total.setText(f'RR:{label_rr_total:.1f}BPM ')
    else:
        window.label_rr_total.setText(f'RR:{label_rr_total:.1f}BPM')

    # 顯示平均距離
    window.label_distance_1.setText(f'Distance:{label_distance_list[3]:.1f}CM')
    window.label_timer.setText(f'Timer:{timer_sec:.0f}sec')

    app.processEvents()
    pass
    
def main(mode='realtime', radar_path='', thermal_path='', sub_name='', display=0, Q=0.1, R=1, dynamic_filter=True, model_affects_filter=False):
    exitflag = False
    display = 1

    # 初始化選取的PR變數，避免未定義錯誤
    closest_pr = 70  # 預設值
    closest_channel = "PR"  # 預設值
    best_pr = 70  # 預設值
    best_channel = "PR"  # 預設值

    if(mode=='offline'):
        
        radar_data_csv, fp_result_writer, spectrogram_result_writer, polar_data = offline_init(
            radar_path, sub_name, model_affects_filter)
        radar_data_raw = radar_data_csv  # select channel
        if display:
            app = QtWidgets.QApplication(sys.argv)
            window = myMainWindow()
            app.processEvents()
            pass
    else:
        t = time.strftime('%Y-%m-%d %H_%M_%S', time.localtime(time.time()))
        if not os.path.isdir(f'./{sub_name}_realtime_result'):
            os.makedirs(f'./{sub_name}_realtime_result')
        spectrogram_result = open(f'./{sub_name}_realtime_spectrogram_result_{t}.csv', 'w', newline='')
        spectrogram_result_writer = csv.writer(spectrogram_result)
        fp_result = open(f'./{sub_name}_realtime_predict_result_{t}.csv', 'w', newline='')
        fp_result_writer = csv.writer(fp_result)
        fp_result_writer.writerow(['radar_frame','PR','RR','RR_kal','PR_fft_0','PR_fft_1','PR_fft_2','PR_fft_avg',
                                   'PR_p2p_0','PR_p2p_1','PR_p2p_2','PR_p2p_avg','RR1','RR2','RR3',
                                   'distance_radar_0','distance_radar_1','distance_radar_2','distance_radar_avg',
                                   'PR_low_cut_fft','PR_high_cut_fft','PR_low_cut_p2p','PR_high_cut_p2p',
                                   'RR_low_cut','RR_high_cut','model_affects_filter','select_PR','select_channel'])  # 修改CSV欄位
        app = QtWidgets.QApplication(sys.argv)
        window = myMainWindow()
        app.processEvents()
        radar_raw_data_queue = Queue()
        radar_flag = Array('d', 5)
        radar_work = Process(target=radar, args=(radar_raw_data_queue, radar_flag,))
        radar_work.start()
        print('realtime mode')
    system_mode = 0

    while(exitflag == 0):
        if display:
            exitflag = window.close_flag
        if(system_mode == 0):  # initial mode
            predict_sec = 10 
            radar_cnt = 0
            # radar data
            radar_data_phase_0 = []
            radar_data_phase_1 = []
            radar_data_phase_2 = []
            radar_data_0 = []
            radar_data_1 = []
            radar_data_2 = []
            radar_data_phase_dis_fil_PR_0 = []
            radar_data_phase_dis_fil_PR_1 = []
            radar_data_phase_dis_fil_PR_2 = []
            radar_data_phase_dis_fil_RR_0 = []
            radar_data_phase_dis_fil_RR_1 = []
            radar_data_phase_dis_fil_RR_2 = []

            # 新增：分離的FFT和P2P信號處理路徑
            radar_data_phase_dis_fil_PR_fft_0 = []
            radar_data_phase_dis_fil_PR_fft_1 = []
            radar_data_phase_dis_fil_PR_fft_2 = []
            radar_data_phase_dis_fil_PR_p2p_0 = []
            radar_data_phase_dis_fil_PR_p2p_1 = []
            radar_data_phase_dis_fil_PR_p2p_2 = []

            PR_bpm_fft_0_kal = 0
            PR_bpm_fft_1_kal = 0
            PR_bpm_fft_2_kal = 0
            PR_bpm_p2p_0_kal = 0
            PR_bpm_p2p_1_kal = 0
            PR_bpm_p2p_2_kal = 0
            PR_bpm_p2p_0 = 0
            PR_bpm_p2p_1 = 0
            PR_bpm_p2p_2 = 0
            PR_bpm_fft_0 = 0
            PR_bpm_fft_1 = 0
            PR_bpm_fft_2 = 0
            pr_history = []  # 初始化突波檢測的歷史記錄
            rr_history = []  # 初始化突波檢測的歷史記錄

            RR_bpm_fft_0 = 0
            RR_bpm_fft_1 = 0
            RR_bpm_fft_2 = 0
            # PR
            bpm_filter = 0
            # RR3 (僅保留變數，但不會使用)
            RR3_result = 0
            RR3_signal = [0]
            RR3_signal_display = [0 for i in range(400)]
            # SNR - 信號雜訊比相關設定
            PR_SNR_0 = 0
            PR_SNR_1 = 0
            PR_SNR_2 = 0
            RR_SNR_0 = 0
            RR_SNR_1 = 0
            RR_SNR_2 = 0
            RR_SNR_3 = 0
            RR_result = 0
            RR_selection = 1
            SNR_threshold = 1.5
            
            # 新增: 分離的FFT和P2P濾波器參數
            previous_PR_bpm = 80  # 初始假設值
            previous_RR_bpm = 20  # 初始假設值
            PR_low_cut_fft = 1.0  # FFT專用
            PR_high_cut_fft = 2.5  # FFT專用
            PR_low_cut_p2p = 1.0  # P2P專用
            PR_high_cut_p2p =2.5  # P2P專用
            RR_low_cut = 0.05
            RR_high_cut = 1.0
            
            # 新增: 用於獨立於模型的參數追蹤
            independent_PR_bpm = 80  # 初始假設值
            independent_RR_bpm = 20  # 初始假設值
            
            # 使用固定距離作為初始值
            distance_radar_0 = 90
            distance_radar_1 = 90
            distance_radar_2 = 90
            distance_radar = 90

            freq = np.linspace(0.0, 20*1.0/(2.0), 512)
            freq_thermal = np.linspace(0.0, 8.7*1.0/(2.0), 512)
            radar_peak = signal_process.peak_detection()
            kalman_filter = filter.kalman(70, 70, Q, R)

            # FFT心率濾波器參數
            Q_fft = 1  # 您可以修改這個值
            R_fft = 3     # 您可以修改這個值

            # P2P心率濾波器參數  
            Q_p2p = 1   # 您可以修改這個值
            R_p2p = 3     # 您可以修改這個值

            kalman_filter_fft_0 = filter.kalman(70, 70, Q_fft, R_fft)
            kalman_filter_fft_1 = filter.kalman(70, 70, Q_fft, R_fft) 
            kalman_filter_fft_2 = filter.kalman(70, 70, Q_fft, R_fft)
            kalman_filter_p2p_0 = filter.kalman(70, 70, Q_p2p, R_p2p)
            kalman_filter_p2p_1 = filter.kalman(70, 70, Q_p2p, R_p2p)
            kalman_filter_p2p_2 = filter.kalman(70, 70, Q_p2p, R_p2p)
            final_hr_kalman = filter.kalman(70, 70, 5, 5)  # Q=0.1, R=1.0

            kalman_filter_rr = filter.kalman(10, 10, 1, 3)
            RR_result_kal = 0
            
            # 直接進入測量模式，不需要臉部檢測
            system_mode = 2
            
            radar_extract_phase_0 = signal_process.radar_extract_phase(sensitivity_threshold=0.0)
            radar_extract_phase_1 = signal_process.radar_extract_phase(sensitivity_threshold=0.0)
            radar_extract_phase_2 = signal_process.radar_extract_phase(sensitivity_threshold=0.0)
            output_tensor = [[0]]
            model = torch.load('./model/model_PR_model.pth', map_location=torch.device('cpu'))
            # model = torch.load('./model/model__PR_only_real_dataset.pth', map_location=torch.device('cpu'))
            # model = torch.load('./model/model__PR_only_simu_dataset.pth', map_location=torch.device('cpu'))
            model.eval()
        radar_cnt += 1
        if (mode == 'offline'):
            # playback_speed = 0.2  # 5倍速
            # time.sleep(0.05 * playback_speed)  # 相應延遲
            if radar_cnt >= 3600:
                break 
            radar_data_0.append(radar_data_raw[0][radar_cnt])
            radar_data_1.append(radar_data_raw[1][radar_cnt])
            radar_data_2.append(radar_data_raw[2][radar_cnt])
        else:
            while radar_raw_data_queue.qsize() < 1:
                time.sleep(0.001)
                pass
            radar_data_raw = radar_raw_data_queue.get()
            radar_data_0.append(radar_data_raw[0])
            radar_data_1.append(radar_data_raw[1])
            radar_data_2.append(radar_data_raw[2])
            
        if(system_mode == 2):  # trace mode (這裡不再需要臉部追蹤)
            # 建立一個灰色背景空白圖像用於顯示
            gray_three_channel = np.zeros((321, 491, 3), dtype=np.uint8)
            gray_three_channel.fill(50)  # 深灰色背景
            
            # 計算各通道距離並取平均
            distance_radar_0 = radar_extract_phase_0.max_loc * 3.75
            distance_radar_1 = radar_extract_phase_1.max_loc * 3.75
            distance_radar_2 = radar_extract_phase_2.max_loc * 3.75
            # 使用新的距離確定函數找出最合適的距離
            final_distance = determine_best_distance(distance_radar_0, distance_radar_1, distance_radar_2, threshold=7)
            
            # 將最終距離賦值給所有通道
            distance_radar_0 = final_distance
            distance_radar_1 = final_distance
            distance_radar_2 = final_distance
            distance_radar = final_distance
            # SNR 基於的選擇機制 - 只考慮雷達通道
            if RR_selection == 0:
                if RR_SNR_1 >= (RR_SNR_0*SNR_threshold):
                    RR_selection = 1
                if RR_SNR_2 >= (RR_SNR_0*SNR_threshold):
                    RR_selection = 2
            elif RR_selection == 1:
                if RR_SNR_0 >= (RR_SNR_1*SNR_threshold):
                    RR_selection = 0
                if RR_SNR_2 >= (RR_SNR_1*SNR_threshold):
                    RR_selection = 2
            elif RR_selection == 2:
                if RR_SNR_0 >= (RR_SNR_2*SNR_threshold):
                    RR_selection = 0
                if RR_SNR_1 >= (RR_SNR_2*SNR_threshold):
                    RR_selection = 1
                    
            if RR_selection == 0:
                RR_result = RR_bpm_fft_0
            elif RR_selection == 1:
                RR_result = RR_bpm_fft_1
            elif RR_selection == 2:
                RR_result = RR_bpm_fft_2

            # PR 處理 - 使用計算的平均距離
            radar_data_phase_0 = radar_extract_phase_0.update(radar_data_0, distance_radar)
            radar_data_phase_1 = radar_extract_phase_1.update(radar_data_1, distance_radar)
            radar_data_phase_2 = radar_extract_phase_2.update(radar_data_2, distance_radar)
            
            if radar_cnt > 5:
                if radar_cnt > 20:
                    del radar_data_0[0]
                    del radar_data_1[0]
                    del radar_data_2[0]
                if len(radar_data_phase_0) >= predict_sec*20+10:
                    if radar_cnt % 20 == 3:
                        # ===== 新的FFT處理路徑：使用較寬的固定頻帶 =====
                        # 1. 使用固定的較寬頻帶濾波器專門用於FFT處理
                        radar_data_phase_fil_fft_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                        radar_data_phase_fil_fft_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                        radar_data_phase_fil_fft_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_fft, PR_high_cut_fft, 20, 8)
                        
                        radar_data_phase_dis_fil_PR_fft_0 = signal_process.z_score(radar_data_phase_fil_fft_0[-predict_sec*20:])
                        radar_data_phase_dis_fil_PR_fft_1 = signal_process.z_score(radar_data_phase_fil_fft_1[-predict_sec*20:])
                        radar_data_phase_dis_fil_PR_fft_2 = signal_process.z_score(radar_data_phase_fil_fft_2[-predict_sec*20:])
                        
                        # ===== 新的P2P處理路徑：使用動態窄頻帶 =====
                        # 2. 對P2P處理使用動態頻帶濾波
                        if dynamic_filter:
                            # 計算平均SNR - 確保初始值不是負數
                            avg_snr = max(0.1, (PR_SNR_0 + PR_SNR_1 + PR_SNR_2) / 3.0)
                            
                            # 根據model_affects_filter選擇使用哪個心率值
                            if model_affects_filter:
                                # 使用模型預測的心率調整濾波器參數 (P2P專用)
                                PR_low_cut_p2p, PR_high_cut_p2p = calculate_dynamic_filter_params(previous_PR_bpm, avg_snr, is_pr=True, is_fft=False)
                            else:
                                # 使用獨立於模型的心率調整濾波器參數
                                PR_low_cut_p2p, PR_high_cut_p2p = calculate_dynamic_filter_params(independent_PR_bpm, avg_snr, is_pr=True, is_fft=False)
                            
                            # 安全檢查
                            if PR_low_cut_p2p <= 0:
                                PR_low_cut_p2p = 0.01
                            if PR_high_cut_p2p <= PR_low_cut_p2p:
                                PR_high_cut_p2p = PR_low_cut_p2p + 0.1
                                
                            # 如果SNR非常低，嘗試多頻帶掃描
                            if avg_snr < 0.3:  # SNR非常低時
                                try:
                                    # 根據model_affects_filter決定使用哪個心率值進行掃描
                                    reference_PR = previous_PR_bpm if model_affects_filter else independent_PR_bpm
                                    
                                    # 為P2P專門使用更窄頻帶的多頻帶掃描
                                    best_filtered_0, best_params_0, best_snr_0 = find_best_filter_params(
                                        radar_data_phase_0, reference_PR, 20, predict_sec, is_pr=True, is_fft=False)
                                    best_filtered_1, best_params_1, best_snr_1 = find_best_filter_params(
                                        radar_data_phase_1, reference_PR, 20, predict_sec, is_pr=True, is_fft=False)
                                    best_filtered_2, best_params_2, best_snr_2 = find_best_filter_params(
                                        radar_data_phase_2, reference_PR, 20, predict_sec, is_pr=True, is_fft=False)
                                    
                                    # 確保所有結果都不是None
                                    if best_filtered_0 is not None and best_filtered_1 is not None and best_filtered_2 is not None:
                                        # 使用找到的最佳參數
                                        radar_data_phase_dis_fil_PR_p2p_0 = best_filtered_0
                                        radar_data_phase_dis_fil_PR_p2p_1 = best_filtered_1
                                        radar_data_phase_dis_fil_PR_p2p_2 = best_filtered_2
                                        
                                        # 兼容原始代碼，仍然賦值到原有變量
                                        radar_data_phase_dis_fil_PR_0 = best_filtered_0
                                        radar_data_phase_dis_fil_PR_1 = best_filtered_1
                                        radar_data_phase_dis_fil_PR_2 = best_filtered_2
                                        
                                        # 更新SNR值
                                        PR_SNR_0 = max(0.1, best_snr_0)  # 確保不為負
                                        PR_SNR_1 = max(0.1, best_snr_1)
                                        PR_SNR_2 = max(0.1, best_snr_2)
                                        
                                        # 使用三個通道中最佳的參數作為共同參數 (僅用於P2P)
                                        best_channel_idx = np.argmax([best_snr_0, best_snr_1, best_snr_2])
                                        if best_channel_idx == 0:
                                            PR_low_cut_p2p, PR_high_cut_p2p = best_params_0
                                        elif best_channel_idx == 1:
                                            PR_low_cut_p2p, PR_high_cut_p2p = best_params_1
                                        else:
                                            PR_low_cut_p2p, PR_high_cut_p2p = best_params_2
                                            
                                        # 安全檢查
                                        if PR_low_cut_p2p <= 0:
                                            PR_low_cut_p2p = 0.01
                                        if PR_high_cut_p2p <= PR_low_cut_p2p:
                                            PR_high_cut_p2p = PR_low_cut_p2p + 0.1
                                    else:
                                        # 如果多頻帶掃描失敗，使用普通動態濾波器
                                        radar_data_phase_fil_p2p_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                        radar_data_phase_fil_p2p_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                        radar_data_phase_fil_p2p_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                        
                                        radar_data_phase_dis_fil_PR_p2p_0 = signal_process.z_score(radar_data_phase_fil_p2p_0[-predict_sec*20:])
                                        radar_data_phase_dis_fil_PR_p2p_1 = signal_process.z_score(radar_data_phase_fil_p2p_1[-predict_sec*20:])
                                        radar_data_phase_dis_fil_PR_p2p_2 = signal_process.z_score(radar_data_phase_fil_p2p_2[-predict_sec*20:])
                                        
                                        # 兼容原始代碼，仍然賦值到原有變量
                                        radar_data_phase_dis_fil_PR_0 = radar_data_phase_dis_fil_PR_p2p_0
                                        radar_data_phase_dis_fil_PR_1 = radar_data_phase_dis_fil_PR_p2p_1
                                        radar_data_phase_dis_fil_PR_2 = radar_data_phase_dis_fil_PR_p2p_2
                                except Exception as e:
                                    print(f"Error in P2P multi-band scanning: {str(e)}")
                                    # 發生錯誤時使用普通動態濾波器
                                    radar_data_phase_fil_p2p_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                    radar_data_phase_fil_p2p_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                    radar_data_phase_fil_p2p_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                    
                                    radar_data_phase_dis_fil_PR_p2p_0 = signal_process.z_score(radar_data_phase_fil_p2p_0[-predict_sec*20:])
                                    radar_data_phase_dis_fil_PR_p2p_1 = signal_process.z_score(radar_data_phase_fil_p2p_1[-predict_sec*20:])
                                    radar_data_phase_dis_fil_PR_p2p_2 = signal_process.z_score(radar_data_phase_fil_p2p_2[-predict_sec*20:])
                                    
                                    # 兼容原始代碼，仍然賦值到原有變量
                                    radar_data_phase_dis_fil_PR_0 = radar_data_phase_dis_fil_PR_p2p_0
                                    radar_data_phase_dis_fil_PR_1 = radar_data_phase_dis_fil_PR_p2p_1
                                    radar_data_phase_dis_fil_PR_2 = radar_data_phase_dis_fil_PR_p2p_2
                            else:
                                # 使用普通動態濾波器 (P2P專用)
                                radar_data_phase_fil_p2p_0 = filter.butter_bandpass_filter(radar_data_phase_0, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                radar_data_phase_fil_p2p_1 = filter.butter_bandpass_filter(radar_data_phase_1, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                radar_data_phase_fil_p2p_2 = filter.butter_bandpass_filter(radar_data_phase_2, PR_low_cut_p2p, PR_high_cut_p2p, 20, 8)
                                
                                radar_data_phase_dis_fil_PR_p2p_0 = signal_process.z_score(radar_data_phase_fil_p2p_0[-predict_sec*20:])
                                radar_data_phase_dis_fil_PR_p2p_1 = signal_process.z_score(radar_data_phase_fil_p2p_1[-predict_sec*20:])
                                radar_data_phase_dis_fil_PR_p2p_2 = signal_process.z_score(radar_data_phase_fil_p2p_2[-predict_sec*20:])
                                
                                # 兼容原始代碼，仍然賦值到原有變量
                                radar_data_phase_dis_fil_PR_0 = radar_data_phase_dis_fil_PR_p2p_0
                                radar_data_phase_dis_fil_PR_1 = radar_data_phase_dis_fil_PR_p2p_1
                                radar_data_phase_dis_fil_PR_2 = radar_data_phase_dis_fil_PR_p2p_2
                        else:
                            # 不使用動態濾波器時，P2P也使用與FFT相同的固定參數
                            radar_data_phase_dis_fil_PR_p2p_0 = radar_data_phase_dis_fil_PR_fft_0
                            radar_data_phase_dis_fil_PR_p2p_1 = radar_data_phase_dis_fil_PR_fft_1
                            radar_data_phase_dis_fil_PR_p2p_2 = radar_data_phase_dis_fil_PR_fft_2
                            
                            # 兼容原始代碼
                            radar_data_phase_dis_fil_PR_0 = radar_data_phase_dis_fil_PR_fft_0
                            radar_data_phase_dis_fil_PR_1 = radar_data_phase_dis_fil_PR_fft_1
                            radar_data_phase_dis_fil_PR_2 = radar_data_phase_dis_fil_PR_fft_2
                            
                            # 設置默認固定濾波器參數
                            PR_low_cut_p2p = PR_low_cut_fft
                            PR_high_cut_p2p = PR_high_cut_fft
                        
                        # 計算峰值檢測結果 - 使用P2P專用信號
                        _, PR_bpm_p2p_0 = signal_process.radar_peak_detection(radar_data_phase_dis_fil_PR_p2p_0)
                        _, PR_bpm_p2p_1 = signal_process.radar_peak_detection(radar_data_phase_dis_fil_PR_p2p_1)
                        _, PR_bpm_p2p_2 = signal_process.radar_peak_detection(radar_data_phase_dis_fil_PR_p2p_2)

                        # 準備FFT計算 - 使用FFT專用信號
                        PR_1024_0_list = list(radar_data_phase_dis_fil_PR_fft_0).copy()
                        PR_1024_1_list = list(radar_data_phase_dis_fil_PR_fft_1).copy()
                        PR_1024_2_list = list(radar_data_phase_dis_fil_PR_fft_2).copy()

                        for i in range(1024-len(radar_data_phase_dis_fil_PR_fft_0)):
                            PR_1024_0_list.append(0)
                            PR_1024_1_list.append(0)
                            PR_1024_2_list.append(0)

                        # 計算FFT
                        PR_fft_0 = np.fft.fft(PR_1024_0_list)
                        PR_fft_0_abs = abs(PR_fft_0)
                        PR_bpm_fft_0 = freq[np.argmax(PR_fft_0_abs[:256])]*60

                        PR_fft_1 = np.fft.fft(PR_1024_1_list)
                        PR_fft_1_abs = abs(PR_fft_1)
                        PR_bpm_fft_1 = freq[np.argmax(PR_fft_1_abs[:256])]*60

                        PR_fft_2 = np.fft.fft(PR_1024_2_list)
                        PR_fft_2_abs = abs(PR_fft_2)
                        PR_bpm_fft_2 = freq[np.argmax(PR_fft_2_abs[:256])]*60

                        # 計算SNR (使用FFT信號)
                        PR_SNR_0 = max(0.1, signal_process.SNR_PR_fft(PR_fft_0_abs, [30, 256]))
                        PR_SNR_1 = max(0.1, signal_process.SNR_PR_fft(PR_fft_1_abs, [30, 256]))
                        PR_SNR_2 = max(0.1, signal_process.SNR_PR_fft(PR_fft_2_abs, [30, 256]))
                                
            # RR1 處理 - 使用動態濾波器或固定濾波器
            if len(radar_data_phase_0) >= 20:
                if radar_cnt % 20 == 3:
                    if dynamic_filter:
                        # 動態調整RR濾波器參數
                        avg_rr_snr = max(0.1, (RR_SNR_0 + RR_SNR_1 + RR_SNR_2) / 3.0)
                        
                        # 關鍵修改: 根據model_affects_filter選擇使用哪個呼吸率值調整濾波器
                        if model_affects_filter:
                            RR_low_cut, RR_high_cut = calculate_dynamic_filter_params(previous_RR_bpm, avg_rr_snr, is_pr=False)
                        else:
                            RR_low_cut, RR_high_cut = calculate_dynamic_filter_params(independent_RR_bpm, avg_rr_snr, is_pr=False)
                        
                        # 添加安全檢查
                        if RR_low_cut <= 0:
                            RR_low_cut = 0.01
                        if RR_high_cut <= RR_low_cut:
                            RR_high_cut = RR_low_cut + 0.1
                            
                        # 或使用多頻帶掃描找出最佳RR濾波參數
                        if avg_rr_snr < 0.3:  # SNR非常低時
                            try:
                                # 根據model_affects_filter決定使用哪個呼吸率值進行掃描
                                reference_RR = previous_RR_bpm if model_affects_filter else independent_RR_bpm
                                
                                best_filtered_rr_0, best_params_rr_0, best_snr_rr_0 = find_best_filter_params(
                                    radar_data_phase_0, reference_RR, 20, predict_sec, is_pr=False)
                                best_filtered_rr_1, best_params_rr_1, best_snr_rr_1 = find_best_filter_params(
                                    radar_data_phase_1, reference_RR, 20, predict_sec, is_pr=False)
                                best_filtered_rr_2, best_params_rr_2, best_snr_rr_2 = find_best_filter_params(
                                    radar_data_phase_2, reference_RR, 20, predict_sec, is_pr=False)
                                
                                # 確保所有結果都不是None
                                if best_filtered_rr_0 is not None and best_filtered_rr_1 is not None and best_filtered_rr_2 is not None:
                                    # 使用找到的最佳參數
                                    radar_data_phase_dis_fil_RR_0 = best_filtered_rr_0
                                    radar_data_phase_dis_fil_RR_1 = best_filtered_rr_1
                                    radar_data_phase_dis_fil_RR_2 = best_filtered_rr_2
                                    
                                    # 更新SNR值
                                    RR_SNR_0 = max(0.1, best_snr_rr_0)  # 確保不為負
                                    RR_SNR_1 = max(0.1, best_snr_rr_1)
                                    RR_SNR_2 = max(0.1, best_snr_rr_2)
                                    
                                    # 使用最佳通道的參數
                                    best_channel_idx = np.argmax([best_snr_rr_0, best_snr_rr_1, best_snr_rr_2])
                                    if best_channel_idx == 0:
                                        RR_low_cut, RR_high_cut = best_params_rr_0
                                    elif best_channel_idx == 1:
                                        RR_low_cut, RR_high_cut = best_params_rr_1
                                    else:
                                        RR_low_cut, RR_high_cut = best_params_rr_2
                                        
                                    # 安全檢查
                                    if RR_low_cut <= 0:
                                        RR_low_cut = 0.01
                                    if RR_high_cut <= RR_low_cut:
                                        RR_high_cut = RR_low_cut + 0.1
                                else:
                                    # 如果多頻帶掃描失敗，使用普通動態濾波器
                                    radar_data_phase_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, RR_low_cut, RR_high_cut, 20, 4)
                                    radar_data_phase_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, RR_low_cut, RR_high_cut, 20, 4)
                                    radar_data_phase_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, RR_low_cut, RR_high_cut, 20, 4)
                                    
                                    radar_data_phase_dis_fil_RR_0 = radar_data_phase_fil_0
                                    radar_data_phase_dis_fil_RR_1 = radar_data_phase_fil_1
                                    radar_data_phase_dis_fil_RR_2 = radar_data_phase_fil_2
                            except Exception as e:
                                print(f"Error in RR multi-band scanning: {str(e)}")
                                # 發生錯誤時使用普通動態濾波器
                                radar_data_phase_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, RR_low_cut, RR_high_cut, 20, 4)
                                radar_data_phase_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, RR_low_cut, RR_high_cut, 20, 4)
                                radar_data_phase_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, RR_low_cut, RR_high_cut, 20, 4)
                                
                                radar_data_phase_dis_fil_RR_0 = radar_data_phase_fil_0
                                radar_data_phase_dis_fil_RR_1 = radar_data_phase_fil_1
                                radar_data_phase_dis_fil_RR_2 = radar_data_phase_fil_2
                        else:
                            # 使用普通動態濾波器
                            radar_data_phase_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, RR_low_cut, RR_high_cut, 20, 4)
                            radar_data_phase_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, RR_low_cut, RR_high_cut, 20, 4)
                            radar_data_phase_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, RR_low_cut, RR_high_cut, 20, 4)
                            
                            radar_data_phase_dis_fil_RR_0 = radar_data_phase_fil_0
                            radar_data_phase_dis_fil_RR_1 = radar_data_phase_fil_1
                            radar_data_phase_dis_fil_RR_2 = radar_data_phase_fil_2
                    else:
                        # 使用原始固定參數濾波器
                        radar_data_phase_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, 0.05, 0.8, 20, 4)
                        radar_data_phase_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, 0.05, 0.8, 20, 4)
                        radar_data_phase_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, 0.05, 0.8, 20, 4)
                        radar_data_phase_dis_fil_RR_0 = radar_data_phase_fil_0
                        radar_data_phase_dis_fil_RR_1 = radar_data_phase_fil_1
                        radar_data_phase_dis_fil_RR_2 = radar_data_phase_fil_2
                        
                        # 設置默認固定濾波器參數
                        RR_low_cut = 0.05
                        RR_high_cut = 0.8
                    
                    # 確保RR濾波數據不為None
                    if radar_data_phase_dis_fil_RR_0 is None or radar_data_phase_dis_fil_RR_1 is None or radar_data_phase_dis_fil_RR_2 is None:
                        print("Warning: RR filtered data is None, using default filters")
                        # 使用默認濾波器重新處理
                        radar_data_phase_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, 0.05, 0.8, 20, 4)
                        radar_data_phase_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, 0.05, 0.8, 20, 4)
                        radar_data_phase_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, 0.05, 0.8, 20, 4)
                        radar_data_phase_dis_fil_RR_0 = radar_data_phase_fil_0
                        radar_data_phase_dis_fil_RR_1 = radar_data_phase_fil_1
                        radar_data_phase_dis_fil_RR_2 = radar_data_phase_fil_2
                    
                    # 準備FFT分析
                    try:
                        RR_1024_0_list = list(radar_data_phase_dis_fil_RR_0).copy()
                        RR_1024_1_list = list(radar_data_phase_dis_fil_RR_1).copy()
                        RR_1024_2_list = list(radar_data_phase_dis_fil_RR_2).copy()
                        for i in range(1024-len(radar_data_phase_dis_fil_RR_0)):
                            RR_1024_0_list.append(0)
                            RR_1024_1_list.append(0)
                            RR_1024_2_list.append(0)
                            
                        # 計算FFT和呼吸率
                        RR_fft_0 = np.fft.fft(RR_1024_0_list)
                        RR_fft_0_abs = abs(RR_fft_0)
                        RR_bpm_fft_0 = freq[np.argmax(RR_fft_0_abs[3:50])+3]*60
                        
                        RR_fft_1 = np.fft.fft(RR_1024_1_list)
                        RR_fft_1_abs = abs(RR_fft_1)
                        RR_bpm_fft_1 = freq[np.argmax(RR_fft_1_abs[3:50])+3]*60
                        
                        RR_fft_2 = np.fft.fft(RR_1024_2_list)
                        RR_fft_2_abs = abs(RR_fft_2)
                        RR_bpm_fft_2 = freq[np.argmax(RR_fft_2_abs[3:50])+3]*60
                        
                        # 計算SNR
                        RR_SNR_0 = max(0.1, signal_process.SNR_RR_fft(RR_fft_0_abs, [3, 50], 1))
                        RR_SNR_1 = max(0.1, signal_process.SNR_RR_fft(RR_fft_1_abs, [3, 50], 1))
                        RR_SNR_2 = max(0.1, signal_process.SNR_RR_fft(RR_fft_2_abs, [3, 50], 1))
                    except Exception as e:
                        print(f"Error in RR FFT calculation: {str(e)}")
                        # 保持上一次的RR值不變
                        pass
                if radar_cnt % 20 == 1:
                    try:
                        # 更新雷達估計的距離
                        distance_radar_0 = radar_extract_phase_0.max_loc * 3.75
                        distance_radar_1 = radar_extract_phase_1.max_loc * 3.75
                        distance_radar_2 = radar_extract_phase_2.max_loc * 3.75
                        # 使用距離確定函數
                        final_distance = determine_best_distance(distance_radar_0, distance_radar_1, distance_radar_2, threshold=7)
                        
                        # 更新所有距離變數
                        distance_radar_0 = final_distance
                        distance_radar_1 = final_distance
                        distance_radar_2 = final_distance
                        distance_radar = final_distance

                        # 使用卡爾曼濾波平滑呼吸率
                        RR_result_kal = kalman_filter_rr.update(RR_result)
                        # # 先用卡爾曼濾波
                        # RR_result_kal = kalman_filter_rr.update(RR_result)

                        # # 將卡爾曼濾波後的結果添加到歷史記錄
                        # rr_history.append(RR_result_kal)

                        # # 保持歷史記錄最多 5 個值（5秒窗口）
                        # if len(rr_history) > 5:
                        #     rr_history = rr_history[-5:]

                        # # 計算移動平均
                        # RR_result_kal = sum(rr_history) / len(rr_history)
                        
                        # 使用深度學習模型預測心率
                        if len(radar_data_phase_dis_fil_PR_0) > predict_sec*20-1:
                            # 【刪除原本的模型輸入，替換為下面的程式碼】
    
                            # ========== 專門為模型重新處理輸入（完全模仿第一個程式碼） ==========
                            # 決定模型專用的濾波參數
                            if dynamic_filter:  # 使用與第一個程式碼相同的邏輯
                                # 計算平均SNR
                                model_avg_snr = max(0.1, (PR_SNR_0 + PR_SNR_1 + PR_SNR_2) / 3.0)
                                
                                # 根據model_affects_filter選擇參考心率
                                if model_affects_filter:
                                    reference_bpm = previous_PR_bpm
                                else:
                                    reference_bpm = independent_PR_bpm
                                    
                                # 如果SNR很低，使用多頻帶掃描（模仿第一個程式碼的邏輯）
                                if model_avg_snr < 0.3:
                                    try:
                                        # 為模型專門做多頻帶掃描
                                        model_best_filtered_0, model_best_params_0, model_best_snr_0 = find_best_filter_params(
                                            radar_data_phase_0, reference_bpm, 20, predict_sec, is_pr=True, is_fft=False)
                                        model_best_filtered_1, model_best_params_1, model_best_snr_1 = find_best_filter_params(
                                            radar_data_phase_1, reference_bpm, 20, predict_sec, is_pr=True, is_fft=False)
                                        model_best_filtered_2, model_best_params_2, model_best_snr_2 = find_best_filter_params(
                                            radar_data_phase_2, reference_bpm, 20, predict_sec, is_pr=True, is_fft=False)
                                        
                                        # 使用掃描結果作為模型輸入
                                        if model_best_filtered_0 is not None and model_best_filtered_1 is not None and model_best_filtered_2 is not None:
                                            model_input_0 = model_best_filtered_0
                                            model_input_1 = model_best_filtered_1
                                            model_input_2 = model_best_filtered_2
                                        else:
                                            # 掃描失敗，使用動態參數
                                            model_low_cut, model_high_cut = calculate_dynamic_filter_params(reference_bpm, model_avg_snr, is_pr=True, is_fft=False)
                                            if model_low_cut <= 0:
                                                model_low_cut = 0.01
                                            if model_high_cut <= model_low_cut:
                                                model_high_cut = model_low_cut + 0.1
                                                
                                            model_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, model_low_cut, model_high_cut, 20, 8)
                                            model_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, model_low_cut, model_high_cut, 20, 8)
                                            model_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, model_low_cut, model_high_cut, 20, 8)
                                            
                                            model_input_0 = signal_process.z_score(model_fil_0[-predict_sec*20:])
                                            model_input_1 = signal_process.z_score(model_fil_1[-predict_sec*20:])
                                            model_input_2 = signal_process.z_score(model_fil_2[-predict_sec*20:])
                                    except:
                                        # 發生錯誤時使用簡單動態參數
                                        model_low_cut, model_high_cut = calculate_dynamic_filter_params(reference_bpm, model_avg_snr, is_pr=True, is_fft=False)
                                        if model_low_cut <= 0:
                                            model_low_cut = 0.01
                                        if model_high_cut <= model_low_cut:
                                            model_high_cut = model_low_cut + 0.1
                                            
                                        model_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, model_low_cut, model_high_cut, 20, 8)
                                        model_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, model_low_cut, model_high_cut, 20, 8)
                                        model_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, model_low_cut, model_high_cut, 20, 8)
                                        
                                        model_input_0 = signal_process.z_score(model_fil_0[-predict_sec*20:])
                                        model_input_1 = signal_process.z_score(model_fil_1[-predict_sec*20:])
                                        model_input_2 = signal_process.z_score(model_fil_2[-predict_sec*20:])
                                else:
                                    # SNR不低，使用簡單動態參數
                                    model_low_cut, model_high_cut = calculate_dynamic_filter_params(reference_bpm, model_avg_snr, is_pr=True, is_fft=False)
                                    if model_low_cut <= 0:
                                        model_low_cut = 0.01
                                    if model_high_cut <= model_low_cut:
                                        model_high_cut = model_low_cut + 0.1
                                        
                                    model_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, model_low_cut, model_high_cut, 20, 8)
                                    model_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, model_low_cut, model_high_cut, 20, 8)
                                    model_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, model_low_cut, model_high_cut, 20, 8)
                                    
                                    model_input_0 = signal_process.z_score(model_fil_0[-predict_sec*20:])
                                    model_input_1 = signal_process.z_score(model_fil_1[-predict_sec*20:])
                                    model_input_2 = signal_process.z_score(model_fil_2[-predict_sec*20:])
                            else:
                                # 不使用動態濾波器，使用固定參數（與第一個程式碼相同）
                                model_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, 1.0, 2.5, 20, 8)
                                model_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, 1.0, 2.5, 20, 8)
                                model_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, 1.0, 2.5, 20, 8)
                                
                                model_input_0 = signal_process.z_score(model_fil_0[-predict_sec*20:])
                                model_input_1 = signal_process.z_score(model_fil_1[-predict_sec*20:])
                                model_input_2 = signal_process.z_score(model_fil_2[-predict_sec*20:])
                            
                            # 使用模型專用的輸入進行預測
                            output_tensor = model(torch.tensor([[model_input_0, model_input_1, model_input_2]], dtype=torch.float32))
                            bpm_filter = kalman_filter.update(float(output_tensor[0][0]))
                            # output_tensor = model(torch.tensor([[radar_data_phase_dis_fil_PR_0, radar_data_phase_dis_fil_PR_1, radar_data_phase_dis_fil_PR_2]], dtype=torch.float32))
                            # bpm_filter = kalman_filter.update(float(output_tensor[0][0]))
                            # # # 直接從原始相位數據重新處理，使用固定參數
                            # # model_input_0 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_0, 1.0, 2.5, 20, 8)[-predict_sec*20:])
                            # # model_input_1 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_1, 1.0, 2.5, 20, 8)[-predict_sec*20:])
                            # # model_input_2 = signal_process.z_score(filter.butter_bandpass_filter(radar_data_phase_2, 1.0, 2.5, 20, 8)[-predict_sec*20:])
                            
                            # # # 使用重新處理的數據作為模型輸入
                            # # output_tensor = model(torch.tensor([[model_input_0, model_input_1, model_input_2]], dtype=torch.float32))
                            # # bpm_filter = kalman_filter.update(float(output_tensor[0][0]))
                        
                        # 對各通道的心率計算結果應用卡爾曼濾波
                        PR_bpm_fft_0_kal = kalman_filter_fft_0.update(PR_bpm_fft_0)
                        PR_bpm_fft_1_kal = kalman_filter_fft_1.update(PR_bpm_fft_1)
                        PR_bpm_fft_2_kal = kalman_filter_fft_2.update(PR_bpm_fft_2)
                        PR_bpm_p2p_0_kal = kalman_filter_p2p_0.update(PR_bpm_p2p_0)
                        PR_bpm_p2p_1_kal = kalman_filter_p2p_1.update(PR_bpm_p2p_1)
                        PR_bpm_p2p_2_kal = kalman_filter_p2p_2.update(PR_bpm_p2p_2)
                        
                        # 新增: 更新獨立於模型的心率和呼吸率值
                        independent_PR_bpm = (PR_bpm_fft_0_kal + PR_bpm_fft_1_kal + PR_bpm_fft_2_kal) / 3
                        independent_RR_bpm = RR_result_kal
                        
                        # 更新前一次的心率和呼吸率值，用於下一次濾波器參數計算
                        if dynamic_filter:
                            if model_affects_filter:
                                # 使用模型輸出更新參數
                                previous_PR_bpm = bpm_filter  # 使用模型輸出的心率
                                previous_RR_bpm = RR_result_kal  # 使用卡爾曼濾波後的呼吸率
                            else:
                                # 使用獨立於模型的值更新參數
                                previous_PR_bpm = independent_PR_bpm
                                previous_RR_bpm = independent_RR_bpm
                    except Exception as e:
                        print(f'model predict error: {str(e)}')
                        pass
                
                    # 保存結果
                    if mode == 'offline':
                        # 計算通道平均值
                        PR_fft_avg = (PR_bpm_fft_0_kal + PR_bpm_fft_1_kal + PR_bpm_fft_2_kal) / 3
                        PR_p2p_avg = (PR_bpm_p2p_0_kal + PR_bpm_p2p_1_kal + PR_bpm_p2p_2_kal) / 3
                        
                        # 獲取極性數據（如果在範圍內）
                        current_frame = radar_cnt//20
                        if current_frame < len(polar_data):  # 確保不會超出polar數據範圍
                            current_polar = float(polar_data[current_frame])
                        else:
                            current_polar = 0  # 或其他預設值

                        # 創建所有心率值列表及其標識符
                        all_pr_values = [
                            # (bpm_filter, "PR"),
                            (PR_bpm_fft_0_kal, "PR_fft_0"),
                            (PR_bpm_fft_1_kal, "PR_fft_1"),
                            (PR_bpm_fft_2_kal, "PR_fft_2"),
                            # (PR_fft_avg, "PR_fft_avg"),
                            (PR_bpm_p2p_0_kal, "PR_p2p_0"),
                            (PR_bpm_p2p_1_kal, "PR_p2p_1"),
                            (PR_bpm_p2p_2_kal, "PR_p2p_2")
                            # (PR_p2p_avg, "PR_p2p_avg")
                        ]
                        
                        # 找出最接近polar的心率值
                        closest_pr = None
                        closest_channel = None
                        min_diff = float('inf')
                        
                        for pr_value, channel_name in all_pr_values:
                            diff = abs(pr_value - current_polar)
                            if diff < min_diff:
                                min_diff = diff
                                closest_pr = pr_value
                                closest_channel = channel_name

                        # # 檢查三個 P2P 通道的心率值差異
                        # p2p_values = [PR_bpm_p2p_0_kal, PR_bpm_p2p_1_kal, PR_bpm_p2p_2_kal]
                        # max_p2p_diff = max([abs(p2p_values[i] - p2p_values[j]) for i in range(3) for j in range(i+1, 3)])
                        # # p2p_values = [PR_bpm_fft_0_kal, PR_bpm_fft_1_kal, PR_bpm_fft_2_kal]
                        # # max_p2p_diff = max([abs(p2p_values[i] - p2p_values[j]) for i in range(3) for j in range(i+1, 3)])

                        # # 根據差異決定 best_pr
                        # if max_p2p_diff <= 1.5:  # 如果三個 P2P 通道差異小於等於 1 BPM
                        #     # 使用 P2P 平均值
                        #     best_pr = PR_p2p_avg
                        #     best_channel = "PR_p2p_avg"  # 標記為 P2P 平均值
                        # else:
                        #     # 使用模型預測值
                        #     model_pr = bpm_filter if 40 <= bpm_filter <= 180 else 70  # 確保模型值在合理範圍內
                        #     best_pr = model_pr
                        #     best_channel = "PR_model"  # 標記為模型預測值

                        # # 添加註解說明選擇邏輯
                        # best_pr_reason = "P2P channels within 1 BPM" if max_p2p_diff <= 1.5 else "P2P variance > 1, using model"


                        # # 檢查三個 P2P 通道的心率值差異
                        # p2p_values = [PR_bpm_p2p_0_kal, PR_bpm_p2p_1_kal, PR_bpm_p2p_2_kal]
                        # # 過濾掉無效值（例如 None），並計算 max_p2p_diff
                        # valid_p2p = [x for x in p2p_values if x is not None]
                        # if len(valid_p2p) >= 1:  # 確保至少有兩個有效值
                        #     max_p2p_diff = max(valid_p2p) - min(valid_p2p)
                        # else:
                        #     max_p2p_diff = float('inf')  # 如果數據不足，設為無窮大，後續邏輯會選 model_pr

                        # # 根據差異決定 best_pr
                        # if max_p2p_diff <= 2.0:  # 如果三個 P2P 通道差異小於等於 1.5 BPM
                        #     # 使用 P2P 平均值
                        #     best_pr = PR_p2p_avg
                        #     best_channel = "PR_p2p_avg"  # 標記為 P2P 平均值
                        # else:
                        #     # 使用模型預測值
                        #     model_pr = bpm_filter if 40 <= bpm_filter <= 180 else 70  # 確保模型值在合理範圍內
                        #     best_pr = model_pr
                        #     best_channel = "PR_model"  # 標記為模型預測值

                        # # 添加註解說明選擇邏輯
                        # best_pr_reason = "P2P channels within 2.0 BPM" if max_p2p_diff <= 2.0 else "P2P variance > 1.0, using model"
                        # # 🔥 新增：對 best_pr 應用最終卡爾曼濾波
                        # best_pr_final = final_hr_kalman.update(best_pr)

                        # # 安全範圍檢查
                        # if best_pr_final is not None:
                        #     best_pr_final = max(40, min(180, best_pr_final))
                        # else:
                        #     best_pr_final = 70

                        # best_pr = best_pr_final

                        # # 你可以將 best_pr_final 用作最終輸出，或者寫入CSV
                        # print(f"Original best_pr: {best_pr:.1f}, Final filtered: {best_pr_final:.1f}")
                        
                        # # 檢查三個 P2P 通道的心率值差異
                        # p2p_values = [PR_bpm_p2p_0_kal, PR_bpm_p2p_1_kal, PR_bpm_p2p_2_kal]

                        # # 過濾掉無效值（例如 None），並計算 max_p2p_diff
                        # valid_p2p = [x for x in p2p_values if x is not None]
                        # if len(valid_p2p) >= 1:  # 確保至少有一個有效值
                        #     max_p2p_diff = max(valid_p2p) - min(valid_p2p)
                        # else:
                        #     max_p2p_diff = float('inf')  # 如果數據不足，設為無窮大，後續邏輯會選 model_pr

                        # # 根據差異決定 best_pr
                        # if max_p2p_diff <= 2.0:  # 如果三個 P2P 通道差異小於等於 2.0 BPM
                        #     # 使用 P2P 平均值
                        #     best_pr = PR_p2p_avg
                        #     best_channel = "PR_p2p_avg"  # 標記為 P2P 平均值
                        # else:
                        #     # 使用模型預測值
                        #     model_pr = bpm_filter if 40 <= bpm_filter <= 180 else 70  # 確保模型值在合理範圍內
                        #     best_pr = model_pr
                        #     best_channel = "PR_model"  # 標記為模型預測值

                        # # 添加註解說明選擇邏輯
                        # best_pr_reason = "P2P channels within 2.0 BPM" if max_p2p_diff <= 2.0 else "P2P variance > 2.0, using model"

                        # # =============== 突波檢測邏輯 ===============
                        
                        # # 將當前的 best_pr 添加到歷史記錄
                        # pr_history.append(best_pr)

                        # # 保持歷史記錄最多 4 個值（當前值 + 前3秒）
                        # if len(pr_history) > 4:
                        #     pr_history = pr_history[-4:-1]

                        # # 突波檢測
                        # final_pr = best_pr  # 預設使用原始值
                        # spike_detected = False

                        # # 如果有至少 4 個歷史值（包含當前值），進行突波檢測
                        # if len(pr_history) >= 4:
                        #     # 取前三秒的平均值（不包含當前值）
                        #     prev_3_avg = sum(pr_history[-4:-1]) / 3
                            
                        #     # 當前預測值
                        #     current_pr = pr_history[-1]
                            
                        #     # 計算差異
                        #     diff = abs(current_pr - prev_3_avg)
                            
                        #     # 如果差異超過 5 BPM，使用前三秒平均值
                        #     if diff > 5.0:
                        #         final_pr = prev_3_avg
                        #         spike_detected = True
                        #         spike_reason = f"Spike detected: diff={diff:.1f} > 5.0, using 3-sec avg={prev_3_avg:.1f}"
                        #     else:
                        #         spike_reason = f"No spike: diff={diff:.1f} <= 5.0, using current value"
                        # else:
                        #     spike_reason = f"Insufficient history ({len(pr_history)} values), using current value"

                        # # 更新 best_pr 為最終結果
                        # best_pr = final_pr



                        # 檢查三個 P2P 通道的心率值差異
                        p2p_values = [PR_bpm_p2p_0_kal, PR_bpm_p2p_1_kal, PR_bpm_p2p_2_kal]

                        # 過濾掉無效值（例如 None），並計算 max_p2p_diff
                        valid_p2p = [x for x in p2p_values if x is not None]
                        if len(valid_p2p) >= 1:  # 確保至少有一個有效值
                            max_p2p_diff = max(valid_p2p) - min(valid_p2p)
                        else:
                            max_p2p_diff = float('inf')  # 如果數據不足，設為無窮大，後續邏輯會選 model_pr

                        # 根據差異決定 best_pr
                        if max_p2p_diff <= 1.0:  # 如果三個 P2P 通道差異小於等於 2.0 BPM
                        # 使用 P2P 平均值
                            best_pr = PR_p2p_avg
                            best_channel = "PR_p2p_avg"  # 標記為 P2P 平均值
                        else:
                            # 使用模型預測值
                            model_pr = bpm_filter if 40 <= bpm_filter <= 180 else 70  # 確保模型值在合理範圍內
                            best_pr = model_pr
                            best_channel = "PR_model"  # 標記為模型預測值

                        # 添加註解說明選擇邏輯
                        best_pr_reason = "P2P channels within 2.0 BPM" if max_p2p_diff <= 2.0 else "P2P variance > 2.0, using model"

                        # =============== 突波檢測邏輯 ===============

                        # 將當前的 best_pr 添加到歷史記錄
                        pr_history.append(best_pr)

                        # 保持歷史記錄最多 10 個值（當前值 + 前9秒）
                        if len(pr_history) > 6:
                            pr_history = pr_history[-6:]

                            # 突波檢測
                            final_pr = best_pr  # 預設使用原始值
                            spike_detected = False

                        # 如果有至少 4 個歷史值（包含當前值），進行突波檢測
                        if len(pr_history) >= 3:
                            # 取前三秒的平均值（不包含當前值）
                            prev_3_avg = sum(pr_history[-3:-1]) / 2
                            
                            # 當前預測值
                            current_pr = pr_history[-1]
                            
                            # 計算差異
                            diff = abs(current_pr - prev_3_avg)
                        
                            # 突波檢測邏輯
                            if diff > 5.0:
                                # 有突波：用前3秒的10秒移動平均（前3秒替代當前值）
                                temp_history = pr_history[:-1] + [prev_3_avg]  # 將當前值替換為前3秒平均
                                final_pr = sum(temp_history[-6:]) / len(temp_history[-6:])
                                spike_detected = True
                                spike_reason = f"Spike detected: diff={diff:.1f} > 5.0, using 10-sec avg with 3-sec replacement={final_pr:.1f}"
                            else:
                                # 沒有突波：直接用10秒移動平均
                                final_pr = sum(pr_history[-6:]) / len(pr_history[-6:])
                                spike_reason = f"No spike: diff={diff:.1f} <= 5.0, using 10-sec moving avg={final_pr:.1f}"
                        else:
                            final_pr = best_pr  # 新增這行
                            spike_reason = f"Insufficient history ({len(pr_history)} values), using current value"

                        # 更新 best_pr 為最終結果
                        best_pr = final_pr
                        
                        # # 🔥 新增：對 best_pr 應用最終卡爾曼濾波
                        # best_pr_final = final_hr_kalman.update(best_pr)

                        # # 安全範圍檢查
                        # if best_pr_final is not None:
                        #     best_pr_final = max(40, min(180, best_pr_final))
                        # else:
                        #     best_pr_final = 70

                        # # 讓 best_pr 等於濾波後的最終值
                        # best_pr = best_pr_final

                        # 你可以將 best_pr 直接用於原本的邏輯，Qt 介面不用改
                        # print(f"Final best_pr (after spike detection + Kalman): {best_pr:.1f}")
                        

                        # 寫入CSV (包含分離的FFT和P2P濾波器參數)
                        row_data = [
                            radar_cnt//20, bpm_filter, RR_result, RR_result_kal, 
                            PR_bpm_fft_0_kal, PR_bpm_fft_1_kal, PR_bpm_fft_2_kal, PR_fft_avg,
                            PR_bpm_p2p_0_kal, PR_bpm_p2p_1_kal, PR_bpm_p2p_2_kal, PR_p2p_avg,
                            RR_bpm_fft_0, RR_bpm_fft_1, RR_bpm_fft_2,
                            distance_radar_0, distance_radar_1, distance_radar_2, distance_radar, 
                            current_polar,
                            PR_low_cut_fft, PR_high_cut_fft, PR_low_cut_p2p, PR_high_cut_p2p,
                            RR_low_cut, RR_high_cut,
                            "model" if model_affects_filter else "independent",  # 添加模型影響標記
                            closest_pr,  # 新增: 最接近polar的心率值
                            closest_channel,  # 新增: 最接近polar的通道來源
                            best_pr,  # 新增: 基於P2P一致性或模型的最佳心率值
                            best_channel,  # 新增: 最佳通道來源
                            max_p2p_diff,  # 新增: P2P通道的最大差異
                            best_pr_reason  # 新增: 選擇原因
                        ]
                        fp_result_writer.writerow(row_data)
                    elif mode == 'realtime':
                        # 計算通道平均值
                        PR_fft_avg = (PR_bpm_fft_0_kal + PR_bpm_fft_1_kal + PR_bpm_fft_2_kal) / 3
                        PR_p2p_avg = (PR_bpm_p2p_0_kal + PR_bpm_p2p_1_kal + PR_bpm_p2p_2_kal) / 3

                        # 檢查三個 P2P 通道的心率值差異 (與離線模式相同的邏輯)
                        p2p_values = [PR_bpm_p2p_0_kal, PR_bpm_p2p_1_kal, PR_bpm_p2p_2_kal]
                        max_p2p_diff = max([abs(p2p_values[i] - p2p_values[j]) for i in range(3) for j in range(i+1, 3)])

                        # 根據差異決定 best_pr
                        if max_p2p_diff <= 2.0:  # 如果三個 P2P 通道差異小於等於 1 BPM
                            # 使用 P2P 平均值
                            best_pr = PR_p2p_avg
                            best_channel = "PR_p2p_avg"  # 標記為 P2P 平均值
                        else:
                            # 使用模型預測值
                            model_pr = bpm_filter if 40 <= bpm_filter <= 180 else 70  # 確保模型值在合理範圍內
                            best_pr = model_pr
                            best_channel = "PR_model"  # 標記為模型預測值

                        # 添加註解說明選擇邏輯
                        best_pr_reason = "P2P channels within 2 BPM" if max_p2p_diff <= 2.0 else "P2P variance > 2, using model"
                        
                        # 寫入CSV (包含分離的FFT和P2P濾波器參數)
                        row_data = [
                            time.time(), bpm_filter, RR_result, RR_result_kal,
                            PR_bpm_fft_0_kal, PR_bpm_fft_1_kal, PR_bpm_fft_2_kal, PR_fft_avg,
                            PR_bpm_p2p_0_kal, PR_bpm_p2p_1_kal, PR_bpm_p2p_2_kal, PR_p2p_avg,
                            RR_bpm_fft_0, RR_bpm_fft_1, RR_bpm_fft_2,
                            distance_radar_0, distance_radar_1, distance_radar_2, distance_radar,
                            PR_low_cut_fft, PR_high_cut_fft, PR_low_cut_p2p, PR_high_cut_p2p,
                            RR_low_cut, RR_high_cut,
                            "model" if model_affects_filter else "independent",  # 添加模型影響標記
                            best_pr,  # 新增: 基於P2P一致性或模型的最佳心率值
                            best_channel,  # 新增: 最佳通道來源
                            max_p2p_diff,  # 新增: P2P通道的最大差異
                            best_pr_reason  # 新增: 選擇原因
                        ]
                        fp_result_writer.writerow(row_data)
                        
            if radar_cnt % 5 == 0 and display:
                try:
                    # 獲取PR信號的峰值點
                    pr_peaks_1, _ = signal_process.radar_peak_detection(radar_data_phase_dis_fil_PR_p2p_0)
                    pr_peaks_2, _ = signal_process.radar_peak_detection(radar_data_phase_dis_fil_PR_p2p_1)
                    pr_peaks_3, _ = signal_process.radar_peak_detection(radar_data_phase_dis_fil_PR_p2p_2)
                    
                    # 獲取RR信號的峰值點
                    rr_peaks_1, _ = signal_process.radar_peak_detection(radar_data_phase_dis_fil_RR_0)
                    rr_peaks_2, _ = signal_process.radar_peak_detection(radar_data_phase_dis_fil_RR_1)
                    rr_peaks_3, _ = signal_process.radar_peak_detection(radar_data_phase_dis_fil_RR_2)
                    # RR3不使用但保留變數相容性
                    rr_peaks_4 = []
                    
                    # FFT和P2P的濾波器參數供顯示
                    pr_fft_filter_params = (PR_low_cut_fft, PR_high_cut_fft)
                    pr_p2p_filter_params = (PR_low_cut_p2p, PR_high_cut_p2p)
                    rr_filter_params = (RR_low_cut, RR_high_cut)

                    # 創建安全的選取PR資訊
                    # selected_pr_info = [closest_pr, closest_channel] if mode == 'offline' else [best_pr, best_channel]
                    selected_pr_info = [best_pr, best_channel] if mode == 'offline' else [best_pr, best_channel]
                    
                    # 顯示界面更新 - 使用P2P信號繪製圖形
                    display_qt(app, window, radar_cnt, gray_three_channel,
                            radar_data_phase_dis_fil_PR_p2p_0, PR_bpm_p2p_0, PR_bpm_fft_0, PR_SNR_0,
                            radar_data_phase_dis_fil_PR_p2p_1, PR_bpm_p2p_1, PR_bpm_fft_1, PR_SNR_1,
                            radar_data_phase_dis_fil_PR_p2p_2, PR_bpm_p2p_2, PR_bpm_fft_2, PR_SNR_2,
                            radar_data_phase_dis_fil_RR_0, RR_bpm_fft_0, RR_SNR_0,
                            radar_data_phase_dis_fil_RR_1, RR_bpm_fft_1, RR_SNR_1,
                            radar_data_phase_dis_fil_RR_2, RR_bpm_fft_2, RR_SNR_2,
                            RR3_signal_display, 0, 0,  # RR3相關參數設為0
                            0, RR_result_kal, 
                            [distance_radar_0, distance_radar_1, distance_radar_2, distance_radar], 
                            bpm_filter,
                            selected_pr_info,  # 使用已安全處理的變數
                            pr_peaks_1, pr_peaks_2, pr_peaks_3,
                            rr_peaks_1, rr_peaks_2, rr_peaks_3, rr_peaks_4,
                            None, rr_filter_params,  # 不再使用合併的PR濾波器參數
                            pr_fft_filter_params, pr_p2p_filter_params)  # 新增分離的FFT和P2P濾波器參數顯示
                except Exception as e:
                    print(f'Display error: {str(e)}')
                    pass


def radar(radar_raw_data, radar_flag):
    # 雷達數據處理函數 - 通過串口讀取雷達數據
    ser = serial.Serial()
    ser.port = "COM4"  # 串口名稱，根據實際情況調整
    ser.baudrate = 115200
    ser.timeout = 5
    ser.bytesize = serial.EIGHTBITS  # 每字節位數
    ser.parity = serial.PARITY_NONE  # 奇偶校驗設置
    ser.stopbits = serial.STOPBITS_ONE  # 停止位數
    ser.open()
    count = 0
    pre_Cnt = 0
    data_list = []
    time_start = time.time()
    adc_raw_data = []
    ser.write(serial.to_bytes([0xd5, 0x0b, 0x01, 0xaa]))  # 雷達初始化命令
    rawdata = ser.read(4).hex()
    
    while(ser.isOpen()):
        adc_raw_data = []
        Preamble = ser.read(1)  # 起始字節
        OPcode = ser.read(1).hex()  # 操作碼
        Cnt = ser.read(1).hex()  # 計數
        Dummy = ser.read(28)  # 佔位符
        Postamble1 = ser.read(1).hex()  # 結束字節
        
        # 讀取512個數據點
        for i in range(512):
            adc_raw_data.append(struct.unpack('H', bytes.fromhex(str(ser.read(2).hex())))[0])
            
        # 根據操作碼分類數據
        if OPcode == '71':  # 通道1
            data_list.append(adc_raw_data)
        if OPcode == '72':  # 通道2
            data_list.append(adc_raw_data)
        if OPcode == '73':  # 通道3
            data_list.append(adc_raw_data)
            
        # 當計數變化時處理完整的一組數據
        if Cnt != pre_Cnt:
            if len(data_list) == 3:
                radar_raw_data.put(data_list)
                radar_flag[0] = 1
                radar_flag[1] = count
                count += 1
            data_list = []
        pre_Cnt = Cnt


def exhaustion():
    path_folder='D:/wc_radar_dataset/'
    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
    folder_list_filter=json_split['val']
    
    # 重新设置迭代范围以覆盖Q: 0.1到10, R: 1到10
    for q_tenth in range(1, 101):  # Q从0.1到10.0 (乘以10后从1到100)
        for r in range(1, 11):     # R从1到10
            Q = q_tenth / 10.0     # 将整数转回为小数，如1->0.1, 100->10.0
            R = r
            
            print(f'Q={Q},R={R}')
            start_time=time.time()
            ready_queue=normal_Queue()
            runing_queue=normal_Queue()
            for name in folder_list_filter:
                radar_list=glob.glob(os.path.join(path_folder+name, "*radar*"))
                if radar_list:
                    a=Process(target=main, args=('offline', radar_list[0], '', name, 0, Q, R, True, False))
                    ready_queue.put(a)
                else:
                    print(f"警告: 对于主题 {name} 没有找到雷达文件，跳过处理")
            
            for limit in range(6):
                if ready_queue.qsize()>0:
                    process_run=ready_queue.get()
                    process_run.start()
                    runing_queue.put(process_run)
            
            while ready_queue.qsize()>0:
                waiting_process=runing_queue.get()
                waiting_process.join()
                process_run=ready_queue.get()
                process_run.start()
                runing_queue.put(process_run)
            
            while runing_queue.qsize()>0:
                waiting_process=runing_queue.get()
                waiting_process.join()
            
            with open('./exhaustion.csv', 'a') as f:
                com=compare.pr_compare_main('./result_lab_pc(三取二距離)雙路徑優化選方法/','val')
                print(com)
                f.write(f"{Q},{R},{com[0]},{com[1]} \n")
            
            print(f'total proccess time={time.time()-start_time}')

# if __name__ == '__main__':
#     exhaustion()

if __name__ == '__main__':
    # 實時模式示例 - 新增參數以控制雙路徑優化

    # main('realtime', '', '', 'test', 1, 0.1, 8, True, False) # model_affects_filter設為False
    
    path_folder='D:/陳威論文資料集/wc_radar_dataset/'
    
    # 控制模型是否影響P2P的計算 - 設置為False則P2P不受模型影響
    # model_affects_filter = True # 推薦設置為False以獲得更好的P2P結果
    model_affects_filter = False # 推薦設置為False以獲得更好的P2P結果
    
    folder_list_filter = []

    # 從JSON檔案讀取數據集分割信息
    
    # with open('./0401.json', "r") as f:
    # with open('./dataset_split_thesis_hsp.json', "r") as f:
    with open('./dataset_split_thesis_wc.json', "r") as f:

        json_split = json.load(f)
    # folder_list_filter += json_split['train']
    folder_list_filter += json_split['val']
  
    print(folder_list_filter)
    print(f"雙路徑優化啟用，模型是否影響濾波器: {'是' if model_affects_filter else '否'}")
    start_time = time.time()
    ready_queue = normal_Queue()
    runing_queue = normal_Queue()
    
    # 準備所有處理任務，添加model_affects_filter參數
    for name in folder_list_filter:
        radar_list = glob.glob(os.path.join(path_folder+name, "*radar*"))
        # 修改這裡，添加檢查確保radar_list不為空
        if radar_list:  # 如果radar_list有元素，再執行後續處理
            # 不再使用熱影像，thermal_path參數傳空字符串
            # 參數：mode, radar_path, thermal_path, sub_name, display, Q, R, dynamic_filter, model_affects_filter
            a = Process(target=main, args=('offline', radar_list[0], '', name, 0, 0.1, 8, True, False)) #1118=3.29 3726=2.94 9843=2.4 6941=
            # a = Process(target=main, args=('offline', radar_list[0], '', name, 0, 1, 3, True, False)) #1118=3.29 3726=2.94 9843=2.4 6941=
            ready_queue.put(a)
        else:
            print(f"警告: 對於主題 {name} 沒有找到雷達文件，跳過處理")
    
    # 啟動最初的3個進程
    for limit in range(6):
        if ready_queue.qsize() > 0:
            process_run = ready_queue.get()
            process_run.start()
            runing_queue.put(process_run)
    
    # 在進程完成後啟動新的進程
    while ready_queue.qsize() > 0:
        waiting_process = runing_queue.get()
        waiting_process.join()
        process_run = ready_queue.get()
        process_run.start()
        runing_queue.put(process_run)
        
    
    # 等待所有進程完成
    while runing_queue.qsize() > 0:
        waiting_process = runing_queue.get()
        waiting_process.join()
    
    print(f'total proccess time={time.time()-start_time}')