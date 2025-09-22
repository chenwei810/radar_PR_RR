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

def read_radar_data(radar_path):
    radar_data_csv=pd.read_csv(radar_path,header=None)
    # print(len(radar_data_csv)/512/20)
    line1=[]
    line2=[]
    line3=[]
    start_time=time.time()
    line1_np=np.reshape(radar_data_csv[1], (3600, 512))
    line2_np=np.reshape(radar_data_csv[2], (3600, 512))
    line3_np=np.reshape(radar_data_csv[3], (3600, 512))
    return line1_np,line2_np,line3_np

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

def main(thermal_path, radar_path, polar_path, name, object_folder):
    # 讀取雷達數據
    radar_data_raw = read_radar_data(radar_path)
    polar_data = pd.read_csv(polar_path, header=None)[1]
    
    # 初始化相位提取器
    radar_extract_phase_0 = signal_process.radar_extract_phase()
    radar_extract_phase_1 = signal_process.radar_extract_phase()
    radar_extract_phase_2 = signal_process.radar_extract_phase()
    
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
        if len(radar_data_phase_0) >= 10*20+1:
            if i % 20 == 3:  # 每20個樣本處理一次
                radar_data_phase_fil_0 = filter.butter_bandpass_filter(radar_data_phase_0, 1, 2.5, 20, 8)
                radar_data_phase_fil_1 = filter.butter_bandpass_filter(radar_data_phase_1, 1, 2.5, 20, 8)
                radar_data_phase_fil_2 = filter.butter_bandpass_filter(radar_data_phase_2, 1, 2.5, 20, 8)
                
                # 標準化處理
                radar_data_phase_dis_nor_0_list.append(signal_process.z_score(radar_data_phase_fil_0[-10*20:]))
                radar_data_phase_dis_nor_1_list.append(signal_process.z_score(radar_data_phase_fil_1[-10*20:]))
                radar_data_phase_dis_nor_2_list.append(signal_process.z_score(radar_data_phase_fil_2[-10*20:]))
                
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
    # path_folder = 'D:/new_wei_radar_dataset/'
    # path_folder = 'D:/0401/'
    path_folder='D:/wc_radar_dataset/'
    folder_list = os.listdir(path_folder)
    folder_list_filter = []
    start_time = time.time()
    ready_queue = Queue()
    runing_queue = Queue()
    
    # 從JSON加載數據集分割
    # with open('./new_dataset_split.json', "r") as f:
    # with open('./0401.json', "r") as f:
    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
        
    # 處理訓練集
    object_folder = 'train'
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
    object_folder = 'val'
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
    object_folder = 'run'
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
    
    # 多進程控制邏輯保持不變
    for limit in range(7):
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