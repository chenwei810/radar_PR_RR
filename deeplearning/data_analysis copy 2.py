import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn as nn
import os
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset, random_split
import json

def load_data_PR(folder_path):
    folder_list = os.listdir(folder_path+'val/')
    print(f'training_data_size={len(folder_list)}')
    input_data=[]
    output_data=[]
    for name in folder_list:
        csv_data=pd.read_csv(folder_path+'val/'+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append(csv_data[3][0])
    return input_data,output_data

def plot_scatter_PR(path_folder):
    """
    畫出心率數據的散點圖
    """
    # 載入數據
    input_data, output_data = load_data_PR(path_folder)
    
    # 篩選60-100範圍的數據
    filtered_data = [x for x in output_data if 60 <= x <= 100]
    count = len(filtered_data)
    print("介於60到100之間的數據個數:", count)
    print("佔總數據的比例:", f"{count/len(output_data)*100:.1f}%")
    
    # 創建散點圖
    plt.figure(figsize=(14, 8))
    
    # 基本散點圖
    plt.subplot(2, 2, 1)
    plt.scatter(range(len(output_data)), output_data, alpha=0.6, s=20, c='blue')
    plt.title('Heart Rate Scatter Plot', fontsize=14)
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Heart Rate (BPM)', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 按數值範圍著色的散點圖
    plt.subplot(2, 2, 2)
    colors = []
    for hr in output_data:
        if hr < 60:
            colors.append('red')      # 過低
        elif 60 <= hr <= 100:
            colors.append('green')    # 正常
        else:
            colors.append('orange')   # 過高
    
    plt.scatter(range(len(output_data)), output_data, c=colors, alpha=0.7, s=25)
    plt.title('Heart Rate by Range (Red: <60, Green: 60-100, Orange: >100)', fontsize=12)
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Heart Rate (BPM)', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 大小反映數值的散點圖
    plt.subplot(2, 2, 3)
    # 將心率值轉換為點的大小 (最小10，最大200)
    sizes = [(hr - min(output_data)) / (max(output_data) - min(output_data)) * 190 + 10 for hr in output_data]
    plt.scatter(range(len(output_data)), output_data, s=sizes, alpha=0.6, c='purple')
    plt.title('Heart Rate (Point Size = HR Value)', fontsize=12)
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Heart Rate (BPM)', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    # 顏色漸變散點圖
    plt.subplot(2, 2, 4)
    plt.scatter(range(len(output_data)), output_data, c=output_data, cmap='viridis', alpha=0.7, s=30)
    plt.colorbar(label='Heart Rate (BPM)')
    plt.title('Heart Rate with Color Gradient', fontsize=12)
    plt.xlabel('Sample Index', fontsize=12)
    plt.ylabel('Heart Rate (BPM)', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # 輸出統計信息
    print(f"\n=== 統計摘要 ===")
    print(f"總樣本數: {len(output_data)}")
    print(f"平均心率: {np.mean(output_data):.2f} BPM")
    print(f"心率範圍: {min(output_data):.2f} - {max(output_data):.2f} BPM")
    print(f"標準差: {np.std(output_data):.2f} BPM")

def plot_simple_scatter_PR(path_folder):
    """
    簡單版本的散點圖 - 如果你只想要一個基本的散點圖
    """
    # 載入數據
    input_data, output_data = load_data_PR(path_folder)
    
    # 計算篩選數據
    filtered_data = [x for x in output_data if 60 <= x <= 100]
    count = len(filtered_data)
    print("介於60到100之間的數據個數:", count/40)  # 保持你原來的計算方式
    
    # 創建散點圖
    plt.figure(figsize=(12, 6))
    plt.scatter(range(len(output_data)), output_data, alpha=0.6, s=30, c='blue', edgecolor='black', linewidth=0.5)
    
    # 添加水平線標示正常範圍
    plt.axhline(y=60, color='red', linestyle='--', alpha=0.7, label='Lower Normal Limit (60 BPM)')
    plt.axhline(y=100, color='red', linestyle='--', alpha=0.7, label='Upper Normal Limit (100 BPM)')
    
    plt.title('Heart Rate Distribution - Testing Dataset', fontsize=18)
    plt.xlabel('Sample Index', fontsize=16)
    plt.ylabel('Heart Rate (BPM)', fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def load_data_RR(path_folder, obj_folder):
    # with open('./dataset_split.json', "r") as f:
    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
    object_folder = json_split[obj_folder]
    output_data = []
    for name in object_folder:
        csv_data = pd.read_csv(path_folder + name + '/' + name + '_gt_result.csv', header=None)
        for i in list(csv_data[0])[-120:]:
            output_data.append(i)
    return output_data

def plot_scatter_RR(path_folder, obj_folder):
    """
    呼吸頻率的散點圖
    """
    output_data = load_data_RR(path_folder, obj_folder)
    
    plt.figure(figsize=(12, 6))
    plt.scatter(range(len(output_data)), output_data, alpha=0.6, s=30, c='green', edgecolor='black', linewidth=0.5)
    plt.title('Respiratory Rate Distribution - Testing Dataset', fontsize=16)
    plt.xlabel('Sample Index', fontsize=14)
    plt.ylabel('Respiratory Rate (BPM)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == '__main__':
    # 心率散點圖
    path_folder = './deeplearning/dataset_10s/'
    
    # 多種散點圖版本
    plot_scatter_PR(path_folder)
    
    # 或者使用簡單版本
    # plot_simple_scatter_PR(path_folder)
    
    # 呼吸頻率散點圖
    # path_folder = './result_gt/'
    # plot_scatter_RR(path_folder, 'val')