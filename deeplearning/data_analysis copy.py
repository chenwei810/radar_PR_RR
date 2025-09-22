import matplotlib.pyplot as plt
import numpy as np
import numpy as np
import torch
import torch.nn as nn
import model_tool
import torch.nn as nn
import os
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset, random_split
import json
def load_data_PR(folder_path):

    folder_list = os.listdir(folder_path+'train/')
    print(f'validation_data_size={len(folder_list)}')
    input_data=[]
    output_data=[]
    for name in folder_list:
        csv_data=pd.read_csv(folder_path+'train/'+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append(csv_data[3][0])

    # folder_list = os.listdir(folder_path+'train_4/')
    # print(f'validation_data_size={len(folder_list)}')
    # input_data=[]
    # output_data=[]
    # for name in folder_list:
    #     csv_data=pd.read_csv(folder_path+'train_4/'+name,header=None)
    #     input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
    #     output_data.append(csv_data[3][0])


    # folder_list = os.listdir(folder_path+'val')
    # print(f'validation_data_size={len(folder_list)}')
    # input_data=[]
    # output_data=[]
    # for name in folder_list:
    #     csv_data=pd.read_csv(folder_path+'val/'+name,header=None)
    #     input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
    #     output_data.append(csv_data[3][0])

    # folder_list = os.listdir(folder_path+'val_4/')
    # print(f'validation_data_size={len(folder_list)}')
    # input_data=[]
    # output_data=[]
    # for name in folder_list:
    #     csv_data=pd.read_csv(folder_path+'val_4/'+name,header=None)
    #     input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
    #     output_data.append(csv_data[3][0])

    folder_simu_list = os.listdir(folder_path+'simu/')
    print(f'simu_data_size={len(folder_simu_list)}')
    for name in folder_simu_list:
        csv_data=pd.read_csv(folder_path+'simu/'+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append(csv_data[3][0])
    return input_data,output_data

def plot_hist_PR(path_folder):
    input_data,output_data=load_data_PR(path_folder)
    filtered_data = [x for x in output_data if 60 <= x <= 100]
    count = len(filtered_data)
    print("介於1到3之間的數據個數:", count/40)
    
    plt.figure(figsize=(10, 4))
    # plt.hist(output_data, bins=40,  edgecolor='black')  # 移除 bins 參數，讓 matplotlib 自動決定
    # plt.hist(output_data, bins=61,  edgecolor='black')  # 移除 bins 參數，讓 matplotlib 自動決定
    # plt.hist(output_data,  edgecolor='black')  # 移除 bins 參數，讓 matplotlib 自動決定
    plt.hist(output_data, bins=range(54, 142),  edgecolor='black')  # 54到151，每1 BPM一條
    # plt.title('GT Distribution in Training Dataset ')
    plt.title('GT Distribution in Training Dataset with Simulation Dataset ')
    # plt.title('GT Distribution in Testing Dataset ')
    plt.xlabel('Value(BPM)')
    plt.ylabel('Frequency')
    plt.show()


    # 輸出統計信息
    print(f"\n=== 統計摘要 ===")
    print(f"總樣本數: {len(output_data)}")
    print(f"平均心率: {np.mean(output_data):.2f} BPM")
    print(f"心率範圍: {min(output_data):.2f} - {max(output_data):.2f} BPM")
    print(f"標準差: {np.std(output_data):.2f} BPM")

if __name__ == '__main__':
    path_folder='./deeplearning/dataset_10新原始/'
    plot_hist_PR(path_folder)