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
    folder_list = os.listdir(folder_path+'val/')
    # print(folder_list)
    print(f'training_data_size={len(folder_list)}')
    input_data=[]
    output_data=[]
    for name in folder_list:
        csv_data=pd.read_csv(folder_path+'val/'+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append(csv_data[3][0])
        # plt.plot(list(csv_data[0]))
        # plt.plot(list(csv_data[1]))
        # plt.plot(list(csv_data[2]))
        # plt.show()
        # if csv_data[3][0]>100:
        #     print(name)
        # if len(input_data)>1000:
        #     break
        # print(csv_data[3][0])

        
    # folder_simu_list = os.listdir(folder_path+'simu/')
    # print(f'simu_data_size={len(folder_simu_list)}')
    # for name in folder_simu_list:
    #     csv_data=pd.read_csv(folder_path+'simu/'+name,header=None)
    #     input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
    #     output_data.append(csv_data[3][0])
    return input_data,output_data

def plot_hist_PR(path_folder):


    # 生成隨機數據，這裡假設我們有 1000 個樣本
    input_data,output_data=load_data_PR(path_folder)
    filtered_data = [x for x in output_data if 60 <= x <= 100]

# 計算篩選後數據的個數
    count = len(filtered_data)

    print("介於1到3之間的數據個數:", count/40)
    # print(output_data[0])
    # 畫出數值分布圖
    plt.figure(figsize=(14, 6))
    plt.hist(output_data, bins=50, edgecolor='black')  # 使用 30 個柱子
    # plt.title('Training Dataset with Simulation Dataset')
    # plt.title('GT Distribution in Training Heart Rate Dataset', fontsize=18)
    plt.title('GT Distribution in Testing Heart Rate Dataset', fontsize=18)
    
    plt.xlabel('Value(BPM)', fontsize=16)
    plt.ylabel('Frequency', fontsize=16)
    # plt.grid(True)
    plt.show()
def load_data_RR(path_folder,obj_folder):
    # with open('./dataset_split.json', "r") as f:
    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
    object_folder=json_split[obj_folder]
    output_data=[]
    for name in object_folder:
        # print(path_folder+name+'/'+name+'_gt_result.csv')
        csv_data=pd.read_csv(path_folder+name+'/'+name+'_gt_result.csv',header=None)
        # print(list(csv_data[0])[0])
        # input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        for i in list(csv_data[0])[-120:]:
            output_data.append(i)
    return output_data
    pass
def plot_hist_RR(path_folder,obj_folder):


    # 生成隨機數據，這裡假設我們有 1000 個樣本
    output_data=load_data_RR(path_folder,obj_folder)
    # print(output_data[0])
    # 畫出數值分布圖
    plt.figure(figsize=(10, 6))
    plt.hist(output_data, bins=60, edgecolor='black')  # 使用 30 個柱子
    plt.title('GT Breath Distribution in Testing Dataset')
    plt.xlabel('Value(BPM)')
    plt.ylabel('Frequency')
    # plt.grid(True)
    plt.show()
if __name__ == '__main__':

    path_folder='./deeplearning/dataset_10s/'
    plot_hist_PR(path_folder)

    # path_folder='./result_gt/'
    # plot_hist_RR(path_folder,'val')