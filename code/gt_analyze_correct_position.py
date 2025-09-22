import os
from multiprocessing import Process
import numpy as np
import glob
from queue import Queue
import matplotlib.pyplot as plt
import filter
import signal_process
import pandas as pd
import csv
from scipy.signal import find_peaks
def main(mode='offline', gt_path='', name='',display_on=0,correct_position=[]):
    print(name)
    exitflag = False
    thermal_cnt = 0
    # plt.ion()
    RR1_signal = []
    RR1_signal_display = [0 for i in range(100)]
    RR1_peak_points = correct_position
    RR1_result = 0
    RR1_data_NOR = [0]
    RR1_data_FIR = [0]
    RR1_data_MA = [0]
    RR1_crossing = 0
    RR1_data_RAW=pd.read_csv(gt_path,header=None)[2]
    result_path = './result_gt/'+name+'/'
    if not os.path.isdir(result_path):
        os.makedirs(result_path)
    fp_result = open(result_path+name+'_gt_result.csv', 'w', newline='')
    fp_result_writer = csv.writer(fp_result)

    revise_RR1=signal_process.revise_GT()
    RR1_data_RAW_process=[]
    for i in range(len(RR1_data_RAW)):
        if i%1==0:
            RR1_data_RAW_process.append(RR1_data_RAW[i])
        # RR1_data_RAW_process.append(RR1_data_RAW[i])
    
    RR1_data_dis=[]
    RR1_data_RAW_process=filter.butter_bandpass_filter(RR1_data_RAW_process, 0.03, 0.8, 10, 4)
    if '' in name:
        RR1_peak_points, _ = find_peaks(RR1_data_RAW_process,distance=5,height=-1)
    else:
        RR1_peak_points, _ = find_peaks(RR1_data_RAW_process,distance=15,height=0)
    RR1_peak_points=list(RR1_peak_points)
    # print(RR1_peak_points)
    for i in range(len(correct_position)):
        if correct_position[i]>0:
            RR1_peak_points.append(correct_position[i])
        else:
            try:
                index=RR1_peak_points.index(abs(correct_position[i]))
                del RR1_peak_points[index]
            except:
                for j in range(-5,6,1):
                    try:
                        index=RR1_peak_points.index(abs(correct_position[i])+j)
                        del RR1_peak_points[index]
                        break
                    except:
                        pass
    thermal_cnt=0
    now_position=0
    end=0
    RR1_peak_points=sorted(RR1_peak_points)
    print(RR1_peak_points)
    RR1_result_list=[]
    for thermal_cnt in range(len(RR1_data_RAW_process)):
        if RR1_peak_points[now_position]<thermal_cnt:
            if end==0:
                RR1_result = revise_RR1.detect(1)
            else:
                RR1_result = revise_RR1.detect(0)
            if now_position<len(RR1_peak_points)-1:
                now_position+=1
            else:
                end=1
        else:
            RR1_result = revise_RR1.detect(0)
        if thermal_cnt%10==0:
            if 'realtime' in gt_path:
                if thermal_cnt>1400:
                    pass
                else:

                    RR1_result_list.append(RR1_result)
                    fp_result_writer.writerow([f'{RR1_result:.2f}'])
            else:
                RR1_result_list.append(RR1_result)
                fp_result_writer.writerow([f'{RR1_result:.2f}'])
    # print(len(RR1_data_dis))
    if display_on==1:
        # plt.title(name)
        plt.figure(figsize=(6,4))
        plt.title('Respiration Rate (Vernier)')
        # plt.plot(RR1_result_list)
        plt.plot([i for i in range(len(RR1_data_RAW_process))],RR1_data_RAW_process,label='Vernier Raw Data')
        plt.ylabel('N')
        plt.xlabel('Times(s)')
        plt.plot(RR1_peak_points[0],RR1_data_RAW_process[RR1_peak_points[0]],marker='x',color='r',label='Peaks')
        for i in range(len(RR1_peak_points)):
            plt.plot(RR1_peak_points[i],RR1_data_RAW_process[RR1_peak_points[i]],marker='x',color='r')
        plt.legend()
        plt.show()
def display( gt_path=''):
    RR1_data_RAW=pd.read_csv(gt_path,header=None)[2]
    RR1_data_RAW_process=[]
    for i in range(len(RR1_data_RAW)):
        if i%20==0:
            RR1_data_RAW_process.append(RR1_data_RAW[i])
    plt.plot(RR1_data_RAW_process)
    plt.show()
if __name__ == '__main__':
    path_folder='D:/陳威論文資料集/wc_radar_dataset/'
    folder_list = os.listdir(path_folder)
    folder_list_filter=[]
    for name in folder_list:

        if 'Sub_1_0_l1' in name:
            folder_list_filter.append(name)
    # print(folder_list_filter)
    revise_csv=open('./revise_wc_radar_RR.csv')
    reader = csv.reader(revise_csv, delimiter="\t")
    revise_list=[]
    for i in reader:
        temp=[]
        temp_sp=i[0].split(',')
        # print(temp_sp)
        temp.append(temp_sp[0])
        for i in range(len(temp_sp[1:])):
            try:
                temp.append(int(temp_sp[i+1]))
            except:
                pass
        revise_list.append(temp)
    # print(revise_list)
    for name in folder_list_filter:
        RR_list=glob.glob(os.path.join(path_folder+name, "*ekg*"))

        # main(radar_list,PR_list,name)
        # display(RR_list[0])
        countinue_cnt=0
        for revise_temp in revise_list:
            if name in revise_temp:
                break
            countinue_cnt+=1
        # print(revise_temp)
        if countinue_cnt<len(revise_list):
            main('offline',RR_list[0],name,1,revise_temp[1:])
        else:
            print(f'{name}  pass')
        # Process(target=main, args=('offline',RR_list[0],name,0,revise_temp[1:])).start()
    pass