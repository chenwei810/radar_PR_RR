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
import detect_face
face_width_real_world = 13.9
lepton_camera_focal_length = 610.5

def Distance_Estimation(focalLength=lepton_camera_focal_length, real_face_width=face_width_real_world, img_face_width=1):
    return real_face_width*focalLength/img_face_width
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
def main(thermal_path,radar_path,polar_path,name,object_folder):
    thermal_data_csv = read_csv.read_RawData(thermal_path)
    frame_thermal_raw = np.array(np.reshape(
        thermal_data_csv[0], (120, 160)), dtype='uint16')
    # if 'mask' in radar_path or '0326' in radar_path  or '0514' in radar_path:
    #     pass
    # else:
    #     frame_thermal_raw = np.rot90(frame_thermal_raw, 2)
    # if '0' in radar_path.split('_')[2]:
    #                 frame_thermal_raw = np.rot90(frame_thermal_raw, 2)
    # else:
    #     pass
    if 'mask' in radar_path or '0326' in radar_path or '0514' in radar_path or 'tmp' in radar_path:
        # 這些特例名稱不進行旋轉
        pass
    else:
        parts = radar_path.split('_')

        # 如果名稱包含 `_l`，進一步檢查結構
        if '_l' in radar_path or '_h' in radar_path:
            if len(parts) > 2 and parts[1] == '0' and parts[2] == '0':  # 坐著的情況
                frame_thermal_raw = np.rot90(frame_thermal_raw, 2)
        else:
            # 如果不包含 `_l`，執行原來的條件
            frame_thermal_raw = np.rot90(frame_thermal_raw, 2)
            
    frame_thermal_resize = cv2.resize(
        frame_thermal_raw, (640, 480), interpolation=cv2.INTER_AREA)
    frame_thermal_normalize = cv2.normalize(
        frame_thermal_resize, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    gray_three_channel = cv2.cvtColor(
        frame_thermal_normalize, cv2.COLOR_GRAY2BGR)
    rects = detect_face.detect_thermal(gray_three_channel)
    if not rects:
        print('no thermal face detect')
    else:
        thermal_detect_roi = rects[0][0], rects[0][1], rects[0][2], rects[0][3]
    distance_thermal = Distance_Estimation(
                img_face_width=thermal_detect_roi[2]*0.9)
    
    cv2.rectangle(gray_three_channel, (thermal_detect_roi[0], thermal_detect_roi[1]),
                      (thermal_detect_roi[0] + thermal_detect_roi[2], thermal_detect_roi[1] + thermal_detect_roi[3]),
                      (0, 255, 0), 2)
    # Display the thermal image with ROI
    cv2.imshow('Thermal Image with ROI', gray_three_channel)
    cv2.waitKey(15000)  # Wait for a key press to close the image window
    cv2.destroyAllWindows()

    # print(distance_thermal)


    radar_data_raw=read_radar_data(radar_path)
    polar_data=pd.read_csv(polar_path,header=None)[1]
    # print(list(polar_data))
    radar_extract_phase_0=signal_process.radar_extract_phase()
    radar_extract_phase_1=signal_process.radar_extract_phase()
    radar_extract_phase_2=signal_process.radar_extract_phase()
    # print(len(radar_data_raw))
    radar_data_phase_0=[]
    radar_data_phase_1=[]
    radar_data_phase_2=[]
    radar_data_0=[]
    radar_data_1=[]
    radar_data_2=[]
    radar_data_phase_dis_nor_0_list=[]
    radar_data_phase_dis_nor_1_list=[]
    radar_data_phase_dis_nor_2_list=[]
    for i in range(len(radar_data_raw[0])):
        # print(i)
        radar_data_0.append(radar_data_raw[0][i])
        radar_data_1.append(radar_data_raw[1][i])
        radar_data_2.append(radar_data_raw[2][i])
        if len(radar_data_0)>20:
            del radar_data_0[0]
            del radar_data_1[0]
            del radar_data_2[0]
        try:
            radar_data_phase_0=radar_extract_phase_0.update(radar_data_0,distance_thermal)
            radar_data_phase_1=radar_extract_phase_1.update(radar_data_1,distance_thermal)
            radar_data_phase_2=radar_extract_phase_2.update(radar_data_2,distance_thermal)
        except:
            print('error')
            pass
        # print(len(radar_data_phase_0))
        if len(radar_data_phase_0)>=10*20+1:
            if i%20==3:
                radar_data_phase_fil_0=filter.butter_bandpass_filter(radar_data_phase_0, 1, 2.5, 20, 8)
                radar_data_phase_fil_1=filter.butter_bandpass_filter(radar_data_phase_1, 1, 2.5, 20, 8)
                radar_data_phase_fil_2=filter.butter_bandpass_filter(radar_data_phase_2, 1, 2.5, 20, 8)
                radar_data_phase_dis_nor_0_list.append(signal_process.z_score(radar_data_phase_fil_0[-10*20:]))
                radar_data_phase_dis_nor_1_list.append(signal_process.z_score(radar_data_phase_fil_1[-10*20:]))
                radar_data_phase_dis_nor_2_list.append(signal_process.z_score(radar_data_phase_fil_2[-10*20:]))
                # print('in')
    # print(len(radar_data_phase_dis_nor_0_list[0]))
    for i in range(len(radar_data_phase_dis_nor_0_list)):
        data = list(zip_longest(radar_data_phase_dis_nor_0_list[i],radar_data_phase_dis_nor_1_list[i],radar_data_phase_dis_nor_2_list[i],[list(polar_data)[10+i]] , fillvalue=None))
        df = pd.DataFrame(data)

        # 寫入 CSV 文件
        df.to_csv(f'./deeplearning/dataset_10s/{object_folder}/{name}_{i}.csv', index=False,header=False)
    # plt.plot(radar_data_phase_0)
    # plt.plot(radar_data_phase_1)
    # plt.plot(radar_data_phase_2)
    # plt.show()
    # plt.legend()
    # plt.savefig(f'./training_data_wave_pic/{name}.png')
    pass

if __name__ == '__main__':
    # path_folder='D:/radar_dataset/'
    path_folder='D:/new_wei_radar_dataset/'
    # path_folder='D:/new_wei_radar_dataset/'
    # path_folder='D:/hsp_radar_thermal_dataset/'

    folder_list = os.listdir(path_folder)
    folder_list_filter=[]
    start_time=time.time()
    ready_queue=Queue()
    runing_queue=Queue()

    # with open('./dataset_split.json', "r") as f:
    #     json_split = json.load(f)
    # object_folder='train'
    # val_dataset=json_split['val']
    # print(val_dataset)
    # for name in folder_list:
    #     if 'tirr' in name or 'side' in name or 'bed' in name or '0326_0' in name or 'nomask' in name:  
    #         pass
    #     else:
    #         # exit_flag=0
    #         # for i in val_dataset:
    #         #     if i in name:
    #         #         exit_flag=1
            
    #         if ''in name :
    #             folder_list_filter.append(name)
    
    
    # with open('./dataset_split_thesis.json', "r") as f:
    with open('./new_dataset_split.json', "r") as f:
        json_split = json.load(f)
    object_folder='train'
    shutil.rmtree(f'./deeplearning/dataset_10s/{object_folder}')
    os.mkdir(f'./deeplearning/dataset_10s/{object_folder}')
    folder_list_filter=json_split[object_folder]
    # print(folder_list_filter)
    # folder_list_filter=['Sub_run_1_0','Sub_run_2_0','Sub_run_3_0']
    for name in folder_list_filter:
        print(name)
        thermal_list=glob.glob(os.path.join(path_folder+name, "*thermal*"))
        polar_list=glob.glob(os.path.join(path_folder+name, "*polar*"))
        radar_list=glob.glob(os.path.join(path_folder+name, "*radar*"))
        # main(thermal_list[0],radar_list[0],polar_list[0],name,object_folder)
        a=Process(target=main, args=(thermal_list[0],radar_list[0],polar_list[0],name,object_folder,))
        # # processes.append(a)
        ready_queue.put(a)


    object_folder='val'
    shutil.rmtree(f'./deeplearning/dataset_10s/{object_folder}')
    os.mkdir(f'./deeplearning/dataset_10s/{object_folder}')
    folder_list_filter=json_split[object_folder]
    print(folder_list_filter)
    for name in folder_list_filter:
        print(name)
        thermal_list=glob.glob(os.path.join(path_folder+name, "*thermal*"))
        polar_list=glob.glob(os.path.join(path_folder+name, "*polar*"))
        radar_list=glob.glob(os.path.join(path_folder+name, "*radar*"))
        # main(thermal_list[0],radar_list[0],polar_list[0],name,object_folder)
        a=Process(target=main, args=(thermal_list[0],radar_list[0],polar_list[0],name,object_folder,))
        # # processes.append(a)
        ready_queue.put(a)

    object_folder='run'
    shutil.rmtree(f'./deeplearning/dataset_10s/{object_folder}')
    os.mkdir(f'./deeplearning/dataset_10s/{object_folder}')
    folder_list_filter=json_split[object_folder]
    print(folder_list_filter)
    for name in folder_list_filter:
        print(name)
        thermal_list=glob.glob(os.path.join(path_folder+name, "*thermal*"))
        polar_list=glob.glob(os.path.join(path_folder+name, "*polar*"))
        radar_list=glob.glob(os.path.join(path_folder+name, "*radar*"))
        a=Process(target=main, args=(thermal_list[0],radar_list[0],polar_list[0],name,object_folder,))
        ready_queue.put(a)

    for limit in range(7):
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
    print(f'total proccess time={time.time()-start_time}')