import matplotlib.pyplot as plt
import sys
import pandas as pd
import time
import numpy as np
import os
import glob
from multiprocessing import Process, Manager
from queue import Queue
from itertools import zip_longest
import shutil
sys.path.append('./code/')
import signal_process
import filter
def main(bpm):
    radar_data_simu_nor_0_list=[]
    radar_data_simu_nor_1_list=[]
    radar_data_simu_nor_2_list=[]
    gt_data_list=[]
    # 设置参数
    sample_rate = 20  # 采样率 (Hz)
    frequency = 1  # 频率 (Hz)
    duration = 20  # 时长 (s)
    num_samples = int(sample_rate * duration)  # 总采样点数
    times = np.linspace(0, duration, num_samples)  # 时间轴



    # radar_data_phase_fil_0=filter.butter_bandpass_filter(noisy_signal_channel_1, 0.8, 3, 20, 2)
    # radar_data_phase_fil_1=filter.butter_bandpass_filter(noisy_signal_channel_2, 0.8, 3, 20, 2)
    # radar_data_phase_fil_2=filter.butter_bandpass_filter(noisy_signal_channel_3, 0.8, 3, 20, 2)
    
    # plt.plot(signal_process.normalization_PR(radar_data_phase_fil_0)[-200:])
    # plt.plot(signal_process.normalization_PR(radar_data_phase_fil_1)[-200:])
    # print(len(signal_process.normalization_PR(noisy_signal_channel_3)))
    # plt.plot(signal_process.normalization_PR(noisy_signal_channel_3))
    # plt.show()
    
    # signal_channel_1 = (np.random.random()+0.5)*np.sin(2 * np.pi * (bpm/60) * times)
    # signal_channel_2 = (np.random.random()+0.5)*np.cos(2 * np.pi * (bpm/60) * times)
    # signal_channel_3 = (np.random.random()+0.5)*np.sin(2 * np.pi * (bpm/60) * times + np.pi / 4)  # 信号相位偏移
    for noise in range(5,35,1):
        # for time in range(5):
        for time in range(6):
            noise_intensity = np.random.random()*(noise/10)  # 噪声强度
            noise_channel_1 = np.random.normal(scale=np.random.random()*(noise/10), size=num_samples)
            noise_channel_2 = np.random.normal(scale=np.random.random()*(noise/10), size=num_samples)
            noise_channel_3 = np.random.normal(scale=np.random.random()*(noise/10), size=num_samples)

            # 合成信号
            noisy_signal_channel_1 = 1*np.sin(2 * np.pi * (bpm/60) * times) + noise_channel_1
            noisy_signal_channel_2 = 1*np.sin(2 * np.pi * (bpm/60) * times) + noise_channel_2
            # noisy_signal_channel_3 = 1*np.sin(2 * np.pi * (bpm/60) * times) + noise_channel_3
            noisy_signal_channel_3 = np.sin(2 * np.pi * (bpm / 60) * times + np.pi / 4) + np.random.normal(scale=noise_intensity, size=num_samples)
            # noisy_signal_channel_1 = np.sin(2 * np.pi * (bpm/60) * times) + noise_channel_1
            # noisy_signal_channel_2 = np.cos(2 * np.pi * (bpm/60) * times) + noise_channel_2
            # noisy_signal_channel_3 = np.sin(2 * np.pi * (bpm/60) * times + np.pi / 4) + noise_channel_3
            # print(len(noisy_signal_channel_3))
            noisy_signal_channel_fil_1=filter.butter_bandpass_filter(noisy_signal_channel_1, 0.9, 2.5, 20, 8)
            noisy_signal_channel_fil_2=filter.butter_bandpass_filter(noisy_signal_channel_2, 0.9, 2.5, 20, 8)
            noisy_signal_channel_fil_3=filter.butter_bandpass_filter(noisy_signal_channel_3, 0.9, 2.5, 20, 8)
            radar_data_simu_nor_0_list.append(signal_process.z_score(noisy_signal_channel_fil_1[-200:]))
            radar_data_simu_nor_1_list.append(signal_process.z_score(noisy_signal_channel_fil_2[-200:]))
            radar_data_simu_nor_2_list.append(signal_process.z_score(noisy_signal_channel_fil_3[-200:]))
            gt_data_list.append(bpm)
                # print(len(radar_data_simu_nor_0_list[0]))
    for i in range(len(radar_data_simu_nor_0_list)):
        data = list(zip_longest(radar_data_simu_nor_0_list[i],radar_data_simu_nor_1_list[i],radar_data_simu_nor_2_list[i],[gt_data_list[i]], fillvalue=None))

        # 轉換為 DataFrame
        # print(radar_data_phase_fil[i*20:200+i*20])
        # print(list(polar_data)[10+i])
        df = pd.DataFrame(data)

        # 寫入 CSV 文件
        df.to_csv(f'./deeplearning/dataset_10s/simu/simu_{i}_{gt_data_list[i]}.csv', index=False,header=False)
if __name__ == '__main__':
    # main(60)
    shutil.rmtree(f'./deeplearning/dataset_10s/simu')
    os.mkdir(f'./deeplearning/dataset_10s/simu')
    start_time=time.time()
    ready_queue=Queue()
    runing_queue=Queue()
    for bpm in range(54,150,1):
    # for bpm in range(48,150,1):
        # if bpm>70 and bpm<90:
        #     continue
        a=Process(target=main, args=(bpm,))
        # processes.append(a)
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