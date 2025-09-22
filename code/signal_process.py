import cv2
from sklearn import preprocessing
import numpy as np
from sklearn.preprocessing import StandardScaler
from numba import jit
import time
import sys
import pandas as pd
from scipy.interpolate import interp1d
import filter
from numba import jit
from scipy.signal import find_peaks
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from scipy import signal
@jit(nopython=True)
def phase_select_max(img_b, img_g, img_r, img_h, img_s, img_v, mask, column_list, row_list):

    for c in column_list:
        for r in row_list:
            if(img_b[c, r] > 20 and img_g[c, r] > 40 and img_r[c, r] > 95 and img_r[c, r] > img_b[c, r] and img_r[c, r] > img_g[c, r] and abs(img_r[c, r]-img_g[c, r]) > 5 and img_h[c, r] >= 0 and img_h[c, r] <= 50 and img_s[c, r] >= 30 and img_v[c, r] >= 30):
                mask[c, r] = 255
    return mask
@jit(nopython=True)
def find_max_loc(fft_data_amp,start,rang):
    diff_list=[]
    for i in range(rang):
        max_val=-9999
        min_val=99999
        for j in range(len(fft_data_amp)):
            if fft_data_amp[j][i+start]>max_val:
                max_val=fft_data_amp[j][i+start]
            if fft_data_amp[j][i+start]<min_val:
                min_val=fft_data_amp[j][i+start]
        diff_list.append(max_val-min_val)
    return diff_list
@jit(nopython=True)
def find_max_loc_val(fft_data_amp,start,rang):
    diff_list=[]
    for i in range(rang):
        max_val=-9999
        for j in range(len(fft_data_amp)):
            if fft_data_amp[j][i+start]>max_val:
                max_val=fft_data_amp[j][i+start]
        diff_list.append(max_val)
    return diff_list
normalization_buffer_size_PR=5
np.set_printoptions(threshold=sys.maxsize)
# @jit(nopython=True)
def MA_GT(data):
    RR_size=4
    data_result=[]
    for i in range(len(data)):
        if i>0:
            if i <RR_size:
                data_result.append(np.mean(data[:i])/i)
            else:
                data_result.append(np.mean(data[i-RR_size:i])/RR_size)
    return data_result
def data_fillnan(data,kind):
    # kind='linear' or 'quadratic'
    data = np.array(data)
    new_list=[np.nan for i in range(len(data))]
    new_list[0]=data[0]
    for i in range(1,len(new_list),1):
        if data[i]==data[i-1]:
            new_list[i]=np.nan
        else:
            new_list[i]=data[i]
    # print(new_list)
    # 找到非空缺值的索引和对应的值
    known_indices = [i for i, x in enumerate(new_list) if not np.isnan(x)]
    known_values = [x for x in new_list if not np.isnan(x)]

    # 创建插值函数
    interp_func = interp1d(known_indices, known_values, kind=kind, fill_value='extrapolate')

    # 生成新的列表，填充空缺
    filled_list = [interp_func(i) if np.isnan(x) else x for i, x in enumerate(new_list)]
    for i in range(len(filled_list)):
        filled_list[i]=float(filled_list[i])
    # print("原始列表:", new_list)
    # print("填充后的列表:", type(filled_list[1]))
    # print("填充后的列表:", float(filled_list[1]))
    return filled_list
def data_expand(target_amount,data,kind):
    # kind='linear' or 'quadratic'
    data = np.array(data)
    new_list=[np.nan for i in range(target_amount)]
    diff=len(data)/len(new_list)
    original_count=1
    new_list[0]=data[0]
    for i in range(len(new_list)):
        if i/original_count>=1/diff:
            new_list[i]=data[original_count]
            original_count+=1
    # print(new_list)
    # 找到非空缺值的索引和对应的值
    known_indices = [i for i, x in enumerate(new_list) if not np.isnan(x)]
    known_values = [x for x in new_list if not np.isnan(x)]

    # 创建插值函数
    interp_func = interp1d(known_indices, known_values, kind=kind, fill_value='extrapolate')

    # 生成新的列表，填充空缺
    filled_list = [interp_func(i) if np.isnan(x) else x for i, x in enumerate(new_list)]
    for i in range(len(filled_list)):
        filled_list[i]=float(filled_list[i])
    # print("原始列表:", new_list)
    # print("填充后的列表:", type(filled_list[1]))
    # print("填充后的列表:", float(filled_list[1]))
    return filled_list
# class radar_extract_phase:
#     def __init__(self):
#         self.fft_data_real=[]
#         self.fft_data_imag=[]
#         self.fft_data_amp=[]
#         self.fft_data_amp_diff=[]
#         self.angle_fft=[]
#         self.low_distance=0
#         self.low_distance_list=[]
#         self.max_loc=0
#         self.sec_max_loc=0
#         self.kal_max_loc=0
#         self.kalman_filter=filter.kalman(20,20,0.1,4)
#         # plt.ion()
#         pass

#     # def spike_removal(self, angle_fft_last):
#     #     if len(angle_fft_last) > 2:
#     #         # 第一階段：處理大幅突波
#     #         threshold1 = 1.2
#     #         for i in range(1, len(angle_fft_last)-1):
#     #             if abs(angle_fft_last[i]) > threshold1:
#     #                 angle_fft_last[i] = (angle_fft_last[i-1] + angle_fft_last[i+1]) / 2
            
#     #         # 第二階段：處理小幅突波
#     #         threshold2 = 1.0
#     #         window_size = 3
#     #         for i in range(1, len(angle_fft_last)-1):
#     #             # 計算局部標準差
#     #             start_idx = max(0, i-window_size)
#     #             end_idx = min(len(angle_fft_last), i+window_size+1)
#     #             local_std = np.std(angle_fft_last[start_idx:end_idx])
                
#     #             # 檢測局部突波
#     #             local_mean = np.mean([angle_fft_last[i-1], angle_fft_last[i+1]])
#     #             if abs(angle_fft_last[i] - local_mean) > threshold2 * local_std:
#     #                 # 使用中值濾波處理
#     #                 angle_fft_last[i] = np.median([
#     #                     angle_fft_last[i-1],
#     #                     angle_fft_last[i],
#     #                     angle_fft_last[i+1]
#     #                 ])
        
#     #     return angle_fft_last
#     def update(self,data,distance):
#         radar_fft=np.fft.fft(data[-1][12:])
#         real_part = np.real(radar_fft)
#         real_part[0]=0
#         real_part[1]=0
#         real_part[2]=0
#         imag_part = np.imag(radar_fft)
#         imag_part[0]=0
#         imag_part[1]=0
#         imag_part[2]=0
#         # self.fft_data_real.append(real_part)
#         # self.fft_data_imag.append(imag_part)
#         # start_time=time.time()
#         self.fft_data_amp.append(np.abs(radar_fft))
#         self.angle_fft.append(np.arctan2(real_part, imag_part))
#         diff_list=[]
#         if len(self.fft_data_amp)>400:
#             del self.fft_data_amp[0]
#             del self.angle_fft[0]
#         if distance==0:
#             if len(self.fft_data_amp)>200:
#                 diff_list=find_max_loc_val(self.fft_data_amp[-200:],np.min(self.low_distance_list)-2,5)
#                 self.max_loc=np.argmax(diff_list[:])+np.min(self.low_distance_list)-2

#                 diff_list=find_max_loc(self.fft_data_amp[-200:],15,40)
#                 self.low_distance_list.append(np.argmax(diff_list[:])+15)
#             else:
#                 # self.kalman_filter.p_last=self.max_loc
#                 # self.kalman_filter.x_last=self.max_loc
#                 diff_list=find_max_loc(self.fft_data_amp,10,40)
#                 self.max_loc=np.argmax(diff_list[:])+10
#                 if len(self.fft_data_amp)>20:
#                     self.low_distance_list.append(np.argmax(diff_list[:])+10)
#         elif distance>0:
#             if len(self.fft_data_amp)>300:
#                 diff_list=find_max_loc_val(self.fft_data_amp[:],np.min(self.low_distance_list)-2,5)
#                 self.max_loc=np.argmax(diff_list[:])+np.min(self.low_distance_list)-2
#             else:
#                 diff_list=find_max_loc(self.fft_data_amp[:],int(distance/3.75)-8,16)
#                 self.max_loc=np.argmax(diff_list[:])+int(distance/3.75)-8
#                 if len(self.fft_data_amp)>20:
#                     self.low_distance_list.append(np.argmax(diff_list[:])+int(distance/3.75)-8)
#         else:
#             # diff_list=find_max_loc_val(self.fft_data_amp[-200:],np.min(self.low_distance_list)-2,5)
#             self.max_loc=18
#             pass
#         angle_fft_last=np.array(self.angle_fft)[:,self.max_loc]
#         angle_fft_last=np.unwrap(angle_fft_last)
#         # 突波處理
#         if len(angle_fft_last) > 2:
#             threshold = 1.1
#             for i in range(1, len(angle_fft_last)-1):
#                 if abs(angle_fft_last[i]) > threshold:
#                     angle_fft_last[i] = (angle_fft_last[i-1] + angle_fft_last[i+1]) / 2
#         # angle_fft_last = self.spike_removal(angle_fft_last)

#         angle_fft_last2=[]
#         try:
#             for i in range(1,len(angle_fft_last),1):
#                 angle_fft_last2.append(angle_fft_last[i]-angle_fft_last[i-1])
#         except:
#             print('order1 error')
        
#         angle_fft_last_ma=np.array(angle_fft_last2)
        

        
#         if angle_fft_last_ma==[]:
#             return [0]
#         return angle_fft_last_ma

class radar_extract_phase:
    def __init__(self, sensitivity_threshold=0.00):  # 添加敏感度阈值参数，默认值0.0
        self.sensitivity_threshold = sensitivity_threshold  # 保存敏感度阈值
        self.fft_data_real = []
        self.fft_data_imag = []
        self.fft_data_amp = []
        self.fft_data_amp_diff = []
        self.angle_fft = []
        self.low_distance = 0
        self.low_distance_list = []
        self.max_loc = 0
        self.sec_max_loc = 0
        self.kal_max_loc = 0
        self.kalman_filter = filter.kalman(20, 20, 0.1, 4)
        # plt.ion()
        pass

    # def spike_removal(self, angle_fft_last):
    #     if len(angle_fft_last) > 2:
    #         # 第一階段：處理大幅突波
    #         threshold1 = 1.2
    #         for i in range(1, len(angle_fft_last)-1):
    #             if abs(angle_fft_last[i]) > threshold1:
    #                 angle_fft_last[i] = (angle_fft_last[i-1] + angle_fft_last[i+1]) / 2
            
    #         # 第二階段：處理小幅突波
    #         threshold2 = 1.0
    #         window_size = 3
    #         for i in range(1, len(angle_fft_last)-1):
    #             # 計算局部標準差
    #             start_idx = max(0, i-window_size)
    #             end_idx = min(len(angle_fft_last), i+window_size+1)
    #             local_std = np.std(angle_fft_last[start_idx:end_idx])
                
    #             # 檢測局部突波
    #             local_mean = np.mean([angle_fft_last[i-1], angle_fft_last[i+1]])
    #             if abs(angle_fft_last[i] - local_mean) > threshold2 * local_std:
    #                 # 使用中值濾波處理
    #                 angle_fft_last[i] = np.median([
    #                     angle_fft_last[i-1],
    #                     angle_fft_last[i],
    #                     angle_fft_last[i+1]
    #                 ])
        
    #     return angle_fft_last
    def update(self, data, distance):
        radar_fft = np.fft.fft(data[-1][12:])
        real_part = np.real(radar_fft)
        real_part[0] = 0
        real_part[1] = 0
        real_part[2] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0] = 0
        imag_part[1] = 0
        imag_part[2] = 0
        # self.fft_data_real.append(real_part)
        # self.fft_data_imag.append(imag_part)
        # start_time=time.time()
        self.fft_data_amp.append(np.abs(radar_fft))
        self.angle_fft.append(np.arctan2(real_part, imag_part))
        diff_list = []
        if len(self.fft_data_amp) > 400:
            del self.fft_data_amp[0]
            del self.angle_fft[0]
        if distance == 0:
            if len(self.fft_data_amp) > 200:
                diff_list = find_max_loc_val(self.fft_data_amp[-200:], np.min(self.low_distance_list)-2, 5)
                self.max_loc = np.argmax(diff_list[:]) + np.min(self.low_distance_list) - 2

                diff_list = find_max_loc(self.fft_data_amp[-200:], 15, 40)
                self.low_distance_list.append(np.argmax(diff_list[:]) + 15)
            else:
                # self.kalman_filter.p_last=self.max_loc
                # self.kalman_filter.x_last=self.max_loc
                diff_list = find_max_loc(self.fft_data_amp, 10, 40)
                self.max_loc = np.argmax(diff_list[:]) + 10
                if len(self.fft_data_amp) > 20:
                    self.low_distance_list.append(np.argmax(diff_list[:]) + 10)
        elif distance > 0:
            if len(self.fft_data_amp) > 300:
                diff_list = find_max_loc_val(self.fft_data_amp[:], np.min(self.low_distance_list)-2, 5)
                self.max_loc = np.argmax(diff_list[:]) + np.min(self.low_distance_list) - 2
            else:
                diff_list = find_max_loc(self.fft_data_amp[:], int(distance/3.75)-8, 16)
                self.max_loc = np.argmax(diff_list[:]) + int(distance/3.75) - 8
                if len(self.fft_data_amp) > 20:
                    self.low_distance_list.append(np.argmax(diff_list[:]) + int(distance/3.75) - 8)
        else:
            # diff_list=find_max_loc_val(self.fft_data_amp[-200:],np.min(self.low_distance_list)-2,5)
            self.max_loc = 18
            pass
        angle_fft_last = np.array(self.angle_fft)[:, self.max_loc]
        angle_fft_last = np.unwrap(angle_fft_last)
        # 突波處理
        if len(angle_fft_last) > 2:
            threshold = 1.1 #threshold = 1.1
            for i in range(1, len(angle_fft_last)-1):
                if abs(angle_fft_last[i]) > threshold:
                    angle_fft_last[i] = (angle_fft_last[i-1] + angle_fft_last[i+1]) / 2
        # angle_fft_last = self.spike_removal(angle_fft_last)

        angle_fft_last2 = []
        try:
            for i in range(1, len(angle_fft_last), 1):
                diff = angle_fft_last[i] - angle_fft_last[i-1]
                # 应用敏感度阈值
                if abs(diff) < self.sensitivity_threshold:
                    angle_fft_last2.append(0)  # 低于阈值的变化视为零
                else:
                    angle_fft_last2.append(diff)  # 保留高于阈值的变化
        except:
            print('order1 error')
        
        angle_fft_last_ma = np.array(angle_fft_last2)
        
        if angle_fft_last_ma.size == 0:
            return [0]
        return angle_fft_last_ma
class radar_extract_phase_three:
    def __init__(self):
        self.fft_data_real=[]
        self.fft_data_imag=[]
        self.fft_data_amp=[]
        self.fft_data_amp_diff=[]
        self.angle_fft=[]
        self.low_distance=0
        self.low_distance_list=[]
        self.max_loc=0
        self.sec_max_loc=0
        self.kal_max_loc=0
        self.kalman_filter=filter.kalman(20,20,0.1,4)
        # plt.ion()
        pass
    def update(self,data,distance):
        radar_fft=np.fft.fft(data[-1][12:])
        real_part = np.real(radar_fft)
        real_part[0]=0
        real_part[1]=0
        real_part[2]=0
        imag_part = np.imag(radar_fft)
        imag_part[0]=0
        imag_part[1]=0
        imag_part[2]=0
        # self.fft_data_real.append(real_part)
        # self.fft_data_imag.append(imag_part)
        # start_time=time.time()
        self.fft_data_amp.append(np.abs(radar_fft))
        self.angle_fft.append(np.arctan2(real_part, imag_part))
        diff_list=[]
        if len(self.fft_data_amp)>400:
            del self.fft_data_amp[0]
            del self.angle_fft[0]
        if distance==0:
            if len(self.fft_data_amp)>200:
                diff_list=find_max_loc_val(self.fft_data_amp[-200:],np.min(self.low_distance_list)-2,5)
                self.max_loc=np.argmax(diff_list[:])+np.min(self.low_distance_list)-2

                diff_list=find_max_loc(self.fft_data_amp[-200:],15,40)
                self.low_distance_list.append(np.argmax(diff_list[:])+15)
            else:
                # self.kalman_filter.p_last=self.max_loc
                # self.kalman_filter.x_last=self.max_loc
                diff_list=find_max_loc(self.fft_data_amp,10,40)
                self.max_loc=np.argmax(diff_list[:])+10
                if len(self.fft_data_amp)>20:
                    self.low_distance_list.append(np.argmax(diff_list[:])+10)
        else:
            if len(self.fft_data_amp)>300:
                diff_list=find_max_loc_val(self.fft_data_amp[:],np.min(self.low_distance_list)-2,5)
                self.max_loc=np.argmax(diff_list[:])+np.min(self.low_distance_list)-2
            else:
                diff_list=find_max_loc(self.fft_data_amp[:],int(distance/3.75)-8,16)
                self.max_loc=np.argmax(diff_list[:])+int(distance/3.75)-8
                if len(self.fft_data_amp)>20:
                    self.low_distance_list.append(np.argmax(diff_list[:])+int(distance/3.75)-8)
        # start_time=time.time()
        angle_fft_last_1=np.array(self.angle_fft)[:,self.max_loc]
        angle_fft_last_1=np.unwrap(angle_fft_last_1)
        angle_fft_last_2=np.array(self.angle_fft)[:,self.max_loc+1]
        angle_fft_last_2=np.unwrap(angle_fft_last_1)
        angle_fft_last_3=np.array(self.angle_fft)[:,self.max_loc-1]
        angle_fft_last_3=np.unwrap(angle_fft_last_1)
        angle_fft_last_1_diff=[]
        angle_fft_last_2_diff=[]
        angle_fft_last_3_diff=[]
        try:
            for i in range(1,len(angle_fft_last_1),1):
                angle_fft_last_1_diff.append(angle_fft_last_1[i]-angle_fft_last_1[i-1])
                angle_fft_last_2_diff.append(angle_fft_last_2[i]-angle_fft_last_2[i-1])
                angle_fft_last_3_diff.append(angle_fft_last_3[i]-angle_fft_last_3[i-1])
        except:
            print('order1 error')
        
        angle_fft_last_1_diff=np.array(angle_fft_last_1_diff)
        angle_fft_last_2_diff=np.array(angle_fft_last_2_diff)
        angle_fft_last_3_diff=np.array(angle_fft_last_3_diff)
        # print(time.time()-start_time)
        if angle_fft_last_1_diff==[]:
            return [0],[0],[0]
        return angle_fft_last_1_diff,angle_fft_last_2_diff,angle_fft_last_3_diff
class radar_extract_phase_new:
    def __init__(self):
        self.fft_data_real = []
        self.fft_data_imag = []
        self.fft_data_amp = []
        self.fft_data_amp_diff = []
        self.angle_fft = []
        self.low_distance = 0
        self.low_distance_list = []
        self.max_loc = 0
        self.sec_max_loc = 0
        self.kal_max_loc = 0
        self.kalman_filter = filter.kalman(20, 20, 0.1, 4)
        self.distance_history = []  # 新增：記錄距離歷史
        self.temporal_weights = []  # 新增：時間權重
        pass

    def update(self, data, distance):
        # FFT處理雷達數據
        radar_fft = np.fft.fft(data[-1][12:])
        real_part = np.real(radar_fft)
        real_part[0] = 0
        real_part[1] = 0
        real_part[2] = 0
        imag_part = np.imag(radar_fft)
        imag_part[0] = 0
        imag_part[1] = 0
        imag_part[2] = 0
        
        # 保存FFT數據
        self.fft_data_amp.append(np.abs(radar_fft))
        self.angle_fft.append(np.arctan2(real_part, imag_part))
        
        # 維護歷史數據長度
        if len(self.fft_data_amp) > 400:
            del self.fft_data_amp[0]
            del self.angle_fft[0]
        
        # 根據不同情況選擇距離索引
        if distance == 0:
            # 無先驗距離信息時，從FFT數據中尋找最佳距離索引
            if len(self.fft_data_amp) > 200:
                # 使用歷史資料中的最小值作為搜索起點
                diff_list = find_max_loc_val(self.fft_data_amp[-200:], np.min(self.low_distance_list)-2, 5)
                self.max_loc = np.argmax(diff_list[:]) + np.min(self.low_distance_list) - 2
                
                # 更新低距離列表
                diff_list = find_max_loc(self.fft_data_amp[-200:], 15, 40)
                self.max_loc_candidate = np.argmax(diff_list[:]) + 15
                self.low_distance_list.append(self.max_loc_candidate)
            else:
                # 初始化階段
                diff_list = find_max_loc(self.fft_data_amp, 10, 40)
                self.max_loc = np.argmax(diff_list[:]) + 10
                if len(self.fft_data_amp) > 20:
                    self.low_distance_list.append(self.max_loc)
        elif distance > 0:
            # 有先驗距離信息時
            if len(self.fft_data_amp) > 200:
                # 改進：使用加權搜索方法選擇最佳距離索引
                base_idx = int(distance / 3.75)  # 將物理距離轉換為索引
                search_start = max(5, base_idx - 8)  # 搜索範圍起點，避免過小
                search_range = 16  # 搜索範圍大小
                
                # 初始化權重列表
                weights = np.zeros(search_range)
                
                # 計算每個候選索引的權重
                for i in range(search_range):
                    idx = search_start + i
                    if idx >= len(self.fft_data_amp[0]):
                        continue
                    
                    # 計算當前幀的信號強度
                    current_strength = self.fft_data_amp[-1][idx]
                    
                    # 計算時間穩定性 (基於最近20個幀)
                    history_frames = min(20, len(self.fft_data_amp))
                    if history_frames > 1:
                        # 獲取歷史幀在該索引處的幅度值
                        values = []
                        for j in range(1, history_frames+1):
                            if idx < len(self.fft_data_amp[-j]):
                                values.append(self.fft_data_amp[-j][idx])
                        
                        if values:
                            # 時間穩定性 - 標準差越小，穩定性越高
                            temporal_stability = 1.0 / (1.0 + np.std(values))
                            # 結合當前強度和時間穩定性
                            weights[i] = current_strength * 0.7 + temporal_stability * 30
                        else:
                            weights[i] = current_strength
                    else:
                        weights[i] = current_strength
                
                # 選擇權重最高的索引
                best_idx = search_start + np.argmax(weights)
                
                # 應用卡爾曼濾波平滑索引變化
                filtered_idx = int(self.kalman_filter.update(best_idx))
                self.max_loc = filtered_idx
                
                # 更新低距離列表
                self.low_distance_list.append(self.max_loc)
                
                # 保持低距離列表長度合理
                if len(self.low_distance_list) > 100:
                    self.low_distance_list.pop(0)
            else:
                # 數據不足時的簡單逼近方法
                diff_list = find_max_loc(self.fft_data_amp[:], int(distance/3.75)-8, 16)
                self.max_loc = np.argmax(diff_list[:]) + int(distance/3.75) - 8
                if len(self.fft_data_amp) > 20:
                    self.low_distance_list.append(self.max_loc)
        else:
            # 特殊情況處理
            self.max_loc = 18  # 默認值
        
        # 提取相位數據
        angle_fft_last = np.array(self.angle_fft)[:, self.max_loc]
        angle_fft_last = np.unwrap(angle_fft_last)
        
        # 突波處理
        if len(angle_fft_last) > 2:
            threshold = 1.1
            for i in range(1, len(angle_fft_last)-1):
                if abs(angle_fft_last[i]) > threshold:
                    angle_fft_last[i] = (angle_fft_last[i-1] + angle_fft_last[i+1]) / 2
        
        # 計算相位差分
        angle_fft_last2 = []
        try:
            for i in range(1, len(angle_fft_last), 1):
                angle_fft_last2.append(angle_fft_last[i] - angle_fft_last[i-1])
        except:
            print('order1 error')
        
        angle_fft_last_ma = np.array(angle_fft_last2)
        
        # 返回處理後的相位差分數據
        if len(angle_fft_last_ma) == 0:
            return [0]
            
        return angle_fft_last_ma
class zeroCrossing_GT:
    def __init__(self,mode):
        self.mode=mode
        self.sign_pre = 100
        self.sign_pre_pre = 100
        self.sign_curr = 100
        self.crossing_cnt = 0
        self.total_cnt = 0
        self.crossing_time_pre = 0
        self.crossing_time_curr = 0
        self.RR_cycle_time = 0
        self.RR_cycle_time_buf = []
        self.RR_cycle_time_avg = 0
        self.RR_output=0
    def detect(self,data):
        crossing=0
        self.total_cnt+=1
        self.sign_curr=data[-1]
        self.sign_pre_pre=self.sign_pre
        self.sign_pre=self.sign_curr
        if self.mode==1:
            edge=self.sign_pre==1 and self.sign_curr==0
            fs=20
            interval=1
        elif self.mode==2:
            edge=self.sign_pre_pre<self.sign_pre and self.sign_pre>self.sign_curr
            fs=10
            interval=15
        elif self.mode==3:
            edge=self.sign_pre==0 and self.sign_curr==1
            fs=20
            interval=40
        if edge:
            self.crossing_time_curr=self.total_cnt
            self.RR_cycle_time=self.crossing_time_curr-self.crossing_time_pre
            if len(self.RR_cycle_time_buf)<4:
                condition=self.RR_cycle_time>interval
            else:
                condition=(self.RR_cycle_time>interval)and(self.RR_cycle_time>(self.RR_cycle_time_avg*0.5))
            if condition:
                self.crossing_time_pre=self.crossing_time_curr
                crossing=1
                self.RR_cycle_time_buf.append(self.RR_cycle_time)
                if len(self.RR_cycle_time_buf)>4:
                    del self.RR_cycle_time_buf[0]
                self.RR_cycle_time_avg=np.mean(self.RR_cycle_time_buf)
                self.RR_output=60/(self.RR_cycle_time_avg/fs)
        return crossing,self.RR_output
class revise_GT:
    def __init__(self):
        self.sign_pre = 0
        self.sign_curr = 0
        self.crossing_cnt = 0
        self.total_cnt = 0
        self.crossing_time_pre = 0
        self.crossing_time_curr = 0
        self.RR_cycle_time = 0
        self.RR_cycle_time_buf = []
        self.RR_cycle_time_avg = 0
        self.RR_output=0
        self.condition=0
    def detect(self,edge):
        self.total_cnt+=1
        fs=10

        if edge:
            self.crossing_time_curr=self.total_cnt
            self.RR_cycle_time=self.crossing_time_curr-self.crossing_time_pre
            self.crossing_time_pre=self.crossing_time_curr
            if self.condition:
                self.RR_cycle_time_buf.append(self.RR_cycle_time)
                if len(self.RR_cycle_time_buf)>4:
                    del self.RR_cycle_time_buf[0]
                self.RR_cycle_time_avg=np.mean(self.RR_cycle_time_buf)
                self.RR_output=60/(self.RR_cycle_time_avg/fs)
            self.condition=1
        return self.RR_output
    
def SNR_PR_fft(data, search_range):
    """
    計算PR信號的SNR
    :param data: FFT數據
    :param search_range: 搜索範圍[start, end]
    :return: SNR值
    """
    # 找到主頻率位置
    PR_maxloc = np.argmax(data[search_range[0]:search_range[1]]) + search_range[0]
    
    # 計算信號功率
    PR_signalPower = data[PR_maxloc]
    
    # 考慮更多諧波成分 (到4次諧波)
    for harmonic in [2, 3, 4]:
        harmonic_loc = PR_maxloc * harmonic
        if harmonic_loc < search_range[1]:
            PR_signalPower += data[harmonic_loc]
    
    # 擴大主頻率周圍的考慮範圍 (±3個頻點)
    for i in range(1, 4):
        if PR_maxloc + i < search_range[1]:
            PR_signalPower += data[PR_maxloc + i] * (1 - i/4)  # 加權
        if PR_maxloc - i >= search_range[0]:
            PR_signalPower += data[PR_maxloc - i] * (1 - i/4)  # 加權
    
    # 計算有效頻率範圍內的總功率
    PR_magnitudeSum = np.sum(data[search_range[0]:search_range[1]])
    
    # 計算噪聲功率 (去除信號功率)
    noise_power = PR_magnitudeSum - PR_signalPower
    
    # 避免除以零
    if noise_power == 0:
        return 0
    
    SNR = PR_signalPower / noise_power
    return SNR
def SNR_RR_fft(data,search_range,is_radar):

    RR_maxloc=np.argmax(data[search_range[0]:search_range[1]])+search_range[0]

    RR_magnitudeSum=np.sum(data[search_range[0]:search_range[1]])
    if is_radar:
        RR_signalPower=data[RR_maxloc]+data[RR_maxloc*2] if RR_maxloc*2<search_range[1] else 0
        for i in range(1,2):
            RR_signalPower+=(data[RR_maxloc+i]+data[RR_maxloc-i])
    else:
        RR_signalPower=data[RR_maxloc]
        for i in range(1,3):
            RR_signalPower+=(data[RR_maxloc+i]+data[RR_maxloc-i])
    # print('P',RR_signalPower)
    # print(RR_magnitudeSum-RR_signalPower)
    if RR_magnitudeSum-RR_signalPower==0:
        SNR=0
    else:
        SNR=RR_signalPower/(RR_magnitudeSum-RR_signalPower)
    return SNR
def SNR_RR(data,predict):
    x_f = np.linspace(0.0, 8.77*1.0/(2.0), 512)
    RR_f_max_loc=0
    diff=100
    RR_f = np.fft.fft(data)
    RR_f_abs=abs(RR_f)
    RR_f_max_loc_f=np.argmax(RR_f_abs[12:507])
    RR_f_max_loc_f+=12
    for i in range(len(x_f)):
        if abs(x_f[i]-predict)<diff:
            diff=abs(x_f[i]-predict)
            RR_f_max_loc=i
    RR_magnitudeSum=np.sum(RR_f_abs[12:507])
    RR_signalPower=0
    RR_minIndex=18
    for i in range(13):
        if RR_f_max_loc<RR_minIndex:
            RR_signalPower+=RR_f_abs[RR_minIndex-6+i]
        else:
            RR_signalPower+=RR_f_abs[RR_f_max_loc-6+i]
    # print('P',RR_signalPower)
    # print(RR_magnitudeSum-RR_signalPower)
    if RR_magnitudeSum-RR_signalPower==0:
        SNR=0
    else:
        SNR=RR_signalPower/(RR_magnitudeSum-RR_signalPower)
    return SNR,x_f[RR_f_max_loc_f]*60
    # return SNR,RR_f_abs
def SNR_radar(data):
    x_f = np.linspace(0.0, 20*1.0/(2.0), 100)
    RR_f_max_loc=0
    diff=100
    RR_f = np.fft.fft(data)
    RR_f_abs=abs(RR_f)
    RR_f_max_loc_f=np.argmax(RR_f_abs[:100])
    RR_magnitudeSum=np.sum(RR_f_abs[:100])
    RR_signalPower=0
    for i in range(5):
        RR_signalPower+=RR_f_abs[RR_f_max_loc_f-2+i]
    # print('P',RR_signalPower)
    # print(RR_magnitudeSum-RR_signalPower)
    if RR_magnitudeSum-RR_signalPower==0:
        SNR=0
    else:
        SNR=RR_signalPower/(RR_magnitudeSum-RR_signalPower)
    return SNR
def PR_FFT(data):
    x_f = np.linspace(0.0, 30*1.0/(2.0), 512)
    PR_f = np.fft.fft(data)
    PR_f_abs=abs(PR_f)
    PR_f_max_loc_f=np.argmax(PR_f_abs[30:512])
    PR_f_max_loc_f+=30
    return x_f[PR_f_max_loc_f]*60,PR_f_abs
def RR_1024(RR_1024_list,RR_MA):
    for i in range(1024-1):
        if i<260:
            RR_1024_list[i]=RR_1024_list[i+1]
        else:
            RR_1024_list[i]=0
    RR_1024_list[260-1]=RR_MA
    return RR_1024_list
def PR_1024(RR_1024_list,RR_MA):
    for i in range(1024-1):
        if i<160:
            RR_1024_list[i]=RR_1024_list[i+1]
        else:
            RR_1024_list[i]=0
    RR_1024_list[160-1]=RR_MA
    return RR_1024_list
def PR_10240(RR_1024_list,RR_MA):
    for i in range(10240-1):
        if i<1600:
            RR_1024_list[i]=RR_1024_list[i+1]
        else:
            RR_1024_list[i]=0
    RR_1024_list[1600-1]=RR_MA
    return RR_1024_list
def normalization_PR(data):
    data_result=[]
    for i in range(len(data)):
        if i<normalization_buffer_size_PR:
            data_result=z_score(data[:i])
        else:
            data_temp=z_score(data[i-normalization_buffer_size_PR:i])
            data_result.append(data_temp[-1])
    return data_result
def normalization_RR1(data):
    data_result=[]
    for i in range(len(data)):
        if i<20:
            data_result=z_score(data[:i])
        else:
            data_temp=z_score(data[i-20:i])
            data_result.append(data_temp[-1])
    return data_result
def normalization_RR2(data):
    data_result=[]
    for i in range(len(data)):
        if i<20:
            data_result=z_score(data[:i])
        else:
            data_temp=z_score(data[i-20:i])
            data_result.append(data_temp[-1])
    return data_result
def normalization_RR3(data):
    data_result=[]
    for i in range(len(data)):
        if i<150:
            data_result=z_score(data[:i])
        else:
            data_temp=z_score(data[i-150:i])
            data_result.append(data_temp[-1])
    return data_result
def z_score(data):
    data=np.array(data)
    mu = np.mean(data)
    #標準差
    std = np.std(data)
    #標準化後之結果
    if std==0:
        z_score_normalized=[0 for i in range(len(data))]
    else:
        z_score_normalized = (data - mu) / std
    return list(z_score_normalized)
def MA_PR(data):
    PR_size=2
    data_result=[]
    for i in range(len(data)):
        if i>0:
            if i <PR_size:
                data_result.append(np.mean(data[:i])/i)
            else:
                data_result.append(np.mean(data[i-PR_size:i])/PR_size)
    return data_result
def MA_RR1(data):
    RR_size=15
    data_result=[]
    for i in range(len(data)):
        if i>0:
            if i <RR_size:
                data_result.append(np.mean(data[:i])/i)
            else:
                data_result.append(np.mean(data[i-RR_size:i])/RR_size)
    return data_result
@jit(nopython=True)
def MA_radar(data):
    RR_size=2
    data_result=[]
    for i in range(len(data)):
        if i>0:
            if i <RR_size:
                data_result.append(np.mean(data[:i])/i)
            else:
                data_result.append(np.mean(data[i-RR_size:i])/RR_size)
    return data
def MA_RR2(data):
    RR_size=15
    data_result=[]
    for i in range(len(data)):
        if i>0:
            if i <RR_size:
                data_result.append(np.mean(data[:i])/i)
            else:
                data_result.append(np.mean(data[i-RR_size:i])/RR_size)
    return data_result
def MA_RR3(data):
    RR_size=30
    data_result=[]
    for i in range(len(data)):
        if i>0:
            if i <RR_size:
                data_result.append(np.mean(data[:i])/i)
            else:
                data_result.append(np.mean(data[i-RR_size:i])/RR_size)
    return data_result
class zeroCrossing_RR:
    def __init__(self,mode):
        self.mode=mode
        self.sign_pre = 0
        self.sign_curr = 0
        self.crossing_cnt = 0
        self.total_cnt = 0
        self.crossing_time_pre = 0
        self.crossing_time_curr = 0
        self.RR_cycle_time = 0
        self.RR_cycle_time_buf = []
        self.RR_cycle_time_avg = 0
        self.RR_output=0
    def detect(self,data):
        crossing=0
        self.total_cnt+=1
        self.sign_pre=self.sign_curr
        self.sign_curr=1 if data[-1]>0 else 0
        if self.mode==1:
            edge=self.sign_pre==1 and self.sign_curr==0
            fs=20
            interval=30
        elif self.mode==2:
            edge=self.sign_pre==0 and self.sign_curr==1
            fs=8.77
            interval=15
        elif self.mode==3:
            edge=self.sign_pre==0 and self.sign_curr==1
            fs=8.77
            interval=15
        if edge:
            self.crossing_time_curr=self.total_cnt
            self.RR_cycle_time=self.crossing_time_curr-self.crossing_time_pre
            if len(self.RR_cycle_time_buf)<3:
                condition=self.RR_cycle_time>interval
            else:
                condition=(self.RR_cycle_time>interval)and(self.RR_cycle_time>(self.RR_cycle_time_avg*0.5))
            if condition:
                self.crossing_time_pre=self.crossing_time_curr
                crossing=1
                self.RR_cycle_time_buf.append(self.RR_cycle_time)
                if len(self.RR_cycle_time_buf)>3:
                    del self.RR_cycle_time_buf[0]
                self.RR_cycle_time_avg=np.mean(self.RR_cycle_time_buf)
                self.RR_output=60/(self.RR_cycle_time_avg/fs)
        return crossing,self.RR_output
def radar_peak_detection_with_harmonics(data):
    if len(data)>50:
        crossing_time_curr = 0
        total_cnt = 0
        crossing_time_pre = 0
        RR_cycle_time_buf = []
        peak_record = []
        PR_output = 0
        RR_cycle_time_avg = 0
        peak = 0
        
        # 找到所有峰值
        for i in range(1,len(data)-2,1):
            total_cnt += 1
            if data[i]-data[i-1]>0 and data[i+1]-data[i]<0:
                peak = 1
            else:
                peak = 0
            
            if peak:
                crossing_time_curr = total_cnt
                RR_cycle_time = crossing_time_curr-crossing_time_pre
                
                # 考慮諧波相關
                if len(RR_cycle_time_buf)<3:
                    condition = RR_cycle_time>4 and data[i]>0
                else:
                    # 修改這裡增加諧波的考慮
                    main_interval = RR_cycle_time_avg
                    is_harmonic = (abs(RR_cycle_time - main_interval) < main_interval*0.2) or \
                                (abs(RR_cycle_time - main_interval*2) < main_interval*0.3) or \
                                (abs(RR_cycle_time - main_interval*3) < main_interval*0.4)
                    condition = is_harmonic and data[i]>0 and RR_cycle_time>4
                    
                if crossing_time_pre==0:
                    crossing_time_pre = total_cnt
                    condition = 0
                    
                if condition:
                    peak_record.append(i)
                    crossing_time_pre = crossing_time_curr
                    crossing = 1
                    RR_cycle_time_buf.append(RR_cycle_time)
                    # 考慮諧波進行加權平均
                    if len(RR_cycle_time_buf) > 5:
                        RR_cycle_time_buf.sort()  # 排序以去除極值
                        RR_cycle_time_avg = np.mean(RR_cycle_time_buf[1:-1])  # 去除最大最小值
                    else:
                        RR_cycle_time_avg = np.mean(RR_cycle_time_buf)
                    PR_output = 60/(RR_cycle_time_avg/20)
                    
        return peak_record, PR_output
    else:
        return [], 0

def radar_peak_detection_for_unwrapped(data):
    if len(data) > 50:
        # 對未微分的相位數據，我們尋找局部極大值
        # 首先去除線性趨勢，只關注振盪部分
        detrended_data = signal.detrend(data)
        
        crossing_time_curr = 0
        total_cnt = 0
        crossing_time_pre = 0
        RR_cycle_time_buf = []
        peak_record = []
        PR_output = 0
        RR_cycle_time_avg = 0
        peak = 0
        
        # 尋找局部極大值
        for i in range(1, len(detrended_data)-1, 1):
            total_cnt += 1
            # 檢測局部最大值
            if detrended_data[i] > detrended_data[i-1] and detrended_data[i] > detrended_data[i+1]:
                peak = 1
            else:
                peak = 0
            
            if peak:
                crossing_time_curr = total_cnt
                RR_cycle_time = crossing_time_curr - crossing_time_pre
                
                # 條件判斷與原始函數相同
                if len(RR_cycle_time_buf) < 3:
                    condition = RR_cycle_time > 4 and detrended_data[i] > 0
                else:
                    condition = (RR_cycle_time > (RR_cycle_time_avg * 0.4)) and detrended_data[i] > 0 and RR_cycle_time > 4
                
                if crossing_time_pre == 0:
                    crossing_time_pre = total_cnt
                    condition = 0
                    
                if condition:
                    peak_record.append(i)
                    crossing_time_pre = crossing_time_curr
                    crossing = 1
                    RR_cycle_time_buf.append(RR_cycle_time)
                    RR_cycle_time_avg = np.mean(RR_cycle_time_buf)
                    PR_output = 60 / (RR_cycle_time_avg / 20)
        
        return peak_record, PR_output
    else:
        return [], 0    
def radar_peak_detection(data):
    if len(data)>50:
        crossing_time_curr=0
        total_cnt=0
        crossing_time_pre=0
        RR_cycle_time_buf=[]
        peak_record=[]
        PR_output=0
        RR_cycle_time_avg=0
        peak=0
        for i in range(1,len(data)-2,1):
            total_cnt+=1
            if data[i]-data[i-1]>0 and data[i+1]-data[i]<0:
                peak=1
            else:
                peak=0
            
            if peak:
                
                crossing_time_curr=total_cnt
                RR_cycle_time=crossing_time_curr-crossing_time_pre
                if len(RR_cycle_time_buf)<3:
                    condition=RR_cycle_time>4 and data[i]>0
                else:
                    condition=(RR_cycle_time>(RR_cycle_time_avg*0.4))and data[i]>0 and RR_cycle_time>4
                if crossing_time_pre==0:
                    crossing_time_pre=total_cnt
                    condition=0
                if condition:
                    peak_record.append(i)
                    crossing_time_pre=crossing_time_curr
                    crossing=1
                    RR_cycle_time_buf.append(RR_cycle_time)
                    RR_cycle_time_avg=np.mean(RR_cycle_time_buf)
                    # print(self.RR_cycle_time_avg)
                    PR_output=60/(RR_cycle_time_avg/20)
        return peak_record,PR_output
    else:
        return [],0
    
from scipy.signal import hilbert
from scipy.signal import detrend
from scipy.signal import butter, filtfilt
def compute_phase_difference(rx1_signal, rx2_signal, rx3_signal):
    """
    使用 Hilbert Transform 計算相位差，並加入預處理和錯誤檢查
    """
    # 檢查輸入數據
    if not all(isinstance(x, (list, np.ndarray)) for x in [rx1_signal, rx2_signal, rx3_signal]):
        return None, None
    
    # 轉換為numpy數組
    rx1_signal = np.array(rx1_signal, dtype=float)
    rx2_signal = np.array(rx2_signal, dtype=float)
    rx3_signal = np.array(rx3_signal, dtype=float)
    
    # 移除DC分量
    rx1_signal = rx1_signal - np.mean(rx1_signal)
    rx2_signal = rx2_signal - np.mean(rx2_signal)
    rx3_signal = rx3_signal - np.mean(rx3_signal)
    
    try:
        # 計算解析訊號
        analytic_rx1 = hilbert(rx1_signal)
        analytic_rx2 = hilbert(rx2_signal)
        analytic_rx3 = hilbert(rx3_signal)
        
        # 計算相位
        phase_rx1 = np.unwrap(np.angle(analytic_rx1))
        phase_rx2 = np.unwrap(np.angle(analytic_rx2))
        phase_rx3 = np.unwrap(np.angle(analytic_rx3))
        
        # 計算相位差
        phase_diff_12 = phase_rx2 - phase_rx1
        phase_diff_13 = phase_rx3 - phase_rx1
        
        # 移除趨勢
        from scipy.signal import detrend
        phase_diff_12 = detrend(phase_diff_12)
        phase_diff_13 = detrend(phase_diff_13)
        
        return phase_diff_12, phase_diff_13
    except:
        return None, None

def bandpass_filter(signal, lowcut, highcut, fs, order=4):
    """
    設計帶通濾波器，加入訊號預處理
    """
    if signal is None:
        return None
        
    # 去除趨勢
    signal = detrend(signal)
    
    # 正規化
    signal = (signal - np.mean(signal)) / np.std(signal)
    
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    
    try:
        b, a = butter(order, [low, high], btype='band')
        filtered = filtfilt(b, a, signal)
        return filtered
    except:
        return None

def estimate_bpm(signal, fs):
    """
    改進的BPM估計，加入頻譜分析的改進
    """
    if signal is None:
        return 0
        
    N = len(signal)
    if N < fs:
        return 0
    
    # 使用漢明窗
    window = np.hamming(N)
    windowed_signal = signal * window
    
    # 計算功率譜密度
    freqs = np.fft.rfftfreq(N, d=1/fs)
    fft_values = np.abs(np.fft.rfft(windowed_signal))
    
    # 限制在合理的心率範圍內 (40-200 BPM)
    mask = (freqs >= 40/60) & (freqs <= 200/60)
    valid_freqs = freqs[mask]
    valid_fft = fft_values[mask]
    
    if len(valid_fft) == 0:
        return 0
        
    # 找出最大峰值
    peak_idx = np.argmax(valid_fft)
    if peak_idx >= len(valid_freqs):
        return 0
        
    peak_freq = valid_freqs[peak_idx]
    bpm = peak_freq * 60
    
    return max(0, bpm)

def compute_heart_respiration_rate(rx1_signal, rx2_signal, rx3_signal, fs):
    """
    改進的心率和呼吸率計算
    """
    # 檢查輸入
    if len(rx1_signal) < fs or len(rx2_signal) < fs or len(rx3_signal) < fs:
        return 0, 0
        
    try:
        # 計算相位差
        phase_diff_12, phase_diff_13 = compute_phase_difference(rx1_signal, rx2_signal, rx3_signal)
        if phase_diff_12 is None or phase_diff_13 is None:
            return 0, 0
            
        # 呼吸信號處理 (使用垂直相位差)
        respiration_signal = bandpass_filter(phase_diff_13, 0.1, 0.5, fs)
        if respiration_signal is None:
            return 0, 0
            
        # 心跳信號處理 (使用水平和垂直相位差的組合)
        heartbeat_h = bandpass_filter(phase_diff_12, 0.8, 2.5, fs)
        heartbeat_v = bandpass_filter(phase_diff_13, 0.8, 2.5, fs)
        
        if heartbeat_h is None or heartbeat_v is None:
            return 0, 0
            
        # 結合水平和垂直信號
        heartbeat_signal = (heartbeat_h + heartbeat_v) / 2
        
        # 計算BPM
        respiration_bpm = estimate_bpm(respiration_signal, fs)
        heartbeat_bpm = estimate_bpm(heartbeat_signal, fs)
        
        # 合理性檢查
        if heartbeat_bpm < 40 or heartbeat_bpm > 200:
            heartbeat_bpm = 0
        if respiration_bpm < 6 or respiration_bpm > 40:
            respiration_bpm = 0
            
        return respiration_bpm, heartbeat_bpm
    except Exception as e:
        print(f"Error in vital signs computation: {str(e)}")
        return 0, 0

def enhanced_radar_peak_detection(data, fs=20):
    """
    改進的雷達峰值檢測，結合Pan-Tompkins的思想
    """
    if len(data) > 50:
        # 初始化變數
        crossing_time_curr = 0
        total_cnt = 0
        crossing_time_pre = 0
        RR_cycle_time_buf = []
        peak_record = []
        PR_output = 0
        RR_cycle_time_avg = 0
        
        # 1. 訊號預處理
        # 移動平均平滑
        window_size = 5
        smoothed_data = np.zeros_like(data)
        for i in range(len(data)):
            start = max(0, i - window_size//2)
            end = min(len(data), i + window_size//2 + 1)
            smoothed_data[i] = np.mean(data[start:end])
            
        # 2. 微分運算 (強調快速變化)
        diff_data = np.zeros_like(smoothed_data)
        for i in range(2, len(smoothed_data)-2):
            diff_data[i] = (2*smoothed_data[i+2] + smoothed_data[i+1] - 
                          smoothed_data[i-1] - 2*smoothed_data[i-2])/8
                          
        # 3. 平方運算 (所有值變為正)
        squared_data = np.square(diff_data)
        
        # 4. 移動積分 (產生波形包絡)
        integration_window = int(0.15 * fs)  # 150ms窗口
        integrated_data = np.convolve(squared_data, 
                                    np.ones(integration_window)/integration_window, 
                                    mode='same')
        
        # 5. 自適應閾值系統
        signal_level = np.mean(integrated_data)
        noise_level = np.std(integrated_data)
        threshold = signal_level + 0.3 * noise_level
        min_peak_distance = int(0.2 * fs)  # 最小峰值間距200ms
        
        # 6. 峰值檢測
        for i in range(1, len(data)-2):
            total_cnt += 1
            
            # 改進的峰值檢測條件
            is_peak = (data[i] > data[i-1] and 
                      data[i] > data[i+1] and
                      integrated_data[i] > threshold)
            
            if is_peak:
                crossing_time_curr = total_cnt
                RR_cycle_time = crossing_time_curr - crossing_time_pre
                
                # 改進的條件判斷
                if len(RR_cycle_time_buf) < 3:
                    # 初始化階段
                    condition = (RR_cycle_time > min_peak_distance and 
                               data[i] > 0)
                else:
                    # 穩定階段
                    avg_interval = np.mean(RR_cycle_time_buf)
                    # 允許的變異範圍改為±30%
                    min_interval = avg_interval * 0.7
                    max_interval = avg_interval * 1.3
                    
                    condition = (RR_cycle_time > min_interval and
                               RR_cycle_time < max_interval and
                               data[i] > 0 and
                               RR_cycle_time > min_peak_distance)
                
                if crossing_time_pre == 0:
                    crossing_time_pre = total_cnt
                    condition = 0
                    
                if condition:
                    # 峰值確認
                    peak_record.append(i)
                    crossing_time_pre = crossing_time_curr
                    RR_cycle_time_buf.append(RR_cycle_time)
                    
                    # 動態更新閾值
                    threshold = 0.7 * threshold + 0.3 * integrated_data[i]
                    
                    # 保持最近5個間隔進行平均
                    if len(RR_cycle_time_buf) > 5:
                        # 去除最大和最小值
                        sorted_intervals = sorted(RR_cycle_time_buf)
                        RR_cycle_time_avg = np.mean(sorted_intervals[1:-1])
                        RR_cycle_time_buf.pop(0)
                    else:
                        RR_cycle_time_avg = np.mean(RR_cycle_time_buf)
                    
                    # 計算心率
                    PR_output = 60 / (RR_cycle_time_avg/fs)
        
        # 7. 確保心率在合理範圍內
        if 40 <= PR_output <= 200:
            return peak_record, PR_output
        else:
            return peak_record, 0
            
    return [], 0

class peak_detection:
    def __init__(self):
        self.sign = [0,0,0]
        self.crossing_cnt = 0
        self.total_cnt = 0
        self.crossing_time_pre = 0
        self.crossing_time_curr = 0
        self.RR_cycle_time = 0
        self.RR_cycle_time_buf = []
        self.RR_cycle_time_avg = 0
        self.RR_output=0
    def detect(self,data):
        crossing=0
        self.total_cnt+=1
        self.sign[1:]=self.sign[:-1]
        self.sign[0]=data[-1]
        if np.count_nonzero(self.sign)>2:
            if self.sign[1]-self.sign[0]>0 and self.sign[2]-self.sign[1]<0:
                peak=1
            else:
                peak=0
        else:
            peak=0
        if peak:
            self.crossing_time_curr=self.total_cnt
            self.RR_cycle_time=self.crossing_time_curr-self.crossing_time_pre
            if len(self.RR_cycle_time_buf)<3:
                condition=self.RR_cycle_time>4 and data[-1]>0
            else:
                condition=(self.RR_cycle_time>(self.RR_cycle_time_avg*0.2))and data[-1]>=-0.0001 and self.RR_cycle_time>4
            if condition:
                self.crossing_time_pre=self.crossing_time_curr
                crossing=1
                self.RR_cycle_time_buf.append(self.RR_cycle_time)
                if len(self.RR_cycle_time_buf)>9:
                    del self.RR_cycle_time_buf[0]
                self.RR_cycle_time_avg=np.mean(self.RR_cycle_time_buf)
                # print(self.RR_cycle_time_avg)
                self.RR_output=60/(self.RR_cycle_time_avg/20)
        return crossing,self.RR_output
class peak_detection_RR:
    def __init__(self):
        self.sign = [0,0,0]
        self.crossing_cnt = 0
        self.total_cnt = 0
        self.crossing_time_pre = 0
        self.crossing_time_curr = 0
        self.RR_cycle_time = 0
        self.RR_cycle_time_buf = []
        self.RR_cycle_time_avg = 0
        self.RR_output=0
    def detect(self,data):
        crossing=0
        self.total_cnt+=1
        self.sign[1:]=self.sign[:-1]
        self.sign[0]=data[-1]
        if np.count_nonzero(self.sign)>2:
            if self.sign[1]-self.sign[0]>0 and self.sign[2]-self.sign[1]<0:
                peak=1
            else:
                peak=0
        else:
            peak=0
        if peak:
            self.crossing_time_curr=self.total_cnt
            self.RR_cycle_time=self.crossing_time_curr-self.crossing_time_pre
            if len(self.RR_cycle_time_buf)<10:
                condition=self.RR_cycle_time>60 and data[-1]>-0.3
            else:
                condition=(self.RR_cycle_time>60)and(self.RR_cycle_time>(self.RR_cycle_time_avg*0.55)) and data[-1]>-0.3
            if condition:
                self.crossing_time_pre=self.crossing_time_curr
                crossing=1
                self.RR_cycle_time_buf.append(self.RR_cycle_time)
                if len(self.RR_cycle_time_buf)>9:
                    del self.RR_cycle_time_buf[0]
                self.RR_cycle_time_avg=np.mean(self.RR_cycle_time_buf)
                # print(self.RR_cycle_time_avg)
                self.RR_output=60/(self.RR_cycle_time_avg/30)
        return crossing,self.RR_output
def read_radar_data(radar_path):
    radar_data_csv=pd.read_csv(radar_path,header=None)
    print("read_radar_data",len(radar_data_csv)/512/20)
    line1=[]
    line2=[]
    line3=[]
    start_time=time.time()
    line1_np=np.reshape(radar_data_csv[1], (int(len(radar_data_csv)/512), 512))
    line2_np=np.reshape(radar_data_csv[2], (int(len(radar_data_csv)/512), 512))
    line3_np=np.reshape(radar_data_csv[3], (int(len(radar_data_csv)/512), 512))
    return line1_np,line2_np,line3_np
def main():
    scale = StandardScaler()
    x_array = np.array([1,1,1,2,1,0])
    mu = x_array.mean()
    #標準差
    std = x_array.std()
    #標準化後之結果
    z_score_normalized = (x_array - mu) / std
    normalized_arr = preprocessing.normalize([x_array])
    print(z_score_normalized)

def PR_flow():
    radar_data_raw=read_radar_data(r'x:\hsp_radar_thermal_dataset\Sub_0_nomask_front_1\BESTradar_Sub_0_nomask_front_1_2024-01-19 14_17_40.csv')[1]
    # radar_data_raw=read_radar_data(r'D:\radar_dataset\Sub_0_0_l3\BESTradar_Sub_0_0_l3_2024-11-13 15_36_40.csv')[1]
    radar_extract_phase_0=radar_extract_phase()
    print("PR_flow",len(radar_data_raw))
    spectrogram=[]
    true_peak=[]
    error_peak=[]
    times=[]
    phase=[]
    unwrap=[]
    diff=[]
    distance=[]
    freq=np.linspace(0.0, 20*1.0/(2.0), 512)
    # plt.ion()
    for i in range(len(radar_data_raw)):
        
        # radar_data_0.append(radar_data_raw[i])
        radar_phase=radar_extract_phase_0.update([radar_data_raw[i]],0)    

        # plt.figure(figsize=(12,7))
        # plt.subplot(3, 1,1)
        # plt.title("Raw (radar)")
        # plt.plot(radar_data_raw[i][12:])
        # plt.ylabel("Amplitude")
        # plt.xlabel("Time")

        # plt.subplot(3, 1,2)
        # plt.title("FFT (radar)")
        # plt.plot(radar_extract_phase_0.fft_data_amp[-1][:50])
        # plt.ylabel("Amplitude")
        # plt.xlabel("FFT index")

        # plt.subplot(3, 1,3)
        # plt.title("Distance FFT")
        # plt.plot([i*3.75 for i in range(50)],radar_extract_phase_0.fft_data_amp[-1][:50])
        # plt.ylabel("Amplitude")
        # plt.xlabel("Distance (cm)")
        # plt.show()
        if i>500:
            
            # print(type(filter.butter_bandpass_filter(radar_phase, 0.05, 0.6, 20, 4)))
            # RR_1024_list=list(filter.butter_bandpass_filter(radar_phase, 0.05, 1, 20, 4))+[0 for i in range(1024-len(list(filter.butter_bandpass_filter(radar_phase, 0.05, 0.6, 20, 4))))]
            # RR=np.array(filter.butter_bandpass_filter(radar_phase, 1, 2.5, 20, 8)[-200:])
            # peaks,_=find_peaks(RR,width=0,height=-1)
            # print(peaks)
            # RR_fft_0 = np.fft.fft(RR_1024_list)
            # RR_fft_0_abs=abs(RR_fft_0)
            # for i in range(51,300,1):
            #     RR_fft_0_abs[i]=0
            # RR_bpm_fft_0=freq[np.argmax(RR_fft_0_abs[3:50])+3]*60
            # plt.plot([i/20 for i in range(200)],RR)
            # plt.plot(peaks/20,RR[peaks],'x',color='r')
            # plt.show()

            plt.figure(figsize=(12,9))
            plt.suptitle("Sub_1_0_h")
            plt.subplot(4, 1,1)
            plt.title("Filtered_RR (radar)")
            plt.plot([j/20 for j in range(399)],filter.butter_bandpass_filter(radar_phase, 0.05, 0.6, 20, 4))
            plt.ylabel("Amplitude")
            plt.xlabel("Time(s)")

            plt.subplot(4, 1,2)
            plt.title("RR_raw (radar)")
            plt.plot([j/20 for j in range(399)],z_score(filter.butter_bandpass_filter(radar_phase, 0.05, 0.6, 20, 4)))
            plt.ylabel("Amplitude")
            plt.xlabel("Time(s)")

            plt.subplot(4, 1,3)
            plt.title("Filtered_PR (radar)")
            plt.plot([j/20 for j in range(399)],filter.butter_bandpass_filter(radar_phase, 1, 2, 20, 4))
            plt.ylabel("Amplitude")
            plt.xlabel("Time(s)")

            plt.subplot(4, 1,4)
            plt.title("PR_raw (radar)")
            plt.plot([j/20 for j in range(399)],z_score(filter.butter_bandpass_filter(radar_phase, 1, 2, 20, 4)))
            plt.ylabel("Amplitude")
            plt.xlabel("Time(s)")
            plt.show()

            # plt.plot(np.array(radar_extract_phase_0.angle_fft)[:i,radar_extract_phase_0.max_loc])
            # plt.title('Phase Wrapped')
            # plt.xlabel('Times(s)')
            # plt.ylabel('Phase')
            # plt.pause(0.1)
            # plt.show()
            
        # print(len(radar_data_fft_50))
        # phase.append(radar_phase[-1])
        # unwrap.append(angle_fft_last[-1])
        # try:
        #     diff.append(radar_diff[-1])
        # except:
        #     pass
        true_peak.append(radar_extract_phase_0.fft_data_amp[-1][29])
        error_peak.append(radar_extract_phase_0.fft_data_amp[-1][37])
        spectrogram.append(radar_extract_phase_0.fft_data_amp[-1][:50])
        distance.append(radar_extract_phase_0.max_loc)
        times.append(i/20)
        # print(radar_data_fft_50)
        # plt.clf()
        # plt.plot([(i+5)*3.75 for i in range(50)],radar_data_fft_50)
        # plt.xlabel('Distance(cm)')
        # plt.ylabel('Amplitude')
        # plt.title('Distance FFT')
        # plt.pause(0.001)
        # print(i)

    plt.figure(figsize=(6,4))
    plt.pcolormesh(times, [i*3.75 for i in range(50)], np.array(spectrogram).T)
    color_bar = plt.colorbar(plt.cm.ScalarMappable(norm=None, cmap='viridis'))  # 添加颜色条
    color_bar.set_label('Intensity')  # 设置颜色条标签          
    plt.grid(True)
    for i in range(len(distance)):
        if i%20==1:
            plt.plot(i/20,distance[i]*3.75,marker='x',color='r')
    plt.plot([i/20 for i in range(len(phase[:1000]))],phase[:1000],label='phase')
    plt.plot([i/20 for i in range(len(unwrap[:1000]))],unwrap[:1000],label='unwrap')
    phase_fil_RR=filter.butter_bandpass_filter(phase, 0.05, 0.6, 20, 2)
    phase_fil_PR=filter.butter_bandpass_filter(phase, 0.9, 2, 20, 2)
    plt.figure(figsize=(8, 6))
    plt.subplot(2, 1, 1)
    plt.title('Band Pass Filter')
    plt.plot([i/20 for i in range(len(phase_fil_RR[:1000]))],phase_fil_RR[:1000],label='Radar Signal RR')
    plt.xlabel('Time(s)')
    plt.ylabel('Distance(cm)')
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot([i/20 for i in range(len(phase_fil_PR[:1000]))],phase_fil_PR[:1000],label='Radar Signal PR')
    plt.xlabel('Time(s)')
    plt.ylabel('Amplitude')
    plt.legend()
    print(diff)

    plt.plot([i/20 for i in range(len(np.array(spectrogram).T[24]))],np.array(spectrogram).T[24],color='b',label='True Peak')
    
    plt.show()
if __name__ == '__main__':
    PR_flow()
    a=[1,2,3,4,5]

    # print(z_score(a))
    # main()
    # plt.ion()
    radar_data_raw=read_radar_data(r'x:\hsp_radar_thermal_dataset\Sub_0_nomask_front_0\BESTradar_Sub_0_nomask_front_0_2024-01-19 14_01_40.csv')[0]
    # radar_data_raw=read_radar_data(r'D:\wei_radar_thermal_dataset\Sub_0_0\BESTradar_Sub_0_0_2024-08-28 15_54_10.csv')[0]
    # radar_data_raw=read_radar_data(r'D:\radar_dataset\Sub_0_0_l3\BESTradar_Sub_0_0_l3_2024-11-13 15_36_40.csv')[0]
    radar_extract_phase_0=radar_extract_phase()
    radar_data_0=[]
    print(len(radar_data_raw))
    spectrogram=[]
    true_peak=[]
    error_peak=[]
    times=[]
    phase=[]
    unwrap=[]
    diff=[]
    distance=[]
    data=[]
    freq=np.linspace(0.0, 20*1.0/(2.0), 512)
    # plt.ion()
    for i in range(len(radar_data_raw)):
        # radar_data_0.append(radar_data_raw[i])
        radar_phase=radar_extract_phase_0.update([radar_data_raw[i]],-1)
        try:
            data.append(radar_phase[-1])
        except:
            pass
        # print(radar_extract_phase_0.max_loc)
        # plt.figure(figsize=(12,7))
        # plt.subplot(3, 1,1)
        # plt.title("Radar Raw")
        # plt.plot(radar_data_raw[i][12:])
        # plt.ylabel("Amplitude")
        # plt.xlabel("Time")

        # plt.subplot(3, 1,2)
        # plt.title("Radar fft")
        # plt.plot(radar_extract_phase_0.fft_data_amp[-1][:50])
        # plt.ylabel("Amplitude")
        # plt.xlabel("FFT index")

        # plt.subplot(3, 1,3)
        # plt.title("Distance FFT")
        # plt.plot([i*3.75 for i in range(50)],radar_extract_phase_0.fft_data_amp[-1][:50])
        # plt.ylabel("Amplitude")
        # plt.xlabel("Distance (cm)")

        # plt.subplot(4, 1,3)
        # plt.title("Radar filtered PR")
        # plt.plot([j/20 for j in range(399)],filter.butter_bandpass_filter(radar_phase, 1, 2, 20, 4))
        # plt.ylabel("Amplitude")
        # plt.xlabel("Time(s)")
        # plt.show()
        if i>20*60*1:
            
            # print(type(filter.butter_bandpass_filter(radar_phase, 0.05, 0.6, 20, 4)))
            # RR_1024_list=list(filter.butter_bandpass_filter(radar_phase, 0.05, 1, 20, 4))+[0 for i in range(1024-len(list(filter.butter_bandpass_filter(radar_phase, 0.05, 0.6, 20, 4))))]
            # RR=np.array(filter.butter_bandpass_filter(radar_phase, 1, 2.5, 20, 8)[-200:])
            # peaks,_=find_peaks(RR,width=0,height=-1)
            # print(peaks)
            # RR_fft_0 = np.fft.fft(RR_1024_list)
            # RR_fft_0_abs=abs(RR_fft_0)
            # for i in range(51,300,1):
            #     RR_fft_0_abs[i]=0
            # RR_bpm_fft_0=freq[np.argmax(RR_fft_0_abs[3:50])+3]*60
            # plt.plot([i/20 for i in range(200)],RR)
            # plt.plot(peaks/20,RR[peaks],'x',color='r')
            # plt.figure(figsize=(6,3))
            # plt.subplot(3, 1,1)
            # plt.title("Radar Phase Signal")
            # plt.plot([j/20 for j in range(400)],np.unwrap(np.array(radar_extract_phase_0.angle_fft)[:,radar_extract_phase_0.max_loc]))
            # plt.ylabel("Radian")
            # plt.xlabel("Time(s)")

            plt.subplot(2, 1,1)
            plt.title("Movement (thermal)")
            freq=np.linspace(0.0, 20*1.0/(2.0), 200)*60
            plt.plot(freq[:50],np.abs(np.fft.fft(radar_phase))[:50])
            plt.ylabel("Amplitude")
            plt.xlabel("BPM")

            plt.subplot(2, 1,2)
            plt.title("RR_raw (thermal)")
            plt.plot([i/20 for i in range(len(data))],filter.butter_bandpass_filter(data, 1, 2.5, 20, 4))
            plt.ylabel("Amplitude")
            plt.xlabel("Time(s)")

            plt.subplot(4, 1,4)
            plt.title("Radar PR")
            plt.plot([j/20 for j in range(399)],z_score(filter.butter_bandpass_filter(radar_phase, 1, 2, 20, 4)))
            plt.ylabel("Amplitude")
            plt.xlabel("Time(s)")
            plt.show()

                # plt.plot(np.array(radar_extract_phase_0.angle_fft)[:j,radar_extract_phase_0.max_loc])
                # plt.title('Phase Wrapped')
                # plt.xlabel('Times(s)')
                # plt.ylabel('Phase')
                # plt.pause(0.1)
                # plt.show()
        # print(len(radar_data_fft_50))
        # phase.append(radar_phase[-1])
        # unwrap.append(angle_fft_last[-1])
        # try:
        #     diff.append(radar_diff[-1])
        # except:
        #     pass
        # true_peak.append(radar_extract_phase_0.fft_data_amp[-1][29])
        # error_peak.append(radar_extract_phase_0.fft_data_amp[-1][37])
        spectrogram.append(radar_extract_phase_0.fft_data_amp[-1][:50])
        # if i >400:
            # spectrogram.append(np.abs(np.fft.fft(filter.butter_bandpass_filter(radar_phase, 1, 2.5, 20, 4)))[:70])
            # distance.append(radar_extract_phase_0.max_loc)
        times.append(i/20)
        # print(radar_data_fft_50)      
        # plt.clf()
        # plt.plot([(i+5)*3.75 for i in range(50)],radar_data_fft_50)
        # plt.xlabel('Distance(cm)')
        # plt.ylabel('Amplitude')
        # plt.title('Distance FFT')
        # plt.pause(0.001)
        # print(i)

    plt.figure(figsize=(6,4))
    print(len(times))
    # print(len(times))
    print(len(spectrogram))
    # plt.pcolormesh(times, [i*3.75 for i in range(50)], np.array(spectrogram).T)
    plt.pcolormesh(times, np.linspace(0.0, 20*1.0/(2.0), 200)[:70]*60, np.array(spectrogram).T)
    color_bar = plt.colorbar(plt.cm.ScalarMappable(norm=None, cmap='viridis'))  # 添加颜色条
    color_bar.set_label('Intensity')  # 设置颜色条标签          
    plt.grid(True)
    for i in range(len(distance)):
        if i%20==1:
            plt.plot(i/20,distance[i]*3.75,marker='x',color='r')
    plt.plot([i/20 for i in range(len(phase[:1000]))],phase[:1000],label='phase')
    plt.plot([i/20 for i in range(len(unwrap[:1000]))],unwrap[:1000],label='unwrap')
    phase_fil_RR=filter.butter_bandpass_filter(phase, 0.05, 0.6, 20, 2)
    phase_fil_PR=filter.butter_bandpass_filter(phase, 0.9, 2, 20, 2)
    plt.figure(figsize=(8, 6))
    plt.subplot(2, 1, 1)
    plt.title('Band Pass Filter')
    plt.plot([i/20 for i in range(len(phase_fil_RR[:1000]))],phase_fil_RR[:1000],label='Radar Signal RR')
    plt.xlabel('Time(s)')
    plt.ylabel('BPM')
    plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot([i/20 for i in range(len(phase_fil_PR[:1000]))],phase_fil_PR[:1000],label='Radar Signal PR')
    plt.xlabel('Time(s)')
    plt.ylabel('Amplitude')
    plt.legend()
    print(diff)
    plt.plot([i/20 for i in range(len(np.array(spectrogram).T[24]))],np.array(spectrogram).T[24],color='b',label='True Peak')
    
    plt.show()
    