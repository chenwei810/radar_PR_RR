import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import signal_process

# 心跳峰值檢測函數
def radar_peak_detection(data):
    if len(data) > 50:
        crossing_time_curr = 0
        total_cnt = 0
        crossing_time_pre = 0
        RR_cycle_time_buf = []
        peak_record = []
        PR_output = 0
        RR_cycle_time_avg = 0
        peak = 0

        for i in range(1, len(data)-2, 1):
            total_cnt += 1
            if data[i] - data[i-1] > 0 and data[i+1] - data[i] < 0:
                peak = 1
            else:
                peak = 0

            if peak:
                crossing_time_curr = total_cnt
                RR_cycle_time = crossing_time_curr - crossing_time_pre

                if len(RR_cycle_time_buf) < 3:
                    condition = RR_cycle_time > 4 and data[i] > 0
                else:
                    condition = (RR_cycle_time > (RR_cycle_time_avg * 0.4)) and data[i] > 0 and RR_cycle_time > 4

                if crossing_time_pre == 0:
                    crossing_time_pre = total_cnt
                    condition = 0

                if condition:
                    peak_record.append(i)
                    crossing_time_pre = crossing_time_curr
                    RR_cycle_time_buf.append(RR_cycle_time)
                    RR_cycle_time_avg = np.mean(RR_cycle_time_buf)
                    PR_output = 60 / (RR_cycle_time_avg / 20)
        return peak_record, PR_output
    else:
        return [], 0


# 更新 PR_flow，繪製心跳峰值
def PR_flow():
    radar_data_raw = signal_process.read_radar_data(r'D:\wei_radar_thermal_dataset2\sub01\BESTradar_sub01_2024-12-17 14_52_30.csv')[1]
    radar_extract_phase_0 = signal_process.radar_extract_phase()

    # 提取心跳信號
    radar_phase_data = []
    for i in range(len(radar_data_raw)):
        radar_phase = radar_extract_phase_0.update([radar_data_raw[i]], 0)
        radar_phase_data.append(radar_phase)

    # 偵測峰值
    peaks, PR_output = radar_peak_detection(radar_phase_data)

    # 繪製圖表
    plt.figure(figsize=(12, 6))
    time = np.linspace(0, len(radar_phase_data) / 20, len(radar_phase_data))
    plt.plot(time, radar_phase_data, label="Radar Phase Signal")
    plt.plot(np.array(time)[peaks], np.array(radar_phase_data)[peaks], 'ro', label="Detected Peaks")
    plt.title(f"Heart Rate Signal with Detected Peaks (PR={PR_output:.2f} BPM)")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    plt.show()


# 主函數執行
if __name__ == "__main__":
    PR_flow()
