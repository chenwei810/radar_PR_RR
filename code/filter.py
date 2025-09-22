# import read_data
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt
import numpy as np
import cv2
# RR 0.05-0.6 fs8.7 IIR
# PR 0.8-3.4  fs30

class FIR_Class:
    def __init__(self, rppg_filter):
        self.rppg_filter = rppg_filter
        self.rppg_org = np.zeros(len(rppg_filter))  
        self.rppg_fir = np.zeros(len(rppg_filter))  

    def FIR(self, data):
        data_copy = data.copy()
        for i in range(len(data)):
            result = 0
            if i < len(self.rppg_filter):
                for j in range(i):
                    result += data[i-j]*self.rppg_filter[j]
            else:
                for j in range(len(self.rppg_filter)):
                    result += data[i-j]*self.rppg_filter[j]
            data_copy[i] = result
        return data_copy

    def do_sample(self, data):
        self.rppg_org[1:] = self.rppg_org[:-1]
        self.rppg_org[0] = data
        result = sum(np.multiply(self.rppg_org, self.rppg_filter))
        self.rppg_fir[1:] = self.rppg_fir[:-1]
        self.rppg_fir[0] = result
        return result

    def SD_calculate(self):
        result = np.std(self.rppg_fir)
        return result


def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = signal.lfilter(b, a, data)
    return y


def butter_highpass(cutoff, catch_freq, order=5):
    normal_cutoff = (2*cutoff)/catch_freq
    b, a = signal.butter(order, normal_cutoff, btype='high', analog=False)
    return b, a


def butter_highpass_filter(data, cutoff, fs, order=5):
    b, a = butter_highpass(cutoff, fs, order=order)
    y = signal.lfilter(b, a, data)
    # y=filt(b,data)
    return y


def butter_lowpass(cutoff, catch_freq, order=5):
    normal_cutoff = (2*cutoff)/catch_freq
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    return b, a


def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = signal.lfilter(b, a, data)
    return y


def sine_generator(fs, sinefreq, duration):
    T = duration
    n = fs * T
    w = 2. * np.pi * sinefreq
    t_sine = np.linspace(0, T, n, endpoint=False)
    y_sine = np.sin(w * t_sine)
    result = pd.DataFrame({"data": y_sine}, index=t_sine)
    return result


def FIR_XY(data):
    global rppg_filter_xy
    data_copy = data.copy()
    for i in range(len(data)):
        result = 0
        if i < len(rppg_filter_xy):
            for j in range(i):
                result += data.iloc[i-j]*rppg_filter_xy[j]
        else:
            for j in range(len(rppg_filter_xy)):
                result += data.iloc[i-j]*rppg_filter_xy[j]
        data_copy.iloc[i] = result
    return data_copy


def FIR_Gn(data):
    global rppg_filter_Gn
    data_copy = data.copy()
    for i in range(len(data)):
        result = 0
        if i < len(rppg_filter_Gn):
            for j in range(i):
                result += data.iloc[i-j]*rppg_filter_Gn[j]
        else:
            for j in range(len(rppg_filter_xy)):
                result += data.iloc[i-j]*rppg_filter_Gn[j]
        data_copy.iloc[i] = result
    return data_copy


def do_sample_XY(data):
    global rppg_xy_org, rppg_filter_xy, rppg_xy_fir
    rppg_xy_org[1:] = rppg_xy_org[:-1]
    rppg_xy_org[0] = data
    result = sum(np.multiply(rppg_xy_org, rppg_filter_xy))
    rppg_xy_fir[1:] = rppg_xy_fir[:-1]
    rppg_xy_fir[0] = result
    return result


def do_sample_Gn(data):
    global rppg_Gn_org, rppg_filter_Gn, rppg_Gn_fir
    rppg_Gn_org[1:] = rppg_Gn_org[:-1]
    rppg_Gn_org[0] = data
    result = sum(np.multiply(rppg_Gn_org, rppg_filter_Gn))
    rppg_Gn_fir[1:] = rppg_Gn_fir[:-1]
    rppg_Gn_fir[0] = result
    return result


class kalman:
    def __init__(self,x_last=0,p_last=0,Q=0.018,R=0.0542):
        self.x_last = x_last
        self.p_last = p_last
        self.Q = Q
        self.R = R
    def update(self,data):
        x_mid=self.x_last
        p_mid=self.p_last+self.Q
        kg=p_mid/(p_mid+self.R)
        x_now=x_mid+kg*(data-x_mid)
        p_now=(1-kg)*p_mid
        self.p_last=p_now
        self.x_last=x_now
        return x_now
def main(data):
    kalman_filter=kalman(0,0,0.1,0.5)
    real=np.sin(np.linspace(0,10,100))
    chao=np.random.rand(100)-0.5
    x=real+chao
    y=[]
    for i in range(len(x)):
        pred=kalman_filter.update(x[i])
        y.append(pred)
    plt.plot(real,color='b')
    plt.plot(x,color='g')
    plt.plot(y,color='r')
    plt.show()
    # fps = 20
    # data_fir = butter_bandpass_filter(
    #                         data, 0.8, 3.4, fps, 4)
    # y_f = np.fft.fft(data_fir)
    # plt.figure(figsize=(20, 10))
    # plt.subplot(211)
    # plt.plot(data)
    # plt.title("Generated Signal")
    # plt.subplot(212)
    # plt.plot(data_fir)
    # plt.title("Filtered Signal")
    # plt.show()


if __name__ == '__main__':
    # main(read_data.read_mat(r'F:\OneDrive - 國立臺灣科技大學\產學(暫定)\data\VitalSign_data\VitalSign.csv')[:,1])
    main(0)
