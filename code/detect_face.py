from os.path import exists
from urllib.request import urlretrieve
import time
import cv2
import numpy as np
import read_csv
prototxt_thermal = r".\model\thermal.prototxt"
caffemodel_thermal = r".\model\thermal.caffemodel"
net_thermal = cv2.dnn.readNetFromCaffe(
    prototxt=prototxt_thermal, caffeModel=caffemodel_thermal)
prototxt_rgb = r".\model\rgb.prototxt"
caffemodel_rgb = r".\model\rgb.caffemodel"
net_rgb = cv2.dnn.readNetFromCaffe(
    prototxt=prototxt_rgb, caffeModel=caffemodel_rgb)


def detect_thermal(img, min_confidence=0.5):
    # 取得img的大小(高，寬)

    (h, w) = img.shape[:2]
    inHeight = 300
    inWidth = 300
    inScaleFactor = 2/255
    meanVal = 127.5
    # 建立模型使用的Input資料blob (比例變更為300 x 300)
    blob = cv2.dnn.blobFromImage(
        img, inScaleFactor, (inWidth, inHeight), (meanVal, meanVal, meanVal))

    # 設定Input資料與取得模型預測結果
    net_thermal.setInput(blob)
    detectors = net_thermal.forward()

    # 初始化結果
    rects = []
    # loop所有預測結果
    for i in range(0, detectors.shape[2]):
        # 取得預測準確度
        confidence = detectors[0, 0, i, 2]

        # 篩選準確度低於argument設定的值
        if confidence < min_confidence:
            continue

        # 計算bounding box(邊界框)與準確率 - 取得(左上X，左上Y，右下X，右下Y)的值 (記得轉換回原始image的大小)
        box = detectors[0, 0, i, 3:7] * np.array([w, h, w, h])
        # 將邊界框轉成正整數，方便畫圖
        (x0, y0, x1, y1) = box.astype("int")
        # print(box)
        rects.append((x0, y0, x1 - x0, y1 - y0,confidence))

    return rects


def detect_rgb(img, min_confidence=0.5):
    # 取得img的大小(高，寬)

    (h, w) = img.shape[:2]
    inHeight = 300
    inWidth = 300
    inScaleFactor = 1
    meanVal = 127.5
    # 建立模型使用的Input資料blob (比例變更為300 x 300)
    blob = cv2.dnn.blobFromImage(
        img, inScaleFactor, (inWidth, inHeight), (104.0, 177.0, 123.0))

    # 設定Input資料與取得模型預測結果
    net_rgb.setInput(blob)
    detectors = net_rgb.forward()

    # 初始化結果
    rects = []
    # loop所有預測結果
    for i in range(0, detectors.shape[2]):
        # 取得預測準確度
        confidence = detectors[0, 0, i, 2]

        # 篩選準確度低於argument設定的值
        if confidence < min_confidence:
            continue
        # 計算bounding box(邊界框)與準確率 - 取得(左上X，左上Y，右下X，右下Y)的值 (記得轉換回原始image的大小)
        box = detectors[0, 0, i, 3:7] * np.array([w, h, w, h])
        # 將邊界框轉成正整數，方便畫圖
        (x0, y0, x1, y1) = box.astype("int")
        # print(box)
        rects.append((x0, y0, x1 - x0, y1 - y0,confidence))

    return rects


def rgb_test():
    # 初始化arguments
    # 啟動WebCam
    cap = cv2.VideoCapture(
        r'F:\OneDrive - 國立臺灣科技大學\聖傑交接\論文\實驗\1.DataBase\Data\Sub1\Mask\frames_rgb.avi')
    while True:
        # 取得當前的frame
        ret, frame = cap.read()
        frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
        start_time=time.time()
        rects = detect_rgb(frame)
        print(time.time()-start_time)
        # loop所有預測結果
        # for rect in rects:
        #     (x, y, w, h) = rect["box"]
        #     confidence = rect["confidence"]

        #     # 畫出邊界框
        #     cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        #     # 畫出準確率
        #     text = f"{round(confidence * 100, 2)}%"
        #     y = y - 10 if y - 10 > 10 else y + 10
        #     cv2.putText(frame, text, (x, y),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
        # cv2.imshow("Frame", frame)

        # # 判斷是否案下"q"；跳離迴圈
        # key = cv2.waitKey(1) & 0xff
        # if key == ord('q'):
        #     break

def thermal_test():
    thermal_cnt=1
    path = 'F:/OneDrive - 國立臺灣科技大學/聖傑交接/論文/實驗/1.DataBase/Data/Sub1/Mask/'
    rawdata_csv = read_csv.read_RawData(path+'frames_thermal.csv')
    while 1:
        frame_thermal_raw = np.array(np.reshape(
            rawdata_csv[thermal_cnt-1], (120, 160)), dtype='uint16')
        # frame_thermal_resize = cv2.resize(
        #     frame_thermal_raw, (640, 480), interpolation=cv2.INTER_AREA)
        frame_thermal_normalize = cv2.normalize(
            frame_thermal_raw, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        thermal_cnt += 1
        gray_three_channel = cv2.cvtColor(
            frame_thermal_normalize, cv2.COLOR_GRAY2BGR)
        start_time=time.time()
        rects = detect_thermal(gray_three_channel)
        print(time.time()-start_time)
        if not rects:
            print('no thermal')
            thermal_detect_flag = False
        else:
            thermal_detect_roi = rects[0][0], rects[0][1], rects[0][2], rects[0][3]
        cv2.rectangle(gray_three_channel, (int(thermal_detect_roi[0]), int(thermal_detect_roi[1])), (int(thermal_detect_roi[0]+thermal_detect_roi[2]), int(
                        thermal_detect_roi[1]+thermal_detect_roi[3])), (255, 0, 0), 2)
        cv2.imshow("Frame", gray_three_channel)
        cv2.waitKey(1)
if __name__ == '__main__':
    rgb_test()
    # thermal_test()
