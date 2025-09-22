import csv
import numpy as np
import cv2
# 開啟 CSV 檔案
def read_RawData(path):
    try:
        with open(path, newline='') as csvfile:

            # 讀取 CSV 檔案內容
            output=[]
            rows = csv.reader(csvfile)

            # 以迴圈輸出每一列
            for row in rows:
                results = [ int(i) for i in row ]
                output.append(results)
        print("read rawdata finished")
        return output
    except:
        try:
            with open(path, newline='') as csvfile:
                # 讀取 CSV 檔案內容
                output=[]
                rows = csv.reader(csvfile)

                # 以迴圈輸出每一列
                for row in rows:
                    results = [ int(''.join(filter(str.isdigit,i))) for i in row ]
                    output.append(results)
            print("read rawdata finished")
            return output
        except:
            print("read rawdata fail")
            return None
def read_set(path):
    try:
        with open(path, newline='') as csvfile:

            # 讀取 CSV 檔案內容
            output=[]
            rows = csv.reader(csvfile)

            # 以迴圈輸出每一列
            for row in rows:
                results = [ i for i in row ]
                output.append(results)
        print("read setting finished")
        return output
    except:
        return None
        
def display(data):
    for i in range(len(data)):
        img=np.reshape(data[i],(120,160))
        img_8bit = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        cv2.imshow("PreviewThermal", img_8bit)

            # break when q is pressed
        key = cv2.waitKey(1)
        if key == ord("q"):
            break
if __name__ == "__main__":
    display(read_RawData(r'F:\OneDrive - 國立臺灣科技大學\聖傑交接\論文\實驗\1.DataBase\Data\Sub1\Mask\frames_thermal.csv'))