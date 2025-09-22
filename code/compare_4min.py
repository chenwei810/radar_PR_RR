import json
# import wandb
import csv
import os 
import glob
import datetime
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import psutil

def pr_compare(path_Predict='',path_GT='',name=''):
    # print(path_Predict)
    RR_data=pd.read_csv(path_Predict,header=None)[1]
    #1:model, 4:fft_0, 7:fft_avg, 8:p2p_0, 11:p2p_avg, 27:final, 29:best
    GT_data=pd.read_csv(path_GT,header=None)[1]
    MAE=0
    RMSE=0
    MAE_count=0
    gt_mean=[]
    predict_mean=[]
    abs_errors = []  # 用於計算標準差
    t=0
    e=0
    for RR,GT in zip(RR_data[-180:],GT_data[-180:]):
        MAE_count+=1
        RR=float(RR)
        GT=float(GT)
        abs_error = abs(RR-GT)
        MAE+=abs_error
        abs_errors.append(abs_error)  # 儲存每個測量的絕對誤差
        
        if abs_error>4:
            e+=1
        else:
            t+=1
        gt_mean.append(GT)
        predict_mean.append(RR)
        RMSE+=np.square(RR-GT)
    
    if MAE_count!=0:
        MAE/=MAE_count
        RMSE/=MAE_count
        RMSE=np.sqrt(RMSE)
        # 計算標準差
        error_std = np.std(abs_errors)
        gt_std = np.std(gt_mean)
        predict_std = np.std(predict_mean)
        
        print(f"{name}\t\t{MAE}\t{RMSE}\t{t/(t+e)}\tError StdDev: {error_std:.2f}")
        
        return [name,np.mean(gt_mean),np.max(gt_mean),np.min(gt_mean),np.mean(predict_mean),
                np.max(predict_mean),np.min(predict_mean),MAE,RMSE,t/(t+e),
                gt_std,predict_std,error_std]  # 添加標準差到返回列表
    else:
        print(f'{name}\terror')
        return [name,0,0,0,0,0,0,0,0,0,0,0,0]  # 添加0作為標準差的默認值

def rr_compare(path_Predict='',path_GT='',name=''):
    gt_mean=[]
    predict_mean=[]
    try:
        RR_data=pd.read_csv(path_Predict,header=None)[3]#12:RR1  2:SNR
        GT_data=pd.read_csv(path_GT,header=None)[0]
        MAE=0
        RMSE=0
        MAE_count=0
        abs_errors = []  # 用於計算標準差
        
        for RR,GT in zip(RR_data[-180:],GT_data[-180:]):
            MAE_count+=1
            RR=float(RR)
            GT=float(GT)
            abs_error = abs(RR-GT)
            MAE+=abs_error
            abs_errors.append(abs_error)  # 儲存每個測量的絕對誤差
            gt_mean.append(GT)
            predict_mean.append(RR)
            RMSE+=np.square(RR-GT)
            
        if MAE_count!=0:
            MAE/=MAE_count
            RMSE/=MAE_count
            RMSE=np.sqrt(RMSE)
            # 計算標準差
            error_std = np.std(abs_errors)
            gt_std = np.std(gt_mean)
            predict_std = np.std(predict_mean)
            
        print(f"{name}\t\t{MAE}\t{RMSE}\tError StdDev: {error_std:.2f}")
        
        return [name,np.mean(gt_mean),np.max(gt_mean),np.min(gt_mean),np.mean(predict_mean),
                np.max(predict_mean),np.min(predict_mean),MAE,RMSE,
                gt_std,predict_std,error_std]  # 添加標準差到返回列表
        
    except:
        print(f"{name} error")
        return [name,0,0,0,0,0,0,0,0,0,0,0]  # 添加0作為標準差的默認值

def rr_compare_main(path_folder,obj):
    # path_folder='./result/'
    folder_list = os.listdir(path_folder)
    folder_list_filter=[]
    rr=[]
    result_list=[]
    MAE_list=[]
    RMSE_list=[]
    GT_mean_list=[]
    GT_max_list=[]
    GT_min_list=[]
    Predict_mean_list=[]
    Predict_max_list=[]
    Predict_min_list=[]
    GT_std_list=[]        # 新增標準差列表
    Predict_std_list=[]   # 新增標準差列表
    Error_std_list=[]     # 新增標準差列表

    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
    folder_list_filter=json_split[obj]
    print(folder_list_filter)
    
    fp_result = open('./result_csv/result_RR.csv', 'w', newline='')
    fp_result_writer = csv.writer(fp_result)
    fp_result_writer.writerow(['Sub','GT_mean','GT_max','GT_min','Predict_mean','Predict_max','Predict_min',
                              'MAE',"RMSE","GT_StdDev","Predict_StdDev","Error_StdDev"])  # 修改標題行
    
    for name in folder_list_filter:
        # print(name)
        gt_list=glob.glob(os.path.join('./result_gt/'+name, "*gt*"))
        predict_list=glob.glob(os.path.join(path_folder+name, "*predict*"))
        # print(gt_list)
        # print(predict_list)
        # print(name)
        result = rr_compare(predict_list[0],gt_list[0],name)
        result_list.append(result)
        # rr_compare_graph(predict_list[0],gt_list[0],name)
        # Process(target=main, args=('offline',RR_list[0],name,0,)).start()
    # print('MAE:',np.mean(rr))
    
    for i in result_list:
        # 確保 i 有足夠的元素
        if len(i) >= 12:  # 現在我們預期有12個元素
            # 寫入CSV
            try:
                fp_result_writer.writerow([i[0],
                                          f'{i[1]:.02f}',f'{i[2]:.02f}',f'{i[3]:.02f}',
                                          f'{i[4]:.02f}',f'{i[5]:.02f}',f'{i[6]:.02f}',
                                          f'{i[7]:.02f}',f'{i[8]:.02f}',
                                          f'{i[9]:.02f}',f'{i[10]:.02f}',f'{i[11]:.02f}'])
            except Exception as e:
                print(f"CSV寫入錯誤: {e}")
                print(f"數據行: {i}")
                continue

            # 收集數據
            GT_mean_list.append(i[1])
            GT_max_list.append(i[2])
            GT_min_list.append(i[3])
            Predict_mean_list.append(i[4])
            Predict_max_list.append(i[5])
            Predict_min_list.append(i[6])
            MAE_list.append(i[7])
            RMSE_list.append(i[8])
            GT_std_list.append(i[9])
            Predict_std_list.append(i[10])
            Error_std_list.append(i[11])
        else:
            print(f"警告: 結果格式不正確: {i}")
    
    # 計算標準差的平均值
    try:
        MAE_std = np.std(MAE_list)
        RMSE_std = np.std(RMSE_list)
        GT_mean_std = np.std(GT_mean_list)
        GT_max_std = np.std(GT_max_list)
        GT_min_std = np.std(GT_min_list)
        Predict_mean_std = np.std(Predict_mean_list)
        Predict_max_std = np.std(Predict_max_list)
        Predict_min_std = np.std(Predict_min_list)
        GT_std_mean = np.mean(GT_std_list)
        Predict_std_mean = np.mean(Predict_std_list)
        Error_std_mean = np.mean(Error_std_list)
        
        # 寫入平均值行
        fp_result_writer.writerow(['Mean',
                                  f'{np.mean(GT_mean_list):.02f}',f'{np.mean(GT_max_list):.02f}',f'{np.mean(GT_min_list):.02f}',
                                  f'{np.mean(Predict_mean_list):.02f}',f'{np.mean(Predict_max_list):.02f}',f'{np.mean(Predict_min_list):.02f}',
                                  f'{np.mean(MAE_list):.02f}',f'{np.mean(RMSE_list):.02f}',
                                  f'{GT_std_mean:.02f}',f'{Predict_std_mean:.02f}',f'{Error_std_mean:.02f}'])
        
        # 寫入數據集標準差行
        fp_result_writer.writerow(['Dataset_StdDev',
                                  f'{GT_mean_std:.02f}',f'{GT_max_std:.02f}',f'{GT_min_std:.02f}',
                                  f'{Predict_mean_std:.02f}',f'{Predict_max_std:.02f}',f'{Predict_min_std:.02f}',
                                  f'{MAE_std:.02f}',f'{RMSE_std:.02f}',
                                  '','',''])  # 這些欄位留空
        
        print('MAE:', np.mean(MAE_list))
        print('RMSE:', np.mean(RMSE_list))
        print('Dataset MAE StdDev:', f'{MAE_std:.02f}')
        print('Dataset RMSE StdDev:', f'{RMSE_std:.02f}')
        print('Average of individual Error StdDev:', f'{Error_std_mean:.02f}')
        
    except Exception as e:
        print(f"計算或寫入統計數據時出錯: {e}")
    
    # fp_txt = open('./result_nomask.txt', 'w', newline='')
    lines = [f'MAE:{np.mean(MAE_list)}', f'RMSE:{np.mean(RMSE_list)}']
    pass

def pr_compare_main(path_folder,obj):
    compare_set=1
    folder_list = os.listdir(path_folder)
    folder_list_filter=[]
    rr=[]
    result_list=[]
    MAE_list=[]
    RMSE_list=[]
    ACC_list=[]
    GT_mean_list=[]
    GT_max_list=[]
    GT_min_list=[]
    Predict_mean_list=[]
    Predict_max_list=[]
    Predict_min_list=[]
    GT_std_list=[]        # 新增標準差列表
    Predict_std_list=[]   # 新增標準差列表
    Error_std_list=[]     # 新增標準差列表
    
    fp_result = open('./result_csv/result_PR.csv', 'w', newline='')

    fp_result_writer = csv.writer(fp_result)
    fp_result_writer.writerow(['Sub','GT_mean','GT_max','GT_min','Predict_mean','Predict_max','Predict_min',
                              'MAE',"RMSE","Accuracy","GT_StdDev","Predict_StdDev","Error_StdDev"])  # 修改標題行
    
    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
    folder_list_filter=json_split[obj]
    print(folder_list_filter)

    for name in folder_list_filter:
        gt_list=glob.glob(os.path.join('D:/陳威論文資料集/wc_radar_dataset/'+name, "*BESTpolar*.csv"))
        predict_list=glob.glob(os.path.join(path_folder+name, "*predict*"))
        result = pr_compare(predict_list[0],gt_list[0],name)
        result_list.append(result)
    
    for i in result_list:
        # 確保 i 有足夠的元素
        if len(i) >= 13:  # 現在我們預期有13個元素
            MAE_data = [i[0], i[7]]
            RMSE_data = [i[0], i[8]]
            ACC_data = [i[0], i[9]]

            # 寫入CSV
            try:
                fp_result_writer.writerow([i[0],
                                          f'{i[1]:.02f}',f'{i[2]:.02f}',f'{i[3]:.02f}',
                                          f'{i[4]:.02f}',f'{i[5]:.02f}',f'{i[6]:.02f}',
                                          f'{i[7]:.02f}',f'{i[8]:.02f}',f'{i[9]:.02f}',
                                          f'{i[10]:.02f}',f'{i[11]:.02f}',f'{i[12]:.02f}'])
            except Exception as e:
                print(f"CSV寫入錯誤: {e}")
                print(f"數據行: {i}")
                continue

            # 收集數據
            GT_mean_list.append(i[1])
            GT_max_list.append(i[2])
            GT_min_list.append(i[3])
            Predict_mean_list.append(i[4])
            Predict_max_list.append(i[5])
            Predict_min_list.append(i[6])
            MAE_list.append(i[7])
            RMSE_list.append(i[8])
            ACC_list.append(i[9])
            GT_std_list.append(i[10])
            Predict_std_list.append(i[11])
            Error_std_list.append(i[12])
        else:
            print(f"警告: 結果格式不正確: {i}")
        
    # 計算標準差的平均值
    try:
        MAE_std = np.std(MAE_list)
        RMSE_std = np.std(RMSE_list)
        ACC_std = np.std(ACC_list)
        GT_mean_std = np.std(GT_mean_list)
        GT_max_std = np.std(GT_max_list)
        GT_min_std = np.std(GT_min_list)
        Predict_mean_std = np.std(Predict_mean_list)
        Predict_max_std = np.std(Predict_max_list)
        Predict_min_std = np.std(Predict_min_list)
        GT_std_mean = np.mean(GT_std_list)
        Predict_std_mean = np.mean(Predict_std_list)
        Error_std_mean = np.mean(Error_std_list)
        
        # 寫入平均值行
        fp_result_writer.writerow(['Mean',
                                  f'{np.mean(GT_mean_list):.02f}',f'{np.mean(GT_max_list):.02f}',f'{np.mean(GT_min_list):.02f}',
                                  f'{np.mean(Predict_mean_list):.02f}',f'{np.mean(Predict_max_list):.02f}',f'{np.mean(Predict_min_list):.02f}',
                                  f'{np.mean(MAE_list):.02f}',f'{np.mean(RMSE_list):.02f}',f'{np.mean(ACC_list):.02f}',
                                  f'{GT_std_mean:.02f}',f'{Predict_std_mean:.02f}',f'{Error_std_mean:.02f}'])
        
        # 寫入數據集標準差行
        fp_result_writer.writerow(['Dataset_StdDev',
                                  f'{GT_mean_std:.02f}',f'{GT_max_std:.02f}',f'{GT_min_std:.02f}',
                                  f'{Predict_mean_std:.02f}',f'{Predict_max_std:.02f}',f'{Predict_min_std:.02f}',
                                  f'{MAE_std:.02f}',f'{RMSE_std:.02f}',f'{ACC_std:.02f}',
                                  '','',''])  # 這些欄位留空
        
        print('MAE:', np.mean(MAE_list))
        print('RMSE:', np.mean(RMSE_list))
        print('Dataset MAE StdDev:', f'{MAE_std:.02f}')
        print('Dataset RMSE StdDev:', f'{RMSE_std:.02f}')
        print('Average of individual Error StdDev:', f'{Error_std_mean:.02f}')
        
    except Exception as e:
        print(f"計算或寫入統計數據時出錯: {e}")
    
    return np.mean(MAE_list),np.mean(RMSE_list)

def best_channel_compare(path_Predict='', name=''):
    """
    分析best_channel欄位中PR_p2p_avg和PR_model的使用次數（只計算後面180筆）
    """
    try:
        # 讀取預測結果檔案
        predict_data = pd.read_csv(path_Predict, header=0)  # 注意這裡用header=0因為有標題行
        
        # 獲取best_channel欄位的資料，只取後面180筆
        best_channel_data = predict_data['best_channel'][-180:]
        
        # 統計PR_p2p_avg和PR_model的出現次數
        pr_p2p_avg_count = 0
        pr_model_count = 0
        total_count = 0
        
        for channel in best_channel_data:
            if pd.notna(channel):  # 檢查不是NaN
                total_count += 1
                channel_str = str(channel)
                if 'PR_p2p_avg' in channel_str:
                    pr_p2p_avg_count += 1
                elif 'PR_model' in channel_str:
                    pr_model_count += 1
        
        # 計算比例
        pr_p2p_avg_ratio = pr_p2p_avg_count / total_count if total_count > 0 else 0
        pr_model_ratio = pr_model_count / total_count if total_count > 0 else 0
        
        print(f"{name}\t\tPR_p2p_avg: {pr_p2p_avg_count}\tPR_model: {pr_model_count}\tTotal: {total_count}")
        
        return [name, pr_p2p_avg_count, pr_model_count, total_count, 
                pr_p2p_avg_ratio, pr_model_ratio]
        
    except Exception as e:
        print(f"{name} error: {e}")
        return [name, 0, 0, 0, 0, 0]

def best_channel_compare(path_Predict='', name=''):
    """
    分析best_channel欄位中PR_p2p_avg和PR_model的使用次數（只計算後面180筆）
    """
    try:
        # 讀取預測結果檔案
        predict_data = pd.read_csv(path_Predict, header=0)  # 注意這裡用header=0因為有標題行
        
        # 獲取best_channel欄位的資料，只取後面180筆
        best_channel_data = predict_data['best_channel'][-180:]
        
        # 統計PR_p2p_avg和PR_model的出現次數
        pr_p2p_avg_count = 0
        pr_model_count = 0
        total_count = 0
        
        for channel in best_channel_data:
            if pd.notna(channel):  # 檢查不是NaN
                total_count += 1
                channel_str = str(channel)
                if 'PR_p2p_avg' in channel_str:
                    pr_p2p_avg_count += 1
                elif 'PR_model' in channel_str:
                    pr_model_count += 1
        
        # 計算比例
        pr_p2p_avg_ratio = pr_p2p_avg_count / total_count if total_count > 0 else 0
        pr_model_ratio = pr_model_count / total_count if total_count > 0 else 0
        
        print(f"{name}\t\tPR_p2p_avg: {pr_p2p_avg_count}\tPR_model: {pr_model_count}\tTotal: {total_count}")
        
        return [name, pr_p2p_avg_count, pr_model_count, total_count, 
                pr_p2p_avg_ratio, pr_model_ratio]
        
    except Exception as e:
        print(f"{name} error: {e}")
        return [name, 0, 0, 0, 0, 0]

def best_channel_compare_main(path_folder, obj):
    """
    主函數：分析所有受測者的best_channel使用情況
    """
    folder_list = os.listdir(path_folder)
    result_list = []
    pr_p2p_avg_total = 0
    pr_model_total = 0
    total_subjects = 0
    
    # 讀取資料集分割檔案
    with open('./dataset_split_thesis_wc.json', "r") as f:
        json_split = json.load(f)
    folder_list_filter = json_split[obj]
    print(folder_list_filter)
    
    # 創建結果CSV檔案
    fp_result = open('./result_csv/result_best_channel.csv', 'w', newline='')
    fp_result_writer = csv.writer(fp_result)
    fp_result_writer.writerow(['Subject', 'PR_p2p_avg_count', 'PR_model_count', 'Total_count', 
                              'PR_p2p_avg_ratio', 'PR_model_ratio'])
    
    # 分析每個受測者
    for name in folder_list_filter:
        predict_list = glob.glob(os.path.join(path_folder + name, "*predict*"))
        if len(predict_list) > 0:
            result = best_channel_compare(predict_list[0], name)
            result_list.append(result)
        else:
            print(f"警告: 找不到 {name} 的預測檔案")
            result_list.append([name, 0, 0, 0, 0, 0])
    
    # 寫入個別結果並累計統計
    pr_p2p_avg_counts = []
    pr_model_counts = []
    total_counts = []
    pr_p2p_avg_ratios = []
    pr_model_ratios = []
    
    for result in result_list:
        if len(result) >= 6:
            # 寫入CSV
            fp_result_writer.writerow([result[0],
                                      result[1], result[2], result[3],
                                      f'{result[4]:.4f}', f'{result[5]:.4f}'])
            
            # 累計統計
            pr_p2p_avg_counts.append(result[1])
            pr_model_counts.append(result[2])
            total_counts.append(result[3])
            pr_p2p_avg_ratios.append(result[4])
            pr_model_ratios.append(result[5])
            
            pr_p2p_avg_total += result[1]
            pr_model_total += result[2]
            if result[3] > 0:  # 只計算有資料的受測者
                total_subjects += 1
    
    # 計算整體統計
    overall_total = pr_p2p_avg_total + pr_model_total
    overall_pr_p2p_avg_ratio = pr_p2p_avg_total / overall_total if overall_total > 0 else 0
    overall_pr_model_ratio = pr_model_total / overall_total if overall_total > 0 else 0
    
    # 計算平均比例
    avg_pr_p2p_avg_ratio = np.mean(pr_p2p_avg_ratios) if pr_p2p_avg_ratios else 0
    avg_pr_model_ratio = np.mean(pr_model_ratios) if pr_model_ratios else 0
    
    # 計算標準差
    std_pr_p2p_avg_count = np.std(pr_p2p_avg_counts) if pr_p2p_avg_counts else 0
    std_pr_model_count = np.std(pr_model_counts) if pr_model_counts else 0
    std_pr_p2p_avg_ratio = np.std(pr_p2p_avg_ratios) if pr_p2p_avg_ratios else 0
    std_pr_model_ratio = np.std(pr_model_ratios) if pr_model_ratios else 0
    
    # 寫入總和統計
    fp_result_writer.writerow(['Total',
                              pr_p2p_avg_total, pr_model_total, overall_total,
                              f'{overall_pr_p2p_avg_ratio:.4f}', f'{overall_pr_model_ratio:.4f}'])
    
    # 寫入平均統計
    fp_result_writer.writerow(['Mean',
                              f'{np.mean(pr_p2p_avg_counts):.2f}', 
                              f'{np.mean(pr_model_counts):.2f}', 
                              f'{np.mean(total_counts):.2f}',
                              f'{avg_pr_p2p_avg_ratio:.4f}', 
                              f'{avg_pr_model_ratio:.4f}'])
    
    # 寫入標準差統計
    fp_result_writer.writerow(['StdDev',
                              f'{std_pr_p2p_avg_count:.2f}', 
                              f'{std_pr_model_count:.2f}', 
                              f'{np.std(total_counts):.2f}',
                              f'{std_pr_p2p_avg_ratio:.4f}', 
                              f'{std_pr_model_ratio:.4f}'])
    
    # 寫入空行作為分隔
    fp_result_writer.writerow([''])
    
    # 寫入分析摘要
    fp_result_writer.writerow(['=== Best Channel Analysis Summary ==='])
    fp_result_writer.writerow([f'Total subjects analyzed: {total_subjects}'])
    fp_result_writer.writerow([f'Total PR_p2p_avg usage: {pr_p2p_avg_total} ({overall_pr_p2p_avg_ratio:.2%})'])
    fp_result_writer.writerow([f'Total PR_model usage: {pr_model_total} ({overall_pr_model_ratio:.2%})'])
    fp_result_writer.writerow([f'Overall total: {overall_total}'])
    fp_result_writer.writerow([f'Average PR_p2p_avg ratio per subject: {avg_pr_p2p_avg_ratio:.4f}'])
    fp_result_writer.writerow([f'Average PR_model ratio per subject: {avg_pr_model_ratio:.4f}'])
    
    fp_result.close()
    
    # 印出結果摘要
    print("\n=== Best Channel Analysis Summary ===")
    print(f"Total subjects analyzed: {total_subjects}")
    print(f"Total PR_p2p_avg usage: {pr_p2p_avg_total} ({overall_pr_p2p_avg_ratio:.2%})")
    print(f"Total PR_model usage: {pr_model_total} ({overall_pr_model_ratio:.2%})")
    print(f"Overall total: {overall_total}")
    print(f"Average PR_p2p_avg ratio per subject: {avg_pr_p2p_avg_ratio:.4f}")
    print(f"Average PR_model ratio per subject: {avg_pr_model_ratio:.4f}")
    
    return pr_p2p_avg_total, pr_model_total, overall_total


def plot_hist(path_folder):
    folder_list = os.listdir(path_folder)
    output_data=[]
    for name in folder_list:
        predict_list=glob.glob(os.path.join(path_folder+name, "*predict*"))
        RR_data=pd.read_csv(predict_list[0],header=None)[1]
        for i in list(RR_data)[-120:]:
            output_data.append(float(i))
        pass
    plt.figure(figsize=(10, 6))
    plt.hist(output_data, bins=50, edgecolor='black')  # 使用 30 個柱子
    plt.title('Predict Distribution')
    plt.xlabel('Value(BPM)')
    plt.ylabel('Frequency')
    # plt.grid(True)
    plt.show()

if __name__ == '__main__':
    if psutil.users()[0].name=='Best':
        # result_path = './result_lab_pc(三取二距離)固定濾波/'
        result_path = './result_lab_pc(三取二距離)雙路徑優化選方法/'
        # result_path = './result_lab_pc(三取二距離)雙路徑優化選方法(only real dataset)/'
        # result_path = './result_lab_pc(三取二距離)雙路徑優化選方法(only simu dataset)/'
    else:
        result_path = './result_personal_pc/'

    # plot_hist(result_path)
    pr_compare_main(result_path,'val_4')
    # rr_compare_main(result_path,'val_4')
    # best_channel_compare_main(result_path, 'val_4')