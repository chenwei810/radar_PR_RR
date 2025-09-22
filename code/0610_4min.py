import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 設定中文字體（根據您的系統調整）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def plot_pr_polar_trend_240s(file_path=None):
    """
    繪製PR與Polar趨勢圖，使用240秒數據（第60-240秒）
    """
    df = pd.read_csv(file_path)
    
    # 篩選60-240秒的數據
    filtered_df = df[(df['radar_frame'] >= 60) & (df['radar_frame'] <= 240)].copy()
    filtered_df = filtered_df.dropna(subset=['PR', 'polar'])
    filtered_df = filtered_df.dropna(subset=['best_PR', 'polar'])
    
    print(f"數據範圍: {filtered_df['radar_frame'].min()}-{filtered_df['radar_frame'].max()}秒")
    print(f"數據點數: {len(filtered_df)}個")
    
    # 創建圖表
    plt.figure(figsize=(15, 6))
    
    # 繪製PR和Polar線條
    
    # plt.plot(filtered_df['radar_frame'] - 60, filtered_df['PR'], 
    plt.plot(filtered_df['radar_frame'] - 60, filtered_df['best_PR'], 
             color='blue', linewidth=2, label='Proposed')
    
    # plt.plot(filtered_df['radar_frame'] - 60, filtered_df['PR'], 
    # # plt.plot(filtered_df['radar_frame'] - 60, filtered_df['best_PR'], 
    #          color='green', linewidth=2, label='Model')
    
    plt.plot(filtered_df['radar_frame'] - 60, filtered_df['polar'], 
             color='red', linewidth=2, label='Ground Truth')
    
    # 設定標題和標籤
    # plt.title('Sub_14_1 after selection', fontsize=20)
    # plt.title('Sub_14_2 after selection', fontsize=20)
    # plt.title('Sub_15_1 after selection', fontsize=20)
    # plt.title('Sub_15_2 after selection', fontsize=20)

    # plt.title('Sub_15_1', fontsize=20)
    # plt.title('Sub_15_2', fontsize=20)
    # plt.title('Sub_16_1', fontsize=20)
    # plt.title('Sub_16_2', fontsize=20)
    # plt.title('Sub_17_1', fontsize=20)
    # plt.title('Sub_17_2', fontsize=20)
    # plt.title('Sub_18_1', fontsize=20)
    # plt.title('Sub_18_2', fontsize=20)
    # plt.title('Sub_19_1', fontsize=20)
    # plt.title('Sub_19_2', fontsize=20)
    # plt.title('Sub_20_1', fontsize=20)
    # plt.title('Sub_20_2', fontsize=20)
    plt.title('Exepriment 2 - Sub 17 (Sitting)', fontsize=20)

    # plt.title('Sub_15 after selection', fontsize=20)
    # plt.title('Sub_15', fontsize=20)
    plt.xlabel('Time(s)', fontsize=12)
    plt.ylabel('BPM', fontsize=12)
    
    # 設定x軸範圍和刻度（從0開始，對應原來的60-240秒）
    plt.xlim(0, 180)
    plt.xticks(range(0, 181, 20))
    
    # 添加網格
    plt.grid(True, alpha=0.3)
    
    # 添加圖例
    plt.legend(loc='upper right', fontsize=12)
    
    # 調整布局
    plt.tight_layout()
    
    # 顯示圖表
    plt.show()
    
    # 保存圖表
    plt.savefig('PR_Polar_Trend_60-240s.png', dpi=300, bbox_inches='tight')
    print("圖表已保存為 'PR_Polar_Trend_60-240s.png'")


def plot_pr_polar_trend_180s(file_path=None):
    """
    繪製PR與Polar趨勢圖，使用180秒數據（第60-180秒）
    """
    df = pd.read_csv(file_path)
    
    # 篩選60-180秒的數據
    filtered_df = df[(df['radar_frame'] >= 60) & (df['radar_frame'] <= 180)].copy()
    filtered_df = filtered_df.dropna(subset=['PR', 'polar'])
    filtered_df = filtered_df.dropna(subset=['best_PR', 'polar'])
    
    print(f"數據範圍: {filtered_df['radar_frame'].min()}-{filtered_df['radar_frame'].max()}秒")
    print(f"數據點數: {len(filtered_df)}個")
    
    # 創建圖表
    plt.figure(figsize=(15, 6))
    
    # 繪製PR和Polar線條
    
    # plt.plot(filtered_df['radar_frame'] - 60, filtered_df['PR'], 
    plt.plot(filtered_df['radar_frame'] - 60, filtered_df['best_PR'], 
             color='blue', linewidth=2, label='Proposed')
    
    # plt.plot(filtered_df['radar_frame'] - 60, filtered_df['PR'], 
    # # plt.plot(filtered_df['radar_frame'] - 60, filtered_df['best_PR'], 
    #          color='green', linewidth=2, label='Model')
    
    plt.plot(filtered_df['radar_frame'] - 60, filtered_df['polar'], 
             color='red', linewidth=2, label='Ground Truth')
    
    # 設定標題和標籤
    # plt.title('Sub_14_1 after selection', fontsize=20)
    # plt.title('Sub_14_2 after selection', fontsize=20)
    # plt.title('Sub_15_1 after selection', fontsize=20)
    # plt.title('Sub_15_2 after selection', fontsize=20)

    plt.title('Exepriment 1 - Sub 17 (Sitting)', fontsize=20)
    # plt.title('Exepriment 1 - Sub 17 (Lying)', fontsize=20)
    
    # plt.title('Sub_14_2', fontsize=20)
    # plt.title('Sub_15_1', fontsize=20)
    # plt.title('Sub_15_2', fontsize=20)

    # plt.title('Sub_15 after selection', fontsize=20)
    # plt.title('Sub_15', fontsize=20)
    plt.xlabel('Time(s)', fontsize=12)
    plt.ylabel('BPM', fontsize=12)
    
    # 設定x軸範圍和刻度（從0開始，對應原來的60-180秒）
    plt.xlim(0, 120)
    plt.xticks(range(0, 121, 20))
    
    # 添加網格
    plt.grid(True, alpha=0.3)
    
    # 添加圖例
    plt.legend(loc='upper right', fontsize=12)
    
    # 調整布局
    plt.tight_layout()
    
    # 顯示圖表
    plt.show()
    
    # 保存圖表
    plt.savefig('PR_Polar_Trend_60-180s.png', dpi=300, bbox_inches='tight')
    print("圖表已保存為 'PR_Polar_Trend_60-180s.png'")



# 主程序
if __name__ == "__main__":
    print("繪製PR與Polar趨勢圖...")
    print("正在搜尋CSV檔案...")
    
    # 直接指定檔案的完整路徑
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_0_l1\Sub_1_0_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_0_l2\Sub_1_0_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_1_l1\Sub_1_1_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_1_l2\Sub_1_1_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_3_0_l1\Sub_3_0_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_3_0_l2\Sub_3_0_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_3_1_l1\Sub_3_1_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_3_1_l2\Sub_3_1_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 口試後\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_0_l1\Sub_7_0_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_0_l2\Sub_7_0_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_1_l1\Sub_7_1_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_1_l2\Sub_7_1_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_0_l1\Sub_9_0_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_0_l2\Sub_9_0_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_1_l1\Sub_9_1_l1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_1_l2\Sub_9_1_l2_predict_result(三取二距離)雙路徑優化選方法.csv"
    
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_2_h1\Sub_11_2_h1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_2_h2\Sub_11_2_h2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_2_h1\Sub_9_2_h1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_2_h5\Sub_9_2_h5_predict_result(三取二距離)雙路徑優化選方法.csv"
        
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_2_h2\Sub_1_2_h2_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_2_h1\Sub_1_2_h1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_2_h11\Sub_1_2_h11_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_1_2_h11\Sub_1_2_h11_predict_result(三取二距離)雙路徑優化選方法.csv"
    
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_3_2_h1\Sub_3_2_h1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_3_2_h2\Sub_3_2_h2_predict_result(三取二距離)雙路徑優化選方法.csv"
    
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_2_h3\Sub_7_2_h3_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_7_2_h4\Sub_7_2_h4_predict_result(三取二距離)雙路徑優化選方法.csv"
   
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_2_h6\Sub_9_2_h6_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_9_2_h7\Sub_9_2_h7_predict_result(三取二距離)雙路徑優化選方法.csv"
   
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_15_2_h1\Sub_15_2_h1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_15_2_h2\Sub_15_2_h2_predict_result(三取二距離)雙路徑優化選方法.csv"
   
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_18_2_h1\Sub_18_2_h1_predict_result(三取二距離)雙路徑優化選方法.csv"
    # custom_file_path = r"C:\Users\Best\Workspace\radar_PR_RR 工作一\result_lab_pc(三取二距離)雙路徑優化選方法\Sub_18_2_h2\Sub_18_2_h2_predict_result(三取二距離)雙路徑優化選方法.csv"


    ####Sub_7_0_l1 Sub_9_0_l2 Sub_11_2_h1
    # 繪製基本趨勢圖（240秒版本：60-240秒）Sub_7_2_h3
    # plot_pr_polar_trend_240s(custom_file_path)
    # 
    # 繪製基本趨勢圖（180秒版本：60-180秒）Sub_7_0_l1, Sub_7_1_l1
    plot_pr_polar_trend_180s(custom_file_path)
    
    print("\n完成！")