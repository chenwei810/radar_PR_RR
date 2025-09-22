import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import glob
import warnings
warnings.filterwarnings('ignore')

# 解決中文顯示問題
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解決負號顯示問題

def analyze_correlation(file_path, output_dir='results'):
    """
    分析雷達心率數據中各通道與polar參考值的相關性
    
    Parameters:
    -----------
    file_path : str
        CSV檔案路徑
    output_dir : str
        輸出結果的目錄
    """
    # 創建輸出目錄（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 讀取數據
    print(f"正在讀取文件: {file_path}")
    df = pd.read_csv(file_path)
    
    # 基本信息
    print(f"總行數: {len(df)}")
    print(f"欄位: {', '.join(df.columns)}")
    
    # 只分析最後120秒數據
    if len(df) > 120:
        df = df.iloc[-120:].reset_index(drop=True)
        print(f"分析最後120秒數據，行數: {len(df)}")
    
    # 定義需要分析的通道
    channels = ['PR_fft_0', 'PR_fft_1', 'PR_fft_2', 'PR_p2p_0', 'PR_p2p_1', 'PR_p2p_2']
    reference = 'polar'
    
    # 確認相關欄位存在
    missing_columns = [col for col in channels + [reference] if col not in df.columns]
    if missing_columns:
        print(f"警告：以下欄位在數據中不存在: {', '.join(missing_columns)}")
        # 從列表中移除不存在的欄位
        channels = [col for col in channels if col in df.columns]
    
    if reference not in df.columns:
        print(f"錯誤：參考欄位 '{reference}' 不存在於數據中")
        return
    
    if not channels:
        print("錯誤：沒有找到任何要分析的通道")
        return
    
    # 計算相關係數
    print("\n計算皮爾森和斯皮爾曼相關係數...")
    results = []
    
    for channel in channels:
        # 移除缺失值
        valid_data = df[[channel, reference]].dropna()
        
        if len(valid_data) < 2:  # 至少需要兩個數據點才能計算相關係數
            pearson_corr, pearson_p = np.nan, np.nan
            spearman_corr, spearman_p = np.nan, np.nan
        else:
            # 皮爾森相關係數
            pearson_corr, pearson_p = pearsonr(valid_data[channel], valid_data[reference])
            # 斯皮爾曼等級相關係數
            spearman_corr, spearman_p = spearmanr(valid_data[channel], valid_data[reference])
        
        # 計算MAE和RMSE
        mae = np.mean(np.abs(valid_data[channel] - valid_data[reference]))
        rmse = np.sqrt(np.mean((valid_data[channel] - valid_data[reference])**2))
        
        results.append({
            'Channel': channel,
            'Pearson_Correlation': pearson_corr,
            'Pearson_P_Value': pearson_p,
            'Spearman_Correlation': spearman_corr,
            'Spearman_P_Value': spearman_p,
            'MAE': mae,
            'RMSE': rmse
        })
    
    # 轉換為DataFrame
    results_df = pd.DataFrame(results)
    
    # 打印結果
    print("\n相關性分析結果:")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    
    # 保存結果到CSV
    results_csv = f"{output_dir}/correlation_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"\n結果已保存至: {results_csv}")
    
    # 繪製相關係數對比圖
    plt.figure(figsize=(12, 8))
    
    # 設置雙柱狀圖
    x = np.arange(len(channels))
    width = 0.35
    
    pearson_values = results_df['Pearson_Correlation'].values
    spearman_values = results_df['Spearman_Correlation'].values
    
    plt.bar(x - width/2, pearson_values, width, label='Pearson', color='skyblue')
    plt.bar(x + width/2, spearman_values, width, label='Spearman', color='lightcoral')
    
    # 使用英文標籤
    plt.xlabel('Channel')
    plt.ylabel('Correlation')
    plt.title('Correlation Comparison Between Channels and Reference')
    plt.xticks(x, channels, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    correlation_plot = f"{output_dir}/correlation_plot.png"
    plt.savefig(correlation_plot)
    print(f"相關係數對比圖已保存至: {correlation_plot}")
    
    # 繪製誤差對比圖
    plt.figure(figsize=(12, 8))
    
    mae_values = results_df['MAE'].values
    rmse_values = results_df['RMSE'].values
    
    plt.bar(x - width/2, mae_values, width, label='MAE', color='lightgreen')
    plt.bar(x + width/2, rmse_values, width, label='RMSE', color='plum')
    
    # 使用英文標籤
    plt.xlabel('Channel')
    plt.ylabel('Error')
    plt.title('Measurement Error Comparison Between Channels and Reference')
    plt.xticks(x, channels, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    error_plot = f"{output_dir}/error_plot.png"
    plt.savefig(error_plot)
    print(f"誤差對比圖已保存至: {error_plot}")
    
    # 時間序列穩定性分析
    print("\n進行時間序列穩定性分析...")
    
    # 將數據分成4段，每段30秒
    segment_size = len(df) // 4
    segments = [df.iloc[i*segment_size:(i+1)*segment_size] for i in range(4)]
    
    segment_results = []
    
    for seg_idx, segment in enumerate(segments):
        seg_start = seg_idx * segment_size
        seg_end = (seg_idx + 1) * segment_size - 1
        
        for channel in channels:
            # 移除缺失值
            valid_data = segment[[channel, reference]].dropna()
            
            if len(valid_data) < 2:
                pearson_corr, pearson_p = np.nan, np.nan
                spearman_corr, spearman_p = np.nan, np.nan
            else:
                # 皮爾森相關係數
                pearson_corr, pearson_p = pearsonr(valid_data[channel], valid_data[reference])
                # 斯皮爾曼等級相關係數
                spearman_corr, spearman_p = spearmanr(valid_data[channel], valid_data[reference])
            
            segment_results.append({
                'Segment': f"Seg{seg_idx+1} ({seg_start}-{seg_end})",
                'Channel': channel,
                'Pearson_Correlation': pearson_corr,
                'Spearman_Correlation': spearman_corr
            })
    
    # 轉換為DataFrame
    segment_df = pd.DataFrame(segment_results)
    
    # 保存結果到CSV
    segment_csv = f"{output_dir}/segment_correlation.csv"
    segment_df.to_csv(segment_csv, index=False)
    print(f"分段相關係數已保存至: {segment_csv}")
    
    # 繪製分段相關係數熱圖
    plt.figure(figsize=(14, 10))
    
    # 將數據重塑為適合熱圖的格式
    heatmap_data = segment_df.pivot(index='Channel', columns='Segment', values='Pearson_Correlation')
    
    sns.heatmap(heatmap_data, annot=True, cmap='coolwarm', vmin=-1, vmax=1, center=0, fmt='.3f')
    plt.title('Pearson Correlation in Different Time Segments')
    plt.tight_layout()
    
    segment_plot = f"{output_dir}/segment_correlation_heatmap.png"
    plt.savefig(segment_plot)
    print(f"分段相關係數熱圖已保存至: {segment_plot}")
    
    # 計算相關係數的時間穩定性（標準差）
    stability = segment_df.groupby('Channel')[['Pearson_Correlation', 'Spearman_Correlation']].std()
    
    # 保存穩定性結果
    stability_csv = f"{output_dir}/correlation_stability.csv"
    stability.to_csv(stability_csv)
    print(f"相關係數穩定性已保存至: {stability_csv}")
    
    # 繪製穩定性對比圖
    plt.figure(figsize=(12, 6))
    
    stability.plot(kind='bar', color=['skyblue', 'lightcoral'])
    plt.title('Correlation Stability Over Time (Standard Deviation)')
    plt.ylabel('Standard Deviation')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    stability_plot = f"{output_dir}/correlation_stability_plot.png"
    plt.savefig(stability_plot)
    print(f"穩定性對比圖已保存至: {stability_plot}")
    
    # 計算綜合評分
    print("\n計算綜合評分...")
    
    # 對於每個通道
    overall_scores = []
    
    for channel in channels:
        # 相關係數 (絕對值越高越好)
        pearson_corr = results_df.loc[results_df['Channel'] == channel, 'Pearson_Correlation'].values[0]
        pearson_score = abs(pearson_corr)
        
        # 誤差 (越低越好)
        mae = results_df.loc[results_df['Channel'] == channel, 'MAE'].values[0]
        max_mae = results_df['MAE'].max()
        error_score = 1 - (mae / max_mae) if max_mae > 0 else 0
        
        # 穩定性 (標準差越低越好)
        if channel in stability.index:
            stability_value = stability.loc[channel, 'Pearson_Correlation']
            max_stability = stability['Pearson_Correlation'].max()
            stability_score = 1 - (stability_value / max_stability) if max_stability > 0 else 1
        else:
            stability_score = 0
        
        # 綜合評分 (加權平均)
        overall = (pearson_score * 0.5) + (error_score * 0.3) + (stability_score * 0.2)
        
        overall_scores.append({
            'Channel': channel,
            'Pearson_Score': pearson_score,
            'Error_Score': error_score,
            'Stability_Score': stability_score,
            'Overall_Score': overall
        })
    
    # 轉換為DataFrame
    scores_df = pd.DataFrame(overall_scores)
    
    # 找出最佳通道
    best_channel = scores_df.loc[scores_df['Overall_Score'].idxmax()]
    
    # 保存綜合評分
    scores_csv = f"{output_dir}/overall_scores.csv"
    scores_df.to_csv(scores_csv, index=False)
    print(f"綜合評分已保存至: {scores_csv}")
    
    # 繪製綜合評分對比圖
    plt.figure(figsize=(14, 8))
    
    x = np.arange(len(channels))
    width = 0.2
    
    plt.bar(x - width*1.5, scores_df['Pearson_Score'], width, label='Correlation Score', color='skyblue')
    plt.bar(x - width/2, scores_df['Error_Score'], width, label='Error Score', color='lightgreen')
    plt.bar(x + width/2, scores_df['Stability_Score'], width, label='Stability Score', color='plum')
    plt.bar(x + width*1.5, scores_df['Overall_Score'], width, label='Overall Score', color='orange')
    
    plt.xlabel('Channel')
    plt.ylabel('Score')
    plt.title('Overall Score Comparison Between Channels')
    plt.xticks(x, channels, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    scores_plot = f"{output_dir}/overall_scores_plot.png"
    plt.savefig(scores_plot)
    print(f"綜合評分對比圖已保存至: {scores_plot}")
    
    # 輸出最佳通道結果
    print(f"\n最佳通道: {best_channel['Channel']}")
    print(f"皮爾森相關係數: {results_df.loc[results_df['Channel'] == best_channel['Channel'], 'Pearson_Correlation'].values[0]:.4f}")
    print(f"斯皮爾曼相關係數: {results_df.loc[results_df['Channel'] == best_channel['Channel'], 'Spearman_Correlation'].values[0]:.4f}")
    print(f"MAE: {results_df.loc[results_df['Channel'] == best_channel['Channel'], 'MAE'].values[0]:.4f}")
    print(f"綜合評分: {best_channel['Overall_Score']:.4f}")
    
    # 返回分析結果
    return {
        'results_df': results_df,
        'segment_df': segment_df,
        'stability': stability,
        'scores_df': scores_df,
        'best_channel': best_channel['Channel']
    }

def channel_selection_dynamic(file_path, window_size=10, step_size=1):
    """
    實現動態通道選擇方法
    
    Parameters:
    -----------
    file_path : str
        CSV檔案路徑
    window_size : int
        用於計算相關係數的滑動窗口大小（秒）
    step_size : int
        更新選擇的步長（秒）
    """
    # 讀取數據
    df = pd.read_csv(file_path)
    
    # 只分析最後120秒數據
    if len(df) > 120:
        df = df.iloc[-120:].reset_index(drop=True)
    
    # 定義需要分析的通道
    channels = ['PR_fft_0', 'PR_fft_1', 'PR_fft_2', 'PR_p2p_0', 'PR_p2p_1', 'PR_p2p_2']
    reference = 'polar'
    
    # 確認相關欄位存在
    missing_columns = [col for col in channels + [reference] if col not in df.columns]
    channels = [col for col in channels if col in df.columns and col not in missing_columns]
    
    if reference not in df.columns or not channels:
        print("錯誤：缺少必要的欄位")
        return
    
    # 結果容器
    selected_channels = []
    selected_values = []
    
    # 按步長遍歷數據
    for i in range(0, len(df) - window_size, step_size):
        window = df.iloc[i:i+window_size]
        
        # 計算窗口內各通道與參考值的相關係數
        best_channel = None
        best_corr = -float('inf')  # 初始為負無窮大
        
        for channel in channels:
            # 移除缺失值
            valid_data = window[[channel, reference]].dropna()
            
            if len(valid_data) >= 2:  # 至少需要兩個數據點
                corr, _ = pearsonr(valid_data[channel], valid_data[reference])
                
                # 更新最佳通道（按相關係數絕對值）
                if abs(corr) > abs(best_corr):
                    best_corr = corr
                    best_channel = channel
        
        # 紀錄選擇的通道
        if best_channel:
            selected_channels.append(best_channel)
            # 獲取當前時間點的最佳通道估計值
            if i + window_size < len(df):
                selected_values.append(df.loc[i + window_size, best_channel])
            else:
                selected_values.append(df.loc[len(df) - 1, best_channel])
    
    # 計算動態選擇的結果
    if selected_values and len(selected_values) == len(df) - window_size:
        # 計算與參考值的相關係數
        reference_values = df.iloc[window_size:][reference].values
        
        if len(reference_values) == len(selected_values):
            dynamic_corr, _ = pearsonr(selected_values, reference_values)
            dynamic_mae = np.mean(np.abs(np.array(selected_values) - reference_values))
            
            print(f"\n動態選擇方法結果:")
            print(f"與參考值的皮爾森相關係數: {dynamic_corr:.4f}")
            print(f"平均絕對誤差 (MAE): {dynamic_mae:.4f}")
            
            # 統計各通道被選擇的次數
            channel_counts = {}
            for ch in channels:
                channel_counts[ch] = selected_channels.count(ch)
            
            print("\n各通道被選擇的次數:")
            for ch, count in channel_counts.items():
                percentage = (count / len(selected_channels)) * 100
                print(f"{ch}: {count} 次 ({percentage:.1f}%)")
            
            # 繪製動態選擇結果
            plt.figure(figsize=(15, 10))
            
            # 繪製參考值
            plt.plot(df.index[window_size:], reference_values, 'k-', label='Reference', linewidth=2)
            
            # 繪製動態選擇的估計值
            plt.plot(df.index[window_size:], selected_values, 'r--', label='Dynamic Selection', linewidth=2, alpha=0.7)
            
            # 添加背景顏色表示選擇的通道
            unique_channels = list(set(channels))
            colors = plt.cm.tab10(np.linspace(0, 1, len(unique_channels)))
            channel_color_map = {ch: colors[i] for i, ch in enumerate(unique_channels)}
            
            for i, ch in enumerate(selected_channels):
                plt.axvspan(df.index[window_size + i], 
                           df.index[min(window_size + i + step_size, len(df) - 1)],
                           alpha=0.2, color=channel_color_map[ch])
            
            # 添加圖例
            handles, labels = plt.gca().get_legend_handles_labels()
            for ch, color in channel_color_map.items():
                patch = plt.Rectangle((0, 0), 1, 1, color=color, alpha=0.2)
                handles.append(patch)
                labels.append(f"Selected: {ch}")
            
            plt.legend(handles, labels, loc='upper right')
            plt.xlabel('Time (Frame)')
            plt.ylabel('Heart Rate (BPM)')
            plt.title(f'Heart Rate Estimation Using Dynamic Selection\nCorrelation: {dynamic_corr:.4f}, MAE: {dynamic_mae:.4f}')
            plt.grid(True, alpha=0.3)
            
            plt.savefig('results/dynamic_selection_result.png')
            print("\n動態選擇結果圖已保存至: results/dynamic_selection_result.png")
    
    return {
        'selected_channels': selected_channels,
        'selected_values': selected_values
    }

def channel_selection_weighted(file_path, window_size=10, update_interval=5):
    """
    實現加權平均法通道選擇
    
    Parameters:
    -----------
    file_path : str
        CSV檔案路徑
    window_size : int
        用於計算權重的滑動窗口大小（秒）
    update_interval : int
        更新權重的間隔（秒）
    """
    # 讀取數據
    df = pd.read_csv(file_path)
    
    # 只分析最後120秒數據
    if len(df) > 120:
        df = df.iloc[-120:].reset_index(drop=True)
    
    # 定義需要分析的通道
    channels = ['PR_fft_0', 'PR_fft_1', 'PR_fft_2', 'PR_p2p_0', 'PR_p2p_1', 'PR_p2p_2']
    reference = 'polar'
    
    # 確認相關欄位存在
    missing_columns = [col for col in channels + [reference] if col not in df.columns]
    channels = [col for col in channels if col in df.columns and col not in missing_columns]
    
    if reference not in df.columns or not channels:
        print("錯誤：缺少必要的欄位")
        return
    
    # 結果容器
    weighted_values = []
    weights_history = []
    
    # 按更新間隔遍歷數據
    for i in range(0, len(df) - window_size, update_interval):
        # 計算權重的窗口
        window = df.iloc[i:i+window_size]
        
        # 計算窗口內各通道與參考值的相關係數和MAE
        channel_weights = {}
        
        for channel in channels:
            # 移除缺失值
            valid_data = window[[channel, reference]].dropna()
            
            if len(valid_data) >= 2:  # 至少需要兩個數據點
                corr, _ = pearsonr(valid_data[channel], valid_data[reference])
                mae = np.mean(np.abs(valid_data[channel] - valid_data[reference]))
                
                # 使用相關係數絕對值和MAE反比計算權重
                # 避免除以零
                if mae > 0:
                    weight = abs(corr) / mae
                else:
                    weight = abs(corr) * 100  # 當MAE為0時給予高權重
                
                channel_weights[channel] = max(0, weight)  # 確保權重非負
        
        # 歸一化權重
        total_weight = sum(channel_weights.values())
        if total_weight > 0:
            for channel in channel_weights:
                channel_weights[channel] /= total_weight
        else:
            # 如果總權重為0，使用均等權重
            for channel in channels:
                channel_weights[channel] = 1.0 / len(channels)
        
        # 記錄當前權重分配
        weights_history.append(channel_weights.copy())
        
        # 應用權重到update_interval內的每個時間點
        for j in range(i + window_size, min(i + window_size + update_interval, len(df))):
            # 計算加權心率估計值
            weighted_value = 0
            for channel in channels:
                weighted_value += df.loc[j, channel] * channel_weights[channel]
            
            weighted_values.append(weighted_value)
    
    # 計算加權方法的結果
    if weighted_values:
        # 計算與參考值的相關係數
        start_idx = window_size
        end_idx = start_idx + len(weighted_values)
        reference_values = df.iloc[start_idx:end_idx][reference].values
        
        if len(reference_values) == len(weighted_values):
            weighted_corr, _ = pearsonr(weighted_values, reference_values)
            weighted_mae = np.mean(np.abs(np.array(weighted_values) - reference_values))
            
            print(f"\n加權平均法結果:")
            print(f"與參考值的皮爾森相關係數: {weighted_corr:.4f}")
            print(f"平均絕對誤差 (MAE): {weighted_mae:.4f}")
            
            # 計算平均權重
            avg_weights = {}
            for channel in channels:
                channel_sum = sum(w[channel] for w in weights_history)
                avg_weights[channel] = channel_sum / len(weights_history)
            
            print("\n平均權重分配:")
            for ch, weight in avg_weights.items():
                print(f"{ch}: {weight:.4f} ({weight*100:.1f}%)")
            
            # 繪製加權方法結果
            plt.figure(figsize=(15, 10))
            
            # 繪製參考值
            plt.plot(df.index[start_idx:end_idx], reference_values, 'k-', label='Reference', linewidth=2)
            
            # 繪製加權估計值
            plt.plot(df.index[start_idx:end_idx], weighted_values, 'g--', label='Weighted Average', linewidth=2, alpha=0.7)
            
            # 也繪製各個通道原始值（淡色）
            for i, channel in enumerate(channels):
                plt.plot(df.index[start_idx:end_idx], df.iloc[start_idx:end_idx][channel], 
                        alpha=0.3, linestyle='-', label=f"{channel}")
            
            plt.legend(loc='upper right')
            plt.xlabel('Time (Frame)')
            plt.ylabel('Heart Rate (BPM)')
            plt.title(f'Heart Rate Estimation Using Weighted Average\nCorrelation: {weighted_corr:.4f}, MAE: {weighted_mae:.4f}')
            plt.grid(True, alpha=0.3)
            
            plt.savefig('results/weighted_average_result.png')
            print("\n加權平均法結果圖已保存至: results/weighted_average_result.png")
            
            # 繪製權重變化
            plt.figure(figsize=(15, 8))
            
            # 為每個通道創建權重序列
            weight_series = {ch: [] for ch in channels}
            for w in weights_history:
                for ch in channels:
                    weight_series[ch].append(w[ch])
            
            # 堆疊面積圖顯示權重比例
            x = range(len(weights_history))
            plt.stackplot(x, [weight_series[ch] for ch in channels], 
                         labels=channels, alpha=0.7)
            
            plt.legend(loc='upper right')
            plt.xlabel('Update Interval')
            plt.ylabel('Weight Ratio')
            plt.title('Channel Weight Changes in Weighted Average Method')
            plt.grid(True, alpha=0.3)
            
            plt.savefig('results/weight_changes.png')
            print("權重變化圖已保存至: results/weight_changes.png")
    
    return {
        'weighted_values': weighted_values,
        'weights_history': weights_history
    }

def process_all_csv_files(base_dir, json_file, output_dir='results_all'):
    """
    處理指定目錄下所有符合條件的CSV檔案
    
    Parameters:
    -----------
    base_dir : str
        基礎目錄路徑，例如 'result_lab_pc(三取二距離)雙路徑優化選方法'
    json_file : str
        包含訓練資料夾列表的JSON檔案
    output_dir : str
        輸出結果的目錄
    """
    # 創建總輸出目錄
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 讀取JSON檔案獲取訓練資料夾列表
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    train_folders = data['train']
    print(f"從JSON檔案讀取到{len(train_folders)}個訓練資料夾")
    
    # 收集所有符合條件的CSV檔案
    all_csv_files = []
    
    for folder_name in train_folders:
        # 構建資料夾路徑模式
        folder_pattern = os.path.join(base_dir, f"*{folder_name}*")
        matching_folders = glob.glob(folder_pattern)
        
        for folder in matching_folders:
            # 尋找該資料夾下所有包含predict_result的CSV檔案
            csv_pattern = os.path.join(folder, "*predict_result*.csv")
            csv_files = glob.glob(csv_pattern)
            
            if csv_files:
                all_csv_files.extend(csv_files)
                print(f"在 {folder} 中找到 {len(csv_files)} 個CSV檔案")
    
    print(f"\n總共找到 {len(all_csv_files)} 個符合條件的CSV檔案")
    
    # 如果沒有找到檔案，就結束
    if not all_csv_files:
        print("沒有找到符合條件的CSV檔案")
        return
    
    # 創建一個摘要檔案列出所有處理的檔案
    summary_file = os.path.join(output_dir, "processed_files_summary.csv")
    summary_data = []
    
    # 收集所有分析結果
    all_results = {
        'correlation': [],
        'best_channels': [],
        'dynamic_selection': [],
        'weighted_average': []
    }
    
    # 處理每個CSV檔案
    for i, csv_file in enumerate(all_csv_files):
        print(f"\n處理檔案 {i+1}/{len(all_csv_files)}: {csv_file}")
        file_name = os.path.basename(csv_file)
        folder_name = os.path.basename(os.path.dirname(csv_file))
        
        # 為每個檔案創建一個子輸出目錄
        file_output_dir = os.path.join(output_dir, f"{folder_name}_{file_name.split('.')[0]}")
        if not os.path.exists(file_output_dir):
            os.makedirs(file_output_dir)
        
        try:
            # 讀取CSV檔案
            df = pd.read_csv(csv_file)
            
            # 檢查是否包含需要的欄位
            required_columns = ['PR', 'polar']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                print(f"警告: 檔案 {file_name} 缺少必要欄位: {', '.join(missing_columns)}")
                status = "缺少欄位"
                results = None
            else:
                # 執行所有分析
                print("=" * 50)
                print(f"執行相關性分析: {csv_file}")
                results = analyze_correlation(csv_file, file_output_dir)
                
                # 動態選擇法
                print("\n執行動態選擇法...")
                dynamic_results = channel_selection_dynamic(csv_file, window_size=10, step_size=1)
                
                # 加權平均法
                print("\n執行加權平均法...")
                weighted_results = channel_selection_weighted(csv_file, window_size=10, update_interval=5)
                print("=" * 50)
                
                status = "成功分析"
                
                # 收集結果
                if results:
                    best_channel = results.get('best_channel', None)
                    pearson_corr = results['results_df'].loc[results['results_df']['Channel'] == best_channel, 'Pearson_Correlation'].values[0] if best_channel else None
                    
                    all_results['correlation'].append({
                        'file': file_name,
                        'folder': folder_name,
                        'best_channel': best_channel,
                        'pearson_correlation': pearson_corr
                    })
                    
                    all_results['best_channels'].append(best_channel)
            
            # 將處理結果添加到摘要中
            summary_data.append({
                'Folder': folder_name,
                'File': file_name,
                'Status': status,
                'Path': csv_file,
                'Output_Dir': file_output_dir,
                'Best_Channel': results.get('best_channel', None) if results else None
            })
            
        except Exception as e:
            print(f"處理檔案 {csv_file} 時出錯: {e}")
            summary_data.append({
                'Folder': folder_name,
                'File': file_name,
                'Status': f"錯誤: {e}",
                'Path': csv_file,
                'Output_Dir': file_output_dir,
                'Best_Channel': None
            })
    
    # 保存摘要
    pd.DataFrame(summary_data).to_csv(summary_file, index=False)
    print(f"\n摘要已保存至: {summary_file}")
    
    # 分析最佳通道的整體統計
    if all_results['best_channels']:
        best_channel_counts = {}
        for ch in all_results['best_channels']:
            if ch:
                best_channel_counts[ch] = best_channel_counts.get(ch, 0) + 1
        
        print("\n最佳通道統計:")
        total_count = len([ch for ch in all_results['best_channels'] if ch])
        
        for ch, count in sorted(best_channel_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_count) * 100 if total_count else 0
            print(f"{ch}: {count} 次 ({percentage:.1f}%)")
        
        # 繪製最佳通道分布圖
        plt.figure(figsize=(12, 6))
        
        channels = list(best_channel_counts.keys())
        counts = list(best_channel_counts.values())
        
        plt.bar(channels, counts, color='skyblue')
        plt.xlabel('Channel')
        plt.ylabel('Frequency')
        plt.title('Best Channel Distribution Across All Files')
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        channel_dist_plot = os.path.join(output_dir, "best_channel_distribution.png")
        plt.savefig(channel_dist_plot)
        print(f"最佳通道分布圖已保存至: {channel_dist_plot}")
    
    # 返回處理結果
    return {
        'summary': summary_data,
        'all_results': all_results
    }


import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import glob
import warnings
warnings.filterwarnings('ignore')

# 解決中文顯示問題
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False  # 解決負號顯示問題

def merge_and_analyze_all_files(base_dir, json_file, output_dir='results_combined'):
    """
    合併所有CSV檔案並進行整體相關性分析
    
    Parameters:
    -----------
    base_dir : str
        基礎目錄路徑，例如 'result_lab_pc(三取二距離)雙路徑優化選方法'
    json_file : str
        包含訓練資料夾列表的JSON檔案
    output_dir : str
        輸出結果的目錄
    """
    # 創建輸出目錄（如果不存在）
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 讀取JSON檔案獲取訓練資料夾列表
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    train_folders = data['train']
    print(f"從JSON檔案讀取到{len(train_folders)}個訓練資料夾")
    
    # 收集所有符合條件的CSV檔案
    all_csv_files = []
    
    for folder_name in train_folders:
        # 構建資料夾路徑模式
        folder_pattern = os.path.join(base_dir, f"*{folder_name}*")
        matching_folders = glob.glob(folder_pattern)
        
        for folder in matching_folders:
            # 尋找該資料夾下所有包含predict_result的CSV檔案
            csv_pattern = os.path.join(folder, "*predict_result*.csv")
            csv_files = glob.glob(csv_pattern)
            
            if csv_files:
                all_csv_files.extend(csv_files)
                print(f"在 {folder} 中找到 {len(csv_files)} 個CSV檔案")
    
    total_files = len(all_csv_files)
    print(f"\n總共找到 {total_files} 個符合條件的CSV檔案")
    
    # 如果沒有找到檔案，就結束
    if not all_csv_files:
        print("沒有找到符合條件的CSV檔案")
        return
    
    # 定義需要分析的通道
    required_channels = ['PR_fft_0', 'PR_fft_1', 'PR_fft_2', 'PR_p2p_0', 'PR_p2p_1', 'PR_p2p_2', 'polar']
    
    # 創建合併數據的空DataFrame
    combined_data = []
    file_info = []
    
    # 讀取並合併所有CSV檔案
    for i, csv_file in enumerate(all_csv_files):
        print(f"處理檔案 {i+1}/{total_files}: {os.path.basename(csv_file)}")
        
        try:
            # 讀取CSV檔案
            df = pd.read_csv(csv_file)
            
            # 檢查是否包含需要的欄位
            missing_columns = [col for col in required_channels if col not in df.columns]
            
            if missing_columns:
                print(f"警告: 檔案 {os.path.basename(csv_file)} 缺少必要欄位: {', '.join(missing_columns)}")
                continue
            
            # 只取最後120秒數據
            if len(df) > 120:
                df = df.iloc[-120:].reset_index(drop=True)
            
            # 提取必要的欄位
            df_selected = df[required_channels].copy()
            
            # 添加檔案和資料夾資訊
            file_name = os.path.basename(csv_file)
            folder_name = os.path.basename(os.path.dirname(csv_file))
            df_selected['file_name'] = file_name
            df_selected['folder_name'] = folder_name
            df_selected['file_index'] = i
            
            # 添加到合併數據中
            combined_data.append(df_selected)
            
            # 記錄文件信息
            file_info.append({
                'file_index': i,
                'file_name': file_name,
                'folder_name': folder_name,
                'path': csv_file,
                'rows': len(df_selected)
            })
            
        except Exception as e:
            print(f"處理檔案 {csv_file} 時出錯: {e}")
    
    # 檢查是否有成功讀取的文件
    if not combined_data:
        print("沒有符合條件的數據可以分析")
        return
    
    # 合併所有數據
    combined_df = pd.concat(combined_data, ignore_index=True)
    print(f"\n成功合併 {len(combined_data)} 個檔案的數據，總行數: {len(combined_df)}")
    
    # 保存合併的數據
    combined_csv = os.path.join(output_dir, "combined_data.csv")
    combined_df.to_csv(combined_csv, index=False)
    print(f"合併數據已保存至: {combined_csv}")
    
    # 保存文件信息
    file_info_df = pd.DataFrame(file_info)
    file_info_csv = os.path.join(output_dir, "file_info.csv")
    file_info_df.to_csv(file_info_csv, index=False)
    print(f"文件信息已保存至: {file_info_csv}")
    
    # 分析各通道與polar的相關性
    channels = ['PR_fft_0', 'PR_fft_1', 'PR_fft_2', 'PR_p2p_0', 'PR_p2p_1', 'PR_p2p_2']
    reference = 'polar'
    
    print("\n計算整體相關係數...")
    results = []
    
    for channel in channels:
        # 移除缺失值
        valid_data = combined_df[[channel, reference]].dropna()
        
        if len(valid_data) < 2:  # 至少需要兩個數據點才能計算相關係數
            pearson_corr, pearson_p = np.nan, np.nan
            spearman_corr, spearman_p = np.nan, np.nan
        else:
            # 皮爾森相關係數
            pearson_corr, pearson_p = pearsonr(valid_data[channel], valid_data[reference])
            # 斯皮爾曼等級相關係數
            spearman_corr, spearman_p = spearmanr(valid_data[channel], valid_data[reference])
        
        # 計算MAE和RMSE
        mae = np.mean(np.abs(valid_data[channel] - valid_data[reference]))
        rmse = np.sqrt(np.mean((valid_data[channel] - valid_data[reference])**2))
        
        results.append({
            'Channel': channel,
            'Pearson_Correlation': pearson_corr,
            'Pearson_P_Value': pearson_p,
            'Spearman_Correlation': spearman_corr,
            'Spearman_P_Value': spearman_p,
            'MAE': mae,
            'RMSE': rmse,
            'Sample_Size': len(valid_data)
        })
    
    # 轉換為DataFrame
    results_df = pd.DataFrame(results)
    
    # 打印結果
    print("\n合併數據相關性分析結果:")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    
    # 保存結果到CSV
    results_csv = os.path.join(output_dir, "combined_correlation_results.csv")
    results_df.to_csv(results_csv, index=False)
    print(f"\n結果已保存至: {results_csv}")
    
    # 繪製相關係數對比圖
    plt.figure(figsize=(12, 8))
    
    # 設置雙柱狀圖
    x = np.arange(len(channels))
    width = 0.35
    
    pearson_values = results_df['Pearson_Correlation'].values
    spearman_values = results_df['Spearman_Correlation'].values
    
    plt.bar(x - width/2, pearson_values, width, label='Pearson', color='skyblue')
    plt.bar(x + width/2, spearman_values, width, label='Spearman', color='lightcoral')
    
    # 使用英文標籤
    plt.xlabel('Channel')
    plt.ylabel('Correlation')
    plt.title('Combined Data: Correlation Comparison Between Channels and Reference')
    plt.xticks(x, channels, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    
    correlation_plot = os.path.join(output_dir, "combined_correlation_plot.png")
    plt.savefig(correlation_plot)
    print(f"相關係數對比圖已保存至: {correlation_plot}")
    
    # 繪製誤差對比圖
    plt.figure(figsize=(12, 8))
    
    mae_values = results_df['MAE'].values
    rmse_values = results_df['RMSE'].values
    
    plt.bar(x - width/2, mae_values, width, label='MAE', color='lightgreen')
    plt.bar(x + width/2, rmse_values, width, label='RMSE', color='plum')
    
    # 使用英文標籤
    plt.xlabel('Channel')
    plt.ylabel('Error')
    plt.title('Combined Data: Measurement Error Comparison Between Channels and Reference')
    plt.xticks(x, channels, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    error_plot = os.path.join(output_dir, "combined_error_plot.png")
    plt.savefig(error_plot)
    print(f"誤差對比圖已保存至: {error_plot}")
    
    # 計算按資料夾分組的相關性
    folder_results = []
    
    # 獲取所有唯一的資料夾名稱
    unique_folders = combined_df['folder_name'].unique()
    
    for folder in unique_folders:
        folder_df = combined_df[combined_df['folder_name'] == folder]
        
        for channel in channels:
            # 移除缺失值
            valid_data = folder_df[[channel, reference]].dropna()
            
            if len(valid_data) < 2:  # 至少需要兩個數據點才能計算相關係數
                pearson_corr, pearson_p = np.nan, np.nan
            else:
                # 皮爾森相關係數
                pearson_corr, pearson_p = pearsonr(valid_data[channel], valid_data[reference])
            
            folder_results.append({
                'Folder': folder,
                'Channel': channel,
                'Pearson_Correlation': pearson_corr,
                'Pearson_P_Value': pearson_p,
                'Sample_Size': len(valid_data)
            })
    
    folder_results_df = pd.DataFrame(folder_results)
    
    # 保存資料夾相關性結果
    folder_csv = os.path.join(output_dir, "folder_correlation_results.csv")
    folder_results_df.to_csv(folder_csv, index=False)
    print(f"資料夾相關性結果已保存至: {folder_csv}")
    
    # 繪製資料夾相關性熱圖
    plt.figure(figsize=(16, 12))
    
    # 將數據重塑為適合熱圖的格式
    heatmap_data = folder_results_df.pivot(index='Channel', columns='Folder', values='Pearson_Correlation')
    
    sns.heatmap(heatmap_data, annot=True, cmap='coolwarm', vmin=-1, vmax=1, center=0, fmt='.3f')
    plt.title('Pearson Correlation by Folder')
    plt.tight_layout()
    
    folder_plot = os.path.join(output_dir, "folder_correlation_heatmap.png")
    plt.savefig(folder_plot)
    print(f"資料夾相關性熱圖已保存至: {folder_plot}")
    
    # 計算綜合評分
    print("\n計算綜合評分...")
    
    # 計算通道穩定性（相關係數標準差）
    stability = folder_results_df.groupby('Channel')['Pearson_Correlation'].std().reset_index()
    stability.columns = ['Channel', 'Correlation_StdDev']
    
    # 對於每個通道
    overall_scores = []
    
    for channel in channels:
        # 相關係數 (絕對值越高越好)
        pearson_corr = results_df.loc[results_df['Channel'] == channel, 'Pearson_Correlation'].values[0]
        pearson_score = abs(pearson_corr)
        
        # 誤差 (越低越好)
        mae = results_df.loc[results_df['Channel'] == channel, 'MAE'].values[0]
        max_mae = results_df['MAE'].max()
        error_score = 1 - (mae / max_mae) if max_mae > 0 else 0
        
        # 穩定性 (標準差越低越好)
        stability_value = stability.loc[stability['Channel'] == channel, 'Correlation_StdDev'].values[0]
        max_stability = stability['Correlation_StdDev'].max()
        stability_score = 1 - (stability_value / max_stability) if max_stability > 0 else 1
        
        # 綜合評分 (加權平均)
        overall = (pearson_score * 0.5) + (error_score * 0.3) + (stability_score * 0.2)
        
        overall_scores.append({
            'Channel': channel,
            'Pearson_Score': pearson_score,
            'Error_Score': error_score,
            'Stability_Score': stability_score,
            'Overall_Score': overall
        })
    
    # 轉換為DataFrame
    scores_df = pd.DataFrame(overall_scores)
    
    # 找出最佳通道
    best_channel = scores_df.loc[scores_df['Overall_Score'].idxmax()]
    
    # 保存綜合評分
    scores_csv = os.path.join(output_dir, "combined_overall_scores.csv")
    scores_df.to_csv(scores_csv, index=False)
    print(f"綜合評分已保存至: {scores_csv}")
    
    # 繪製綜合評分對比圖
    plt.figure(figsize=(14, 8))
    
    x = np.arange(len(channels))
    width = 0.2
    
    plt.bar(x - width*1.5, scores_df['Pearson_Score'], width, label='Correlation Score', color='skyblue')
    plt.bar(x - width/2, scores_df['Error_Score'], width, label='Error Score', color='lightgreen')
    plt.bar(x + width/2, scores_df['Stability_Score'], width, label='Stability Score', color='plum')
    plt.bar(x + width*1.5, scores_df['Overall_Score'], width, label='Overall Score', color='orange')
    
    plt.xlabel('Channel')
    plt.ylabel('Score')
    plt.title('Combined Data: Overall Score Comparison Between Channels')
    plt.xticks(x, channels, rotation=45)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    
    scores_plot = os.path.join(output_dir, "combined_overall_scores_plot.png")
    plt.savefig(scores_plot)
    print(f"綜合評分對比圖已保存至: {scores_plot}")
    
    # 輸出最佳通道結果
    print(f"\n最佳通道: {best_channel['Channel']}")
    print(f"皮爾森相關係數: {results_df.loc[results_df['Channel'] == best_channel['Channel'], 'Pearson_Correlation'].values[0]:.4f}")
    print(f"斯皮爾曼相關係數: {results_df.loc[results_df['Channel'] == best_channel['Channel'], 'Spearman_Correlation'].values[0]:.4f}")
    print(f"MAE: {results_df.loc[results_df['Channel'] == best_channel['Channel'], 'MAE'].values[0]:.4f}")
    print(f"綜合評分: {best_channel['Overall_Score']:.4f}")
    
    # 分析資料夾之間的一致性
    if len(unique_folders) > 1:
        print("\n分析資料夾之間的一致性...")
        
        # 計算每個資料夾中的最佳通道
        folder_best_channels = []
        
        for folder in unique_folders:
            folder_results = folder_results_df[folder_results_df['Folder'] == folder]
            if not folder_results.empty:
                best_ch = folder_results.loc[folder_results['Pearson_Correlation'].abs().idxmax()]
                folder_best_channels.append({
                    'Folder': folder,
                    'Best_Channel': best_ch['Channel'],
                    'Pearson_Correlation': best_ch['Pearson_Correlation']
                })
        
        # 轉換為DataFrame
        folder_best_df = pd.DataFrame(folder_best_channels)
        
        # 保存資料夾最佳通道
        folder_best_csv = os.path.join(output_dir, "folder_best_channels.csv")
        folder_best_df.to_csv(folder_best_csv, index=False)
        print(f"資料夾最佳通道已保存至: {folder_best_csv}")
        
        # 統計最佳通道頻率
        best_channel_counts = folder_best_df['Best_Channel'].value_counts().reset_index()
        best_channel_counts.columns = ['Channel', 'Count']
        best_channel_counts['Percentage'] = best_channel_counts['Count'] / len(folder_best_df) * 100
        
        # 繪製最佳通道分布圖
        plt.figure(figsize=(12, 6))
        
        plt.bar(best_channel_counts['Channel'], best_channel_counts['Count'], color='skyblue')
        plt.xlabel('Channel')
        plt.ylabel('Frequency')
        plt.title('Best Channel Distribution Across Folders')
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        channel_dist_plot = os.path.join(output_dir, "folder_best_channel_distribution.png")
        plt.savefig(channel_dist_plot)
        print(f"資料夾最佳通道分布圖已保存至: {channel_dist_plot}")
        
        # 打印最佳通道分布
        print("\n各資料夾最佳通道分布:")
        for _, row in best_channel_counts.iterrows():
            print(f"{row['Channel']}: {row['Count']} 個資料夾 ({row['Percentage']:.1f}%)")
    
    return {
        'combined_df': combined_df,
        'results_df': results_df,
        'scores_df': scores_df,
        'best_channel': best_channel['Channel'],
        'folder_results': folder_results_df
    }

# # 使用範例
# if __name__ == "__main__":
#     base_directory = "result_lab_pc(三取二距離)雙路徑優化選方法"  # 替換為您的基礎目錄
#     json_file_path = "dataset_split_thesis_wc.json"  # 替換為您的JSON檔案路徑
    
#     process_all_csv_files(base_directory, json_file_path)


if __name__ == "__main__":
    base_directory = "result_lab_pc(三取二距離)雙路徑優化選方法"  # 替換為您的基礎目錄
    json_file_path = "dataset_split_thesis_wc.json"  # 替換為您的JSON檔案路徑
    
    merge_and_analyze_all_files(base_directory, json_file_path)