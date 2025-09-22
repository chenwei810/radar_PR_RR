import torch
import time

# 檢查 CUDA 是否可用並顯示相關資訊
def check_cuda_info():
    if torch.cuda.is_available():
        print("CUDA 可用，顯示卡正在運行")
        print(f"顯示卡名稱: {torch.cuda.get_device_name(0)}")
        print(f"CUDA 版本: {torch.version.cuda}")  # PyTorch 編譯時使用的 CUDA 版本
        print(f"CUDA 驅動版本: {torch.cuda.get_device_properties(0).major}.{torch.cuda.get_device_properties(0).minor}")
        print(f"CUDA 裝置總數: {torch.cuda.device_count()}")
        print(f"當前裝置索引: {torch.cuda.current_device()}")
        print(f"可用的顯示卡 RAM: {torch.cuda.get_device_properties(0).total_memory / (1024 ** 2):.2f} MB")
    else:
        print("CUDA 不可用，可能沒有 GPU 或未正確安裝 CUDA 驅動")

# 測試裝置 (CPU 或 GPU) 的速度
def test_device_speed(device):
    print(f"\n正在測試 {device} 的速度...")
    
    # 設定矩陣大小
    size = 10000
    x = torch.randn(size, size, device=device)
    y = torch.randn(size, size, device=device)
    
    # 計時開始
    start_time = time.time()
    
    # 執行矩陣乘法
    result = torch.matmul(x, y)
    
    # 同步操作以確保計算完成（特別是對於 GPU）
    if device == "cuda":
        torch.cuda.synchronize()
    
    # 計時結束
    end_time = time.time()
    
    elapsed_time = end_time - start_time
    print(f"{device} 運行時間: {elapsed_time:.4f} 秒")
    
# 測試 CUDA 和 CPU/GPU 速度的主函數
def check_system():
    check_cuda_info()
    
    # 測試速度
    if torch.cuda.is_available():
        # 測試 GPU 速度
        test_device_speed("cuda")
        
        # 測試 CPU 速度
        test_device_speed("cpu")
    else:
        print("僅測試 CPU 的速度，因為 CUDA 不可用")
        test_device_speed("cpu")

# 主程式
if __name__ == "__main__":
    check_system()
