import torch
import torch.nn as nn
from torchsummary import summary
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import model_tool
import wandb
from datetime import datetime
from lion_pytorch import Lion
def load_data_train(folder_path):
    input_data=[]
    output_data=[]
    folder_list = os.listdir(folder_path+'train/')
    # print(folder_list)
    print(f'training_data_size={len(folder_list)}')
    for name in folder_list:
        csv_data=pd.read_csv(folder_path+'train/'+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append([csv_data[3][0]])

    folder_simu_list = os.listdir(folder_path+'simu/')
    print(f'simu_data_size={len(folder_simu_list)}')
    for name in folder_simu_list:
        csv_data=pd.read_csv(folder_path+'simu/'+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append([csv_data[3][0]])

    # folder_train_4_list = os.listdir(folder_path+'train_4/')
    # print(f'train4_data_size={len(folder_train_4_list)}')
    # for name in folder_train_4_list:
    #     csv_data=pd.read_csv(folder_path+'train_4/'+name,header=None)
    #     input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
    #     output_data.append([csv_data[3][0]])
    return input_data,output_data
def load_data_val(folder_path):
    folder_list = os.listdir(folder_path)
    # print(folder_list)
    print(f'val_data_size={len(folder_list)}')
    input_data=[]
    output_data=[]
    for name in folder_list:
        csv_data=pd.read_csv(folder_path+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append([csv_data[3][0]])
    return input_data,output_data
def load_data_run(folder_path):
    folder_list = os.listdir(folder_path)
    # print(folder_list)
    print(f'run_data_size={len(folder_list)}')
    input_data=[]
    output_data=[]
    for name in folder_list:
        csv_data=pd.read_csv(folder_path+name,header=None)
        input_data.append([list(csv_data[0]),list(csv_data[1]),list(csv_data[2])])
        output_data.append([csv_data[3][0]])
    return input_data,output_data
def data_analy(model,input_data,output_data,test_dataset,device):
    model.eval()
    less_then_six_count=0
    mae=0
    rmse=0

    for i in range(len(input_data)):
        output_tensor = model(torch.tensor([input_data[i]], dtype=torch.float32).to(device))
        mae+=abs(float(output_tensor[0][0])-output_data[i][0])
        rmse+=abs(float(output_tensor[0][0])-output_data[i][0])*abs(float(output_tensor[0][0])-output_data[i][0])
        if abs(float(output_tensor[0][0])-output_data[i][0])<6:
            less_then_six_count+=1
    print(f'acc={less_then_six_count/len(input_data)}')
    print(f'MAE={mae/len(input_data)}')
    print(f'RMSE={(rmse/len(input_data))**0.5}')
    
    less_then_six_count_test=0
    mae_test=0
    rmse_test=0
    for i in range(len(test_dataset)):
        output_tensor = model(torch.tensor([test_dataset[i][0].tolist()], dtype=torch.float32).to(device))
        mae_test+=abs(float(output_tensor[0][0])-test_dataset[i][1])
        rmse_test+=abs(float(output_tensor[0][0])-test_dataset[i][1])*abs(float(output_tensor[0][0])-test_dataset[i][1])
        if abs(float(output_tensor[0][0])-test_dataset[i][1])<6:
            less_then_six_count_test+=1
    
    print(f'acc={less_then_six_count_test/len(test_dataset)}')
    print(f'MAE={mae_test/len(test_dataset)}')
    print(f'RMSE={(rmse_test/len(test_dataset))**0.5}')
    return less_then_six_count/len(input_data),mae/len(input_data),(rmse/len(input_data))**0.5,less_then_six_count_test/len(test_dataset),mae_test/len(test_dataset),(rmse_test/len(test_dataset))**0.5
def main(folder_path):
    # 檢查是否可以使用 CUDA
    cuda_available = torch.cuda.is_available()
    # 顯示 CUDA 是否可用
    print(f"CUDA 可用: {cuda_available}")
    # 如果 CUDA 可用，顯示使用的設備
    if cuda_available:
        print(f"GPU 名稱: {torch.cuda.get_device_name(0)}")
        print(f"CUDA 版本: {torch.version.cuda}")

    # 記錄開始時間
    start_time = datetime.now()
    print(f"開始時間: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    dt_datetime = datetime.now()
    str_datetime = datetime.strftime(dt_datetime, '%Y-%m-%d %H:%M:%S') 
    epochs=10000
    batch_size=512
    lr=0.001
    min_loc=[0,900]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # 初始化wandb
#     wandb.init(
#     entity="BEST_LAB",  # 改成您的個人帳號
#     project="radar_thermal_PR_RR",  # 這會在您的帳號下創建新項目
#     name=f"experiment_{str_datetime}",
#     config={
#         "model": "MyModel1D_4",
#         "epochs": epochs,
#         "batch_size": batch_size,
#         "learning_rate": lr,
#         "optimizer": "Adam"
#     }
# )

    # model = model_tool.MyModel1D_4(input_size=10).to(device)
    # model = model_tool.MyModel1D_4_SE(input_size=10).to(device)
    # model = model_tool.SNet().to(device)
    model = model_tool.ResNet1D18().to(device)
    # model = model_tool.ResNet1D50().to(device)
    # model = model_tool.MyModel1D_4_ResNet_AutoSelect().to(device)
    print(summary(model,(3,200)))
    # 定義損失函數和優化器
    criterion = nn.MSELoss()
    criterion_L1 = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # optimizer = Lion(model.parameters(), lr=lr, weight_decay=1e-2)
    input_data,output_data =load_data_train('./deeplearning/dataset_10s/')
    print(f'input data shape={np.array(input_data).shape}')
    print(f'output data shape={np.array(output_data).shape}')
    input_data_tensor=torch.tensor(input_data, dtype=torch.float32).to(device)
    output_data_tensor=torch.tensor(output_data, dtype=torch.float32).to(device)
    # print(output_data)
    train_dataset = TensorDataset(input_data_tensor, output_data_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)


    # train_size = int(0.8 * len(dataset))
    # val_size = len(dataset) - train_size
    # train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(0))
    input_data_val,output_data_val =load_data_val('./deeplearning/dataset_10s/val/')
    print(f'input data shape={np.array(input_data_val).shape}')
    print(f'output data shape={np.array(output_data_val).shape}')
    input_data_val_tensor=torch.tensor(input_data_val, dtype=torch.float32).to(device)
    output_data_val_tensor=torch.tensor(output_data_val, dtype=torch.float32).to(device)
    # print(output_data)
    val_dataset = TensorDataset(input_data_val_tensor, output_data_val_tensor)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    input_data_run,output_data_run =load_data_run('./deeplearning/dataset_10s/run/')
    print(f'input data shape={np.array(input_data_run).shape}')
    print(f'output data shape={np.array(output_data_run).shape}')
    input_data_run_tensor=torch.tensor(input_data_run, dtype=torch.float32).to(device)
    output_data_run_tensor=torch.tensor(output_data_run, dtype=torch.float32).to(device)
    # print(output_data)
    run_dataset = TensorDataset(input_data_run_tensor, output_data_run_tensor)
    run_loader = DataLoader(run_dataset, batch_size=batch_size, shuffle=False)


    train_loss_list=[]
    val_loss_list=[]
    run_loss_list=[]
    acc,mae,rmse,acc_test,mae_test,rmse_test=0,100,100,0,100,100
    # 訓練模型
    lambda_reg = 0.01
    for epoch in range(epochs):
        running_loss = 0.0
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            l2_reg = torch.tensor(0., requires_grad=True)
            for param in model.parameters():
                l2_reg = torch.norm(param)**2
            
            loss += lambda_reg * l2_reg
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # optimizer.zero_grad()
            running_loss += loss.item()
            # print(loss.item())
        # 輸出每個epoch的平均損失
        model.eval()
        with torch.no_grad():
            val_loss=0
            val_loss_l1=0
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                # print(outputs[0][0])
                # print(targets[0][0])
                # print('----------')
                loss = criterion(outputs, targets)
                loss_l1 = criterion_L1(outputs, targets)
                val_loss += loss.item()
                val_loss_l1 += loss_l1.item()
            run_loss=0
            run_loss_l1=0
            for inputs, targets in run_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                # print(outputs[0][0])
                # print(targets[0][0])
                # print('----------')
                loss = criterion(outputs, targets)
                loss_l1 = criterion_L1(outputs, targets)
                run_loss += loss.item()
                run_loss_l1 += loss_l1.item()
        if (running_loss/len(train_loader))<30:
            if min_loc[1]>(val_loss/len(val_loader)):
                # print(epoch)
                min_loc[0]=epoch
                min_loc[1]=val_loss/len(val_loader)
                with open('./deeplearning/dataset_10s/loss.txt', 'a') as f:
                    f.write(f"{min_loc} {run_loss_l1/len(run_loader)}\n")
                # print(min_loc,file=file0)
                print(min_loc)
        torch.save(model, f'./deeplearning/dataset_10s/model/model_{epoch}.pth')
        if epoch%100==1 and epoch>1:
            torch.save(model, f'./deeplearning/dataset_10s/model/model_{epoch}.pth')
            acc,mae,rmse,acc_test,mae_test,rmse_test=data_analy(model,input_data,output_data,val_dataset,device)
        train_loss_list.append(running_loss/len(train_loader))
        val_loss_list.append(val_loss/len(val_loader))
        print(f"Epoch {epoch}, Loss: {running_loss/len(train_loader)}\t vali loss={val_loss/len(val_loader)}  L1={val_loss_l1/len(val_loader)}\t run loss={run_loss/len(run_loader)}  L1={run_loss_l1/len(run_loader)}")
        # wandb.log({"trainging_loss": running_loss/len(train_loader),
        #  "validation_loss": val_loss/len(val_loader),
        #  "validation_MAE": val_loss_l1/len(val_loader),
        #  "accuracy":acc,
        #  "MAE":mae,
        #  "RMSE":rmse,
        #  "accuracy_test":acc_test,
        #  "MAE_test":mae_test,
        #  "RMSE_test":rmse_test,
        #  })
        # 記錄到wandb
        # wandb.log({
        #     "epoch": epoch,
        #     "training_loss": running_loss/len(train_loader),
        #     "validation_loss": val_loss/len(val_loader),
        #     "validation_MAE": val_loss_l1/len(val_loader),
        #     "run_loss": run_loss/len(run_loader),
        #     "run_MAE": run_loss_l1/len(run_loader),
        #     "accuracy": acc,
        #     "MAE": mae,
        #     "RMSE": rmse,
        #     "accuracy_test": acc_test,
        #     "MAE_test": mae_test,
        #     "RMSE_test": rmse_test,
        #     "learning_rate": optimizer.param_groups[0]['lr']
        # })
    # with open('train_loss.txt', 'w') as f:
    #     for loss in train_loss_list:
    #         f.write(f"{loss}\n")
    # with open('val_loss.txt', 'w') as f:
    #     for loss in val_loss_list:
    #         f.write(f"{loss}\n")
    
    # plt.plot(train_loss_list, label='Train Loss')
    # plt.plot(val_loss_list, label='Val Loss')
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.title('Training and Validation Loss')
    # plt.legend()
    # plt.show()
    wandb.finish()
    # 記錄結束時間
    end_time = datetime.now()
    print(f"結束時間: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    # 計算並顯示總運行時間
    total_time = end_time - start_time
    print(f"總訓練時間: {total_time}")

if __name__ == '__main__':

    # path_folder='./data_4s_nosimu/'
    path_folder='./dataset_10s/'
    main(path_folder)