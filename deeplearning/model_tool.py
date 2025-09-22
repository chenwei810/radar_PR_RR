import torch
from torchsummary import summary
import torch.nn as nn
class MyModel1D(nn.Module):
    def __init__(self):
        super(MyModel1D, self).__init__()
        #feature generator
        self.conv1d_1_1 = nn.Conv1d(in_channels=3, out_channels=5, kernel_size=100, padding='same')
        self.activation_SELU_1_1 = nn.SELU() 
        self.conv1d_1_2 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=50, padding='same')
        self.activation_Tanh_1_2 = nn.Tanh()
        self.pooling_1_1 = nn.MaxPool1d(kernel_size=3, stride=3) 
        #feature extractor
        self.conv1d_2_1 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=5, padding='same')
        self.activation_Tanh_2_1 = nn.Tanh()
        self.conv1d_2_2 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=5, padding='same')
        self.activation_Tanh_2_2 = nn.Tanh()
        self.pooling_2_8 = nn.MaxPool1d(kernel_size=3, stride=3) 
        #weight predictor
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)  # 添加 dropout 层
        self.fc = nn.Linear(110, 1)  # 全連接層
        self.activation_SELU_3_1 = nn.SELU() 

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)

        x = self.pooling_1_1(x)
        #feature extractor
        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        x = self.pooling_2_8(x)

        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x
class MyModel1D_2(nn.Module):
    def __init__(self):
        super(MyModel1D_2, self).__init__()
        #feature generator
        self.conv1d_1_1 = nn.Conv1d(in_channels=3, out_channels=5, kernel_size=50, padding='same')
        self.activation_SELU_1_1 = nn.SELU() 
        self.conv1d_1_2 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=50, padding='same')
        self.activation_Tanh_1_2 = nn.Tanh()
        self.pooling_1_1 = nn.MaxPool1d(kernel_size=3, stride=3) 
        #feature extractor
        self.conv1d_2_1 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=20, padding='same')
        self.activation_Tanh_2_1 = nn.Tanh()
        self.conv1d_2_2 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=10, padding='same')
        self.activation_Tanh_2_2 = nn.Tanh()
        self.conv1d_2_3 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=10, padding='same')
        self.activation_Tanh_2_3 = nn.Tanh()
        self.pooling_2_8 = nn.MaxPool1d(kernel_size=3, stride=3) 
        #weight predictor
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)  # 添加 dropout 层
        self.fc = nn.Linear(110, 1)  # 全連接層
        self.activation_SELU_3_1 = nn.SELU() 

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)

        x = self.pooling_1_1(x)
        #feature extractor
        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        x = self.conv1d_2_3(x)
        x = self.activation_Tanh_2_3(x)
        x = self.pooling_2_8(x)
        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x
class MyModel1D_3(nn.Module):
    def __init__(self):
        super(MyModel1D_3, self).__init__()
        #feature generator
        self.conv1d_1_1 = nn.Conv1d(in_channels=3, out_channels=5, kernel_size=50, padding='same')
        self.activation_SELU_1_1 = nn.SELU() 
        self.conv1d_1_2 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=50, padding='same')
        self.activation_Tanh_1_2 = nn.Tanh()
        self.pooling_1_1 = nn.MaxPool1d(kernel_size=3, stride=3) 
        #feature extractor
        self.conv1d_2_1 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=20, padding='same')
        self.activation_Tanh_2_1 = nn.Tanh()
        self.conv1d_2_2 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=10, padding='same')
        self.activation_Tanh_2_2 = nn.Tanh()
        
        self.pooling_2_8 = nn.MaxPool1d(kernel_size=3, stride=3) 
        self.conv1d_2_3 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=10, padding='same')
        self.activation_Tanh_2_3 = nn.Tanh()
        self.conv1d_2_4 = nn.Conv1d(in_channels=5, out_channels=5, kernel_size=10, padding='same')
        self.activation_Tanh_2_4 = nn.Tanh()
        self.pooling_2_9 = nn.MaxPool1d(kernel_size=3, stride=3) 
        #weight predictor
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)  # 添加 dropout 层
        self.fc = nn.Linear(35, 1)  # 全連接層
        self.activation_SELU_3_1 = nn.SELU() 

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)

        x = self.pooling_1_1(x)
        #feature extractor
        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        x = self.pooling_2_8(x)
        x = self.conv1d_2_3(x)
        x = self.activation_Tanh_2_3(x)
        x = self.conv1d_2_4(x)
        x = self.activation_Tanh_2_4(x)
        x = self.pooling_2_9(x)
        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x

class MyModel1D_1channel(nn.Module):
    def __init__(self,input_size=10):
        super(MyModel1D_1channel, self).__init__()
        #feature generator
        self.conv1d_1_1 = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=80, padding='same')
        self.activation_SELU_1_1 = nn.SELU() 
        self.conv1d_1_2 = nn.Conv1d(in_channels=1, out_channels=20, kernel_size=80, padding='same')
        self.activation_Tanh_1_2 = nn.Tanh()
        self.pooling_1_1 = nn.MaxPool1d(kernel_size=2, stride=2) 
        #feature extractor
        self.conv1d_2_1 = nn.Conv1d(in_channels=20, out_channels=20, kernel_size=40, padding='same')
        self.activation_Tanh_2_1 = nn.Tanh()
        self.conv1d_2_2 = nn.Conv1d(in_channels=20, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_2 = nn.Tanh()
        
        self.pooling_2_8 = nn.MaxPool1d(kernel_size=2, stride=2) 
        self.conv1d_2_3 = nn.Conv1d(in_channels=15, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_3 = nn.Tanh()
        self.conv1d_2_4 = nn.Conv1d(in_channels=15, out_channels=10, kernel_size=40, padding='same')
        self.activation_Tanh_2_4 = nn.Tanh()
        self.pooling_2_9 = nn.MaxPool1d(kernel_size=2, stride=2) 
        #weight predictor
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)  # 添加 dropout 层
        self.fc = nn.Linear(input_size*25, 1)  # 全連接層
        self.activation_SELU_3_1 = nn.SELU() 

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)

        x = self.pooling_1_1(x)
        #feature extractor
        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        x = self.pooling_2_8(x)
        x = self.conv1d_2_3(x)
        x = self.activation_Tanh_2_3(x)
        x = self.conv1d_2_4(x)
        x = self.activation_Tanh_2_4(x)
        x = self.pooling_2_9(x)
        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x
class MyModel1D_2channel(nn.Module):
    def __init__(self,input_size=10):
        super(MyModel1D_2channel, self).__init__()
        #feature generator
        self.conv1d_1_1 = nn.Conv1d(in_channels=2, out_channels=2, kernel_size=80, padding='same')
        self.activation_SELU_1_1 = nn.SELU() 
        self.conv1d_1_2 = nn.Conv1d(in_channels=2, out_channels=20, kernel_size=80, padding='same')
        self.activation_Tanh_1_2 = nn.Tanh()
        self.pooling_1_1 = nn.MaxPool1d(kernel_size=2, stride=2) 
        #feature extractor
        self.conv1d_2_1 = nn.Conv1d(in_channels=20, out_channels=20, kernel_size=40, padding='same')
        self.activation_Tanh_2_1 = nn.Tanh()
        self.conv1d_2_2 = nn.Conv1d(in_channels=20, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_2 = nn.Tanh()
        
        self.pooling_2_8 = nn.MaxPool1d(kernel_size=2, stride=2) 
        self.conv1d_2_3 = nn.Conv1d(in_channels=15, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_3 = nn.Tanh()
        self.conv1d_2_4 = nn.Conv1d(in_channels=15, out_channels=10, kernel_size=40, padding='same')
        self.activation_Tanh_2_4 = nn.Tanh()
        self.pooling_2_9 = nn.MaxPool1d(kernel_size=2, stride=2) 
        #weight predictor
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)  # 添加 dropout 层
        self.fc = nn.Linear(input_size*25, 1)  # 全連接層
        self.activation_SELU_3_1 = nn.SELU() 

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)

        x = self.pooling_1_1(x)
        #feature extractor
        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        x = self.pooling_2_8(x)
        x = self.conv1d_2_3(x)
        x = self.activation_Tanh_2_3(x)
        x = self.conv1d_2_4(x)
        x = self.activation_Tanh_2_4(x)
        x = self.pooling_2_9(x)
        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)
        x = self.conv1d_1_3(x)
        x = self.activation_Tanh_1_3(x)
        x = self.pooling_1_1(x)

        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.pooling_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        x = self.pooling_2_2(x)

        x = self.conv1d_2_3(x)
        x = self.activation_Tanh_2_3(x)
        x = self.conv1d_2_4(x)
        x = self.activation_Tanh_2_4(x)
        x = self.pooling_2_4(x)
        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x
    
class MyModel1D_4(nn.Module):
    def __init__(self,input_size=10):
        super(MyModel1D_4, self).__init__()
        #feature generator
        self.conv1d_1_1 = nn.Conv1d(in_channels=3, out_channels=3, kernel_size=80, padding='same')
        self.activation_SELU_1_1 = nn.SELU() 
        self.conv1d_1_2 = nn.Conv1d(in_channels=3, out_channels=20, kernel_size=80, padding='same')
        self.activation_Tanh_1_2 = nn.Tanh()
        self.pooling_1_1 = nn.MaxPool1d(kernel_size=2, stride=2) 
        #feature extractor
        self.conv1d_2_1 = nn.Conv1d(in_channels=20, out_channels=20, kernel_size=40, padding='same')
        self.activation_Tanh_2_1 = nn.Tanh()
        self.conv1d_2_2 = nn.Conv1d(in_channels=20, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_2 = nn.Tanh()
        
        self.pooling_2_8 = nn.MaxPool1d(kernel_size=2, stride=2) 
        self.conv1d_2_3 = nn.Conv1d(in_channels=15, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_3 = nn.Tanh()
        self.conv1d_2_4 = nn.Conv1d(in_channels=15, out_channels=10, kernel_size=40, padding='same')
        self.activation_Tanh_2_4 = nn.Tanh()
        self.pooling_2_9 = nn.MaxPool1d(kernel_size=2, stride=2) 
        #weight predictor
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)  # 添加 dropout 层
        self.fc = nn.Linear(input_size*25, 1)  # 全連接層
        self.activation_SELU_3_1 = nn.SELU() 

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)

        x = self.pooling_1_1(x)
        #feature extractor
        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        x = self.pooling_2_8(x)
        x = self.conv1d_2_3(x)
        x = self.activation_Tanh_2_3(x)
        x = self.conv1d_2_4(x)
        x = self.activation_Tanh_2_4(x)
        x = self.pooling_2_9(x)
        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x
    
class ResNet1D18(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 64,
        conv_kernel: int = 3,
        conv_stride: int = 3,
        conv_padding: int = 0,
        res_kernel: int = 3,
        res_stride: int = 1,
        res_padding: int = 1,
        num_res_blocks: int = 6,  # 保持原來的6個殘差塊
    ):
        super().__init__()

        # conv1d layer (同原模型)
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=conv_kernel, stride=conv_stride, padding=conv_padding)
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')
        self.batchnorm1 = nn.BatchNorm1d(out_channels)
        
        # 新增：額外的卷積層用於初始特徵提取 (這是額外的一層)
        self.conv2 = nn.Conv1d(in_channels=out_channels, out_channels=out_channels, kernel_size=1, stride=1, padding=0)
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='relu')
        self.batchnorm2 = nn.BatchNorm1d(out_channels)

        # 6x residual block (同原模型)
        self.res_blocks = nn.ModuleList()
        for _ in range(num_res_blocks):
            conv1 = nn.Conv1d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=res_kernel,
                stride=res_stride,
                padding=res_padding,
            )
            conv2 = nn.Conv1d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=res_kernel,
                stride=res_stride,
                padding=res_padding,
            )
            nn.init.kaiming_normal_(conv1.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(conv2.weight, nonlinearity='relu')
            self.res_blocks.append(nn.Sequential(
                conv1,
                nn.ReLU(inplace=True),
                conv2
            ))
        self.residual_relu = nn.ReLU(inplace=True)

        # adaptive average pooling (同原模型)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(3)

        # fc layers (同原模型)
        self.fc1 = nn.Linear(64 * 3, 64)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')
        self.batchnorm8 = nn.BatchNorm1d(64, eps=1e-2)
        self.fc2 = nn.Linear(64, 1)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')

    def forward(self, x):
        x = x.squeeze(2)  # Remove the dimension of size 1
        
        # 初始卷積層
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = nn.ReLU()(x)
        
        # 新增的卷積層
        x = self.conv2(x)
        x = self.batchnorm2(x)
        x = nn.ReLU()(x)

        # 殘差塊處理 (同原模型)
        for i, res_block in enumerate(self.res_blocks):
            residual = x
            x = res_block(x)
            x += residual
            x = self.residual_relu(x)

        # 自適應池化和輸出層 (同原模型)
        x = self.adaptive_avg_pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc1(x)
        x_to_concat = self.batchnorm8(x)
        x_to_loss = self.fc2(x_to_concat)

        return (x_to_loss)

class SNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 64,
        conv_kernel: int = 3,
        conv_stride: int = 3,
        conv_padding: int = 0,
        res_kernel: int = 3,
        res_stride: int = 1,
        res_padding: int = 1,
        num_res_blocks: int = 6,
    ):
        super().__init__()

        # conv1d layer
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=conv_kernel, stride=conv_stride, padding=conv_padding)
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')  # He initialization
        self.batchnorm1 = nn.BatchNorm1d(out_channels)

        # 6x residual block
        self.res_blocks = nn.ModuleList()
        for _ in range(num_res_blocks):
            conv1 = nn.Conv1d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=res_kernel,
                stride=res_stride,
                padding=res_padding,
            )
            conv2 = nn.Conv1d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=res_kernel,
                stride=res_stride,
                padding=res_padding,
            )
            nn.init.kaiming_normal_(conv1.weight, nonlinearity='relu')  # He initialization
            nn.init.kaiming_normal_(conv2.weight, nonlinearity='relu')  # He initialization
            self.res_blocks.append(nn.Sequential(
                conv1,
                nn.ReLU(inplace=True),
                conv2
            ))
            self.residual_relu = nn.ReLU(inplace=True)

        # adaptive average pooling from 64x600 to 64x3
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(3)

        # fc with 64x1 output size
        self.fc1 = nn.Linear(64 * 3, 64)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')  # He initialization
        # batch norm
        self.batchnorm8 = nn.BatchNorm1d(64, eps=1e-2)

        # fc for auxiliary the loss function
        self.fc2 = nn.Linear(64, 1)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')  # He initialization

    def forward(self, x):
        x = x.squeeze(2)  # Remove the dimension of size 1
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = nn.ReLU()(x)

        for i, res_block in enumerate(self.res_blocks):
            residual = x
            x = res_block(x)
            x += residual
            x = self.residual_relu(x)

        # adaptive average pooling from 64x600 to 64x3
        x = self.adaptive_avg_pool(x)

        x = x.view(x.size(0), -1)  # Flatten

        # fc with 64x1 output size
        x = self.fc1(x)
        x_to_concat = self.batchnorm8(x)
        x_to_loss = self.fc2(x_to_concat)

        return (x_to_loss)


# class SNet(nn.Module):
#     def __init__(
#         self,
#         in_channels: int = 3,
#         out_channels: int = 128,  # 增加第一個卷積層的輸出通道數到128
#         conv_kernel: int = 3,
#         conv_stride: int = 3,
#         conv_padding: int = 0,
#         res_kernel: int = 3,
#         res_stride: int = 1,
#         res_padding: int = 1,
#         num_res_blocks: int = 8,  # 增加殘差塊的數量到8
#     ):
#         super().__init__()
#         # conv1d layer
#         self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=conv_kernel, stride=conv_stride, padding=conv_padding)
#         nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')  # He initialization
#         self.batchnorm1 = nn.BatchNorm1d(out_channels)
        
#         # 8x residual block
#         self.res_blocks = nn.ModuleList()
#         for i in range(num_res_blocks):
#             conv1 = nn.Conv1d(
#                 in_channels=out_channels,
#                 out_channels=out_channels,
#                 kernel_size=res_kernel,
#                 stride=res_stride,
#                 padding=res_padding,
#             )
#             conv2 = nn.Conv1d(
#                 in_channels=out_channels,
#                 out_channels=out_channels,
#                 kernel_size=res_kernel,
#                 stride=res_stride,
#                 padding=res_padding,
#             )
#             conv3 = nn.Conv1d(  # 在每個殘差塊中添加一個額外的卷積層
#                 in_channels=out_channels,
#                 out_channels=out_channels,
#                 kernel_size=res_kernel,
#                 stride=res_stride,
#                 padding=res_padding,
#             )
#             nn.init.kaiming_normal_(conv1.weight, nonlinearity='relu')  # He initialization
#             nn.init.kaiming_normal_(conv2.weight, nonlinearity='relu')  # He initialization
#             nn.init.kaiming_normal_(conv3.weight, nonlinearity='relu')  # He initialization
#             self.res_blocks.append(nn.Sequential(
#                 conv1,
#                 nn.ReLU(inplace=True),
#                 conv2,
#                 nn.ReLU(inplace=True),
#                 conv3  # 添加額外的卷積層
#             ))
#         self.residual_relu = nn.ReLU(inplace=True)
        
#         # adaptive average pooling from 128x150 to 128x3
#         self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(3)
        
#         # fc with 128x1 output size
#         self.fc1 = nn.Linear(128 * 3, 128)  # 增加全連接層的輸出維度到128
#         nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')  # He initialization
        
#         # batch norm
#         self.batchnorm8 = nn.BatchNorm1d(128, eps=1e-2)
        
#         # fc for auxiliary the loss function
#         self.fc2 = nn.Linear(128, 1)
#         nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')  # He initialization
        
#     def forward(self, x):
#         x = x.squeeze(2)  # Remove the dimension of size 1
#         x = self.conv1(x)
#         x = self.batchnorm1(x)
#         x = nn.ReLU()(x)
        
#         for i, res_block in enumerate(self.res_blocks):
#             residual = x
#             x = res_block(x)
#             x += residual
#             x = self.residual_relu(x)
        
#         # adaptive average pooling from 128x150 to 128x3
#         x = self.adaptive_avg_pool(x)
#         x = x.view(x.size(0), -1)  # Flatten
        
#         # fc with 128x1 output size
#         x = self.fc1(x)
#         x_to_concat = self.batchnorm8(x)
#         x_to_loss = self.fc2(x_to_concat)
        
#         return x_to_loss

class ResNet1D50(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 128,  # 維持較大的通道數
        conv_kernel: int = 3,
        conv_stride: int = 3,
        conv_padding: int = 0,
        res_kernel: int = 3,
        res_stride: int = 1,
        res_padding: int = 1,
        num_res_blocks: int = 16,  # 增加殘差塊的數量到16個
    ):
        super().__init__()
        
        # 初始卷積層
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=out_channels//2, kernel_size=conv_kernel, stride=conv_stride, padding=conv_padding)
        nn.init.kaiming_normal_(self.conv1.weight, nonlinearity='relu')
        self.batchnorm1 = nn.BatchNorm1d(out_channels//2)
        
        # 第二卷積層 - 增加通道數
        self.conv2 = nn.Conv1d(in_channels=out_channels//2, out_channels=out_channels, kernel_size=1, stride=1, padding=0)
        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='relu')
        self.batchnorm2 = nn.BatchNorm1d(out_channels)
        
        # 16個瓶頸殘差塊 (每個包含3個卷積)
        self.res_blocks = nn.ModuleList()
        for i in range(num_res_blocks):
            # 第一卷積層：降維
            conv1 = nn.Conv1d(
                in_channels=out_channels,
                out_channels=out_channels//2,  # 降維
                kernel_size=1,  # 點卷積用於降維
                stride=1,
                padding=0,
            )
            # 第二卷積層：特徵提取
            conv2 = nn.Conv1d(
                in_channels=out_channels//2,
                out_channels=out_channels//2,
                kernel_size=res_kernel,
                stride=res_stride,
                padding=res_padding,
            )
            # 第三卷積層：恢復維度
            conv3 = nn.Conv1d(
                in_channels=out_channels//2,
                out_channels=out_channels,  # 恢復維度
                kernel_size=1,  # 點卷積用於恢復維度
                stride=1,
                padding=0,
            )
            nn.init.kaiming_normal_(conv1.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(conv2.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(conv3.weight, nonlinearity='relu')
            
            self.res_blocks.append(nn.Sequential(
                conv1,
                nn.BatchNorm1d(out_channels//2),
                nn.ReLU(inplace=True),
                conv2,
                nn.BatchNorm1d(out_channels//2),
                nn.ReLU(inplace=True),
                conv3,
                nn.BatchNorm1d(out_channels)
            ))
        self.residual_relu = nn.ReLU(inplace=True)
        
        # 自適應平均池化
        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(3)
        
        # 全連接層
        self.fc1 = nn.Linear(out_channels * 3, out_channels)
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')
        self.batchnorm_fc = nn.BatchNorm1d(out_channels, eps=1e-2)
        
        # 輸出層
        self.fc2 = nn.Linear(out_channels, 1)
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')
        
    def forward(self, x):
        x = x.squeeze(2)  # 移除大小為1的維度
        
        # 初始特徵提取
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = nn.ReLU(inplace=True)(x)
        
        x = self.conv2(x)
        x = self.batchnorm2(x)
        x = nn.ReLU(inplace=True)(x)
        
        # 殘差塊處理
        for i, res_block in enumerate(self.res_blocks):
            residual = x
            x = res_block(x)
            x += residual  # 殘差連接
            x = self.residual_relu(x)
        
        # 自適應平均池化
        x = self.adaptive_avg_pool(x)
        x = x.view(x.size(0), -1)  # 扁平化
        
        # 全連接層
        x = self.fc1(x)
        x = self.batchnorm_fc(x)
        x = nn.ReLU(inplace=True)(x)
        x = self.fc2(x)
        
        return x

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        # 确保reduction不会导致channel被减至0
        reduction_size = max(1, channel // reduction)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, reduction_size, bias=False),
            nn.SELU(),
            nn.Linear(reduction_size, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        # 全局平均池化
        y = self.avg_pool(x).view(b, c)
        # 通道注意力权重
        y = self.fc(y).view(b, c, 1)
        # 应用注意力权重
        return x * y.expand_as(x)

class MyModel1D_4_SE(nn.Module):
    def __init__(self, input_size=10):
        super(MyModel1D_4_SE, self).__init__()
        
        #feature generator
        self.conv1d_1_1 = nn.Conv1d(in_channels=3, out_channels=3, kernel_size=80, padding='same')
        self.activation_SELU_1_1 = nn.SELU() 
        self.conv1d_1_2 = nn.Conv1d(in_channels=3, out_channels=20, kernel_size=80, padding='same')
        self.activation_Tanh_1_2 = nn.Tanh()
        
        # 添加第一个SE注意力层 - 作用在第一阶段的特征上
        self.se1 = SELayer(channel=20, reduction=4)
        
        self.pooling_1_1 = nn.MaxPool1d(kernel_size=2, stride=2) 
        
        #feature extractor
        self.conv1d_2_1 = nn.Conv1d(in_channels=20, out_channels=20, kernel_size=40, padding='same')
        self.activation_Tanh_2_1 = nn.Tanh()
        self.conv1d_2_2 = nn.Conv1d(in_channels=20, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_2 = nn.Tanh()
        
        # 添加第二个SE注意力层 - 作用在第二阶段的特征上
        self.se2 = SELayer(channel=15, reduction=3)
        
        self.pooling_2_8 = nn.MaxPool1d(kernel_size=2, stride=2) 
        self.conv1d_2_3 = nn.Conv1d(in_channels=15, out_channels=15, kernel_size=40, padding='same')
        self.activation_Tanh_2_3 = nn.Tanh()
        self.conv1d_2_4 = nn.Conv1d(in_channels=15, out_channels=10, kernel_size=40, padding='same')
        self.activation_Tanh_2_4 = nn.Tanh()
        
        # 添加第三个SE注意力层 - 作用在第三阶段的特征上
        self.se3 = SELayer(channel=10, reduction=2)
        
        self.pooling_2_9 = nn.MaxPool1d(kernel_size=2, stride=2) 
        
        #weight predictor
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)  # 添加 dropout 层
        self.fc = nn.Linear(input_size*25, 1)  # 全連接層
        self.activation_SELU_3_1 = nn.SELU() 

    def forward(self, x):
        #feature generator
        x = self.conv1d_1_1(x)
        x = self.activation_SELU_1_1(x)
        x = self.conv1d_1_2(x)
        x = self.activation_Tanh_1_2(x)
        
        # 应用第一个SE注意力
        x = self.se1(x)

        x = self.pooling_1_1(x)
        
        #feature extractor
        x = self.conv1d_2_1(x)
        x = self.activation_Tanh_2_1(x)
        x = self.conv1d_2_2(x)
        x = self.activation_Tanh_2_2(x)
        
        # 应用第二个SE注意力
        x = self.se2(x)
        
        x = self.pooling_2_8(x)
        x = self.conv1d_2_3(x)
        x = self.activation_Tanh_2_3(x)
        x = self.conv1d_2_4(x)
        x = self.activation_Tanh_2_4(x)
        
        # 应用第三个SE注意力
        x = self.se3(x)
        
        x = self.pooling_2_9(x)
        x = self.flatten(x)  # 展平成一維向量
        x = self.dropout(x)  # 添加 dropout
        x = self.fc(x)
        x = self.activation_SELU_3_1(x)
        return x

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # input_tensor = torch.randn( 4,1,9, 200)  # 1个样本，3个通道，大小为200
    # model = SNet(in_channels=9).to(device)
    # model = SNet().to(device)
    model = ResNet1D18().to(device)
    # model = ResNet1D50().to(device)

    # model = MyModel1D_4(input_size=10).to(device)
    # model = MyModel1D_4_SE(input_size=10).to(device)

    model.eval()
# 使用模型进行预测
    # output = model(input_tensor)  # 在第0维上增加一个维度以匹配模型的预期输入形状
    # print(output)
    print(summary(model, input_size=(3, 200)))