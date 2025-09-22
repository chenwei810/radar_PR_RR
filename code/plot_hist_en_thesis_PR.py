import time
import signal_process
import os
import glob
from queue import Queue
from multiprocessing import Process, Manager
import matplotlib.pyplot as plt
import numpy as np
sitting_mae=[8.99,
5.05,
10.24,
2.40,
3.28,
3.46,
2.58,
3.23
]
sitting_rmse=[9.96,
6.44,
11.83,
3.73,
4.13,
4.83,
3.17,
4.08
]
lying_mae=[
4.86,
7.04,
3.08,
5.15,
6.21,
3.43,
3.67,
2.04

]
lying_rmse=[
7.03,
8.47,
4.20,
6.55,
9.05,
4.36,
4.12,
2.83

]
names=[
"Sub_10_0",
"Sub_10_1",
"Sub_11_0",
"Sub_11_1",
"Sub_12_0",
"Sub_12_1",
"Sub_13_0",
"Sub_13_1"

]
values1 = [23, 17, 35, 29, 12]  # 第一組數值
values2 = [15, 23, 30, 25, 19]  # 第二組數值

# 設置條形的寬度
bar_width = 0.35

# 設置條形的位置
index = np.arange(len(names))
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5))
# 繪製分組條形圖
bar1 = ax1.bar(index, sitting_mae, bar_width, label='MAE', color='blue')
bar2 = ax1.bar(index + bar_width, sitting_rmse, bar_width, label='RMSE', color='green')

# 添加標題和標籤
ax1.set_title('(a)')
ax1.set_xlabel('Subjects')
ax1.set_ylabel('°C')
ax1.set_xticks(index + bar_width / 2)
ax1.set_xticklabels(names)
ax1.legend()

bar12 = ax2.bar(index, lying_mae, bar_width, label='MAE', color='blue')
bar22 = ax2.bar(index + bar_width, lying_rmse, bar_width, label='RMSE', color='green')

# 添加標題和標籤
ax2.set_title('(b)')
ax2.set_xlabel('Subjects')
ax2.set_ylabel('°C')
ax2.set_xticks(index + bar_width / 2)
ax2.set_xticklabels(names)
ax2.legend()
# 顯示圖表
plt.show()
