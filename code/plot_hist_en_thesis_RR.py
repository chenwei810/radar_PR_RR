import time
import signal_process
import os
import glob
from queue import Queue
from multiprocessing import Process, Manager
import matplotlib.pyplot as plt
import numpy as np
sitting_mae=[
0.91,
0.62,
0.314,
0.30,
2.23,
0.29,
1.35,
1.78
]
sitting_rmse=[
1.29,
0.78,
0.373,
0.40,
4.18,
0.35,
1.62,
2.28
]
lying_mae=[
2.52,
1.64,
0.43,
0.41,
1.38,
0.45,
1.39,
1.99

]
lying_rmse=[
4.79,
2.29,
0.54,
0.53,
2.16,
0.56,
2.05,
2.56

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
ax1.set_ylabel('BPM')
ax1.set_xticks(index + bar_width / 2)
ax1.set_xticklabels(names)
ax1.legend()

bar12 = ax2.bar(index, lying_mae, bar_width, label='MAE', color='blue')
bar22 = ax2.bar(index + bar_width, lying_rmse, bar_width, label='RMSE', color='green')

# 添加標題和標籤
ax2.set_title('(b)')
ax2.set_xlabel('Subjects')
ax2.set_ylabel('BPM')
ax2.set_xticks(index + bar_width / 2)
ax2.set_xticklabels(names)
ax2.legend()
# 顯示圖表
plt.show()
