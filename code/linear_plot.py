import matplotlib.pyplot as plt
import numpy as np

if __name__ == '__main__':
    raw = np.linspace(30000, 32000, 20)
    # amb = np.linspace(20, 40, 20)
    amb = 25.2#23.4#25.2
    markers = ['o', 's', '^', 'X', 'D','*','+','v']
    formula_30 = raw * 0.0107 - 296.4
    formula_40 = raw * 0.011 - 304.88
    formula_50 = raw * 0.0113 -  313.43+1.5-0.4
    formula_60 = raw * 0.0115 -  319.71+2-0.3
    formula_70 = raw * 0.0116 -  323.28+2
    formula_80 = raw * 0.0117 -  325.69+2
    formula_90 = raw * 0.0121 -  337.05
    formula_100 = raw * 0.0122 -  341.18+1-0.42
    for i in range(30,110,10):
        plt.plot(raw,eval(f'formula_{i}'),label = str(i)+'_cm',marker = markers[int(i/10)-3])
    plt.xlabel('Thermal Raw Data')
    plt.ylabel('Temperature (°C)')
    plt.title('Calibration Formula')
    plt.legend()
    plt.show()
