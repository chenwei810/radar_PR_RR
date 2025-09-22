import serial
import struct
import time
def radar():
        # print('asd')
    ser = serial.Serial()
    ser.port = "COM5"
    ser.baudrate = 115200
    ser.timeout=5
    ser.bytesize = serial.EIGHTBITS #number of bits per bytes
    ser.parity = serial.PARITY_NONE #set parity check
    ser.stopbits = serial.STOPBITS_ONE #number of stop bits
    ser.open()
    count=0
    pre_Cnt=0
    data_list=[]
    time_start=time.time()
    adc_raw_data=[]
    ser.write(serial.to_bytes([0xd5,0x01,0x06,0xaa]))
    ser.write(serial.to_bytes([0xd5,0x21,0x00,0xaa]))
    rawdata = ser.read(4).hex()
    print(rawdata)
    # struct.unpack('H', bytes.fromhex(str(rawdata.read(2).hex())))[0]
    # while(ser.isOpen()):
    # # print(value)
    #     adc_raw_data=[]
    #     Preamble = ser.read(1)
    #     OPcode = ser.read(1).hex()
    #     Cnt = ser.read(1).hex()
    #     Dummy=ser.read(28)
    #     Postamble1 = ser.read(1).hex()
    #     for i in range(512):
    #         adc_raw_data.append(struct.unpack('H', bytes.fromhex(str(ser.read(2).hex())))[0])
    #     if OPcode=='71':
    #         data_list.append(adc_raw_data)
    #     if OPcode=='72':
    #         data_list.append(adc_raw_data)
    #     if OPcode=='73':
    #         data_list.append(adc_raw_data)
    #     if Cnt != pre_Cnt:
    #         if len(data_list)==3:
    #             # radar_raw_data.put(data_list)
    #             # radar_flag[0]=1
    #             # radar_flag[1]=count
    #             count+=1
    #         data_list=[]
    #     pre_Cnt=Cnt
if __name__ == '__main__':
    radar()