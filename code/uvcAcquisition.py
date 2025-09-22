#===========================
#
# uvc Acquisition
#
from uvctypes import *
from queue import Queue
import numpy as np

LEP_CID_AGC_MODULE = 0x0100
LEP_CID_OEM_MODULE = 0x0800
LEP_CID_RAD_MODULE = 0x0E00
LEP_CID_SYS_MODULE = 0x0200
LEP_CID_VID_MODULE = 0x0300

VC_CONTROL_XU_LEP_AGC_ID = 3,
VC_CONTROL_XU_LEP_OEM_ID = 4
VC_CONTROL_XU_LEP_RAD_ID = 5
VC_CONTROL_XU_LEP_SYS_ID = 6
VC_CONTROL_XU_LEP_VID_ID = 7

LEP_SYS_FFC_SHUTTER_MODE_MANUAL = 0
LEP_SYS_FFC_SHUTTER_MODE_AUTO = 1
LEP_SYS_FFC_SHUTTFER_MODE_EXTERNAL = 2
LEP_SYS_FFC_SHUTTER_MODE_END = 3

BUF_SIZE = 2
q = Queue(BUF_SIZE)

ctx = POINTER(uvc_context)()
dev = POINTER(uvc_device)()
devh = POINTER(uvc_device_handle)()
ctrl = uvc_stream_ctrl()

def py_frame_callback(frame, userptr):

  array_pointer = cast(frame.contents.data, POINTER(c_uint16 * (frame.contents.width * frame.contents.height)))
  data = np.frombuffer(
    array_pointer.contents, dtype=np.dtype(np.uint16)
  ).reshape(
    frame.contents.height, frame.contents.width
  ) # no copy

  # data = np.fromiter(
  #   frame.contents.data, dtype=np.dtype(np.uint8), count=frame.contents.data_bytes
  # ).reshape(
  #   frame.contents.height, frame.contents.width, 2
  # ) # copy

  if frame.contents.data_bytes != (2 * frame.contents.width * frame.contents.height):
    return

  if not q.full():
    q.put(data)

PTR_PY_FRAME_CALLBACK = CFUNCTYPE(None, POINTER(uvc_frame), c_void_p)(py_frame_callback)

def uvcAcquisition_init():
    res = libuvc.uvc_init(byref(ctx), 0)
    if res < 0:
        print("uvc_init error")
        exit(1)
    res = libuvc.uvc_find_device(ctx, byref(dev), PT_USB_VID, PT_USB_PID, 0)
    if res < 0:
      print("uvc_find_device error")
      exit(1)

    res = libuvc.uvc_open(dev, byref(devh))
    if res < 0:
        print(res)
        print("uvc_open error")
        exit(1)

    print("device opened!")

    print_device_info(devh)
    print_device_formats(devh)

    frame_formats = uvc_get_frame_formats_by_guid(devh, VS_FMT_GUID_Y16)
    if len(frame_formats) == 0:
        print("device does not support Y16")
        exit(1)

    libuvc.uvc_get_stream_ctrl_format_size(devh, byref(ctrl), UVC_FRAME_FORMAT_GRAY16,
        frame_formats[0].wWidth, frame_formats[0].wHeight, int(1e7 / frame_formats[1].dwDefaultFrameInterval)
      )

    res = libuvc.uvc_start_streaming(devh, byref(ctrl), PTR_PY_FRAME_CALLBACK, None, 0)
    # can remove
    Set_FFC_normal()
    if res < 0:
        print("uvc_start_streaming failed: {0}".format(res))
        exit(1)
    print('ok')

def leptonCommandIdToUnitId(commandID):
  module = commandID & 0x3f00

  if(module == LEP_CID_AGC_MODULE):
    unit_id = VC_CONTROL_XU_LEP_AGC_ID
  elif(module == LEP_CID_OEM_MODULE):
    unit_id = VC_CONTROL_XU_LEP_OEM_ID
  elif(module == LEP_CID_RAD_MODULE):
    unit_id = VC_CONTROL_XU_LEP_RAD_ID
  elif(module == LEP_CID_SYS_MODULE):
    unit_id = VC_CONTROL_XU_LEP_SYS_ID
  elif(module == LEP_CID_VID_MODULE):
    unit_id = VC_CONTROL_XU_LEP_VID_ID
  else:
    return -3
  return unit_id

def Set_FFC_normal():
  commandID = 0x0200 + 0x3D + 0x01 + 0x4000
  attributeWordLength = 2;    # 2 16-bit words for an enum


  unit_id = leptonCommandIdToUnitId(commandID)

  if (unit_id < 0):
    return
  
  # data = POINTER(LEP_SYS_FFC_SHUTTER_MODE_MANUAL)()
  data = (c_ubyte * 2)()
  data[0] = LEP_SYS_FFC_SHUTTER_MODE_MANUAL>>8
  data[1] = LEP_SYS_FFC_SHUTTER_MODE_MANUAL & 0xff

  control_id = ((commandID & 0x00ff) >> 2) + 1

  attributeWordLength *= 2

  result = set_extension_unit(devh, unit_id, control_id, data, attributeWordLength)
  if (result != attributeWordLength):
    print("Set_FFC_normal failed: %d", result)
    return

def performFFC():
  print("perform")
  commandID = 0x0E00 + 0x2C + 0x2 + 0x4000

  unit_id = leptonCommandIdToUnitId(commandID)
  if (unit_id < 0):
    return
  control_id = ((commandID & 0x00ff) >> 2) + 1

  # data = POINTER(control_id)()
  data = (c_ubyte * 2)()
  data[0] = control_id >> 8
  data[1] = control_id & 0xff

  # print('0 : ',data[0])
  # print('1 : ',data[1])


  result = set_extension_unit(devh, unit_id, control_id, data, 1)

  if (result != 1):
    print("UVC_RunCommand failed: %d", result)
    return



  