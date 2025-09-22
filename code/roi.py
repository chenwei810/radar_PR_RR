def get_iou(bbox_ai, bbox_gt):
    iou_x = max(bbox_ai[0], bbox_gt[0])  # x
    iou_y = max(bbox_ai[1], bbox_gt[1])  # y
    iou_w = min(bbox_ai[2]+bbox_ai[0], bbox_gt[2]+bbox_gt[0]) - iou_x  # w
    iou_w = max(iou_w, 0)
    # print(f'{iou_w=}')
    iou_h = min(bbox_ai[3]+bbox_ai[1], bbox_gt[3]+bbox_gt[1]) - iou_y  # h
    iou_h = max(iou_h, 0)
    # print(f'{iou_h=}')

    iou_area = iou_w * iou_h
    # print(f'{iou_area=}')
    all_area = bbox_ai[2]*bbox_ai[3] + bbox_gt[2]*bbox_gt[3] - iou_area
    # print(f'{all_area=}')

    return max(iou_area/all_area, 0)


class roi:
    def __init__(self, thermal_roi):
        self.thermal_roi_pre = list(thermal_roi)
        self.RR2_roi = [int(self.thermal_roi_pre[0]+self.thermal_roi_pre[2]*0.2), int(self.thermal_roi_pre[1]+self.thermal_roi_pre[3]
                                                                   * 3/8+self.thermal_roi_pre[3]/6), int(self.thermal_roi_pre[2]*0.6), int(self.thermal_roi_pre[3]*0.4)]
        self.RR3_roi = [int(thermal_roi[0]-(thermal_roi[2]*0.5)), int(
            thermal_roi[1]+thermal_roi[3]), int(thermal_roi[2]*2), int(thermal_roi[3]*2/3)]
        if self.RR3_roi[0] < 0:
            self.RR3_roi[2] = self.RR3_roi[0]+self.RR3_roi[2]
            self.RR3_roi[0] = 0
        if self.RR3_roi[1] < 0:
            self.RR3_roi[3] = self.RR3_roi[1]+self.RR3_roi[3]
            self.RR3_roi[1] = 0
        if ((self.RR3_roi[0]+self.RR3_roi[2]) >= 640):
            self.RR3_roi[2] = self.RR3_roi[2] - \
                (self.RR3_roi[0]+self.RR3_roi[2]-640)
        if ((self.RR3_roi[1]+self.RR3_roi[3]) >= 480):
            self.RR3_roi[3] = self.RR3_roi[3] - \
                (self.RR3_roi[1]+self.RR3_roi[3]-480)

    def update(self, thermal_roi_curr):
        x_diff = thermal_roi_curr[0]-self.thermal_roi_pre[0]
        y_diff = thermal_roi_curr[1]-self.thermal_roi_pre[1]
        if get_iou(thermal_roi_curr, self.thermal_roi_pre)<0.95:
            if(thermal_roi_curr[0] < 0):
                thermal_roi_curr[2] = thermal_roi_curr[2]+thermal_roi_curr[0]
                thermal_roi_curr[0] = 0
            if(thermal_roi_curr[1] < 0):
                thermal_roi_curr[3] = thermal_roi_curr[3]+thermal_roi_curr[1]
                thermal_roi_curr[1] = 0
            if((thermal_roi_curr[0]+thermal_roi_curr[2]) >= 640):
                thermal_roi_curr[2] = thermal_roi_curr[2] - \
                    (thermal_roi_curr[0]+thermal_roi_curr[2]-640)
            if((thermal_roi_curr[1]+thermal_roi_curr[3]) >= 480):
                thermal_roi_curr[3] = thermal_roi_curr[3] - \
                    (thermal_roi_curr[1]+thermal_roi_curr[3]-480)
            self.thermal_roi_pre = thermal_roi_curr
            self.RR2_roi = [int(self.thermal_roi_pre[0]+self.thermal_roi_pre[2]*0.2), int(self.thermal_roi_pre[1]+self.thermal_roi_pre[3]
                                                                   * 3/8+self.thermal_roi_pre[3]/6), int(self.thermal_roi_pre[2]*0.6), int(self.thermal_roi_pre[3]*0.4)]
        if self.RR3_roi[0] < 0:
            self.RR3_roi[2] = self.RR3_roi[0]+self.RR3_roi[2]
            self.RR3_roi[0] = 0
        if self.RR3_roi[1] < 0:
            self.RR3_roi[3] = self.RR3_roi[1]+self.RR3_roi[3]
            self.RR3_roi[1] = 0
        if ((self.RR3_roi[0]+self.RR3_roi[2]) >= 640):
            self.RR3_roi[2] = self.RR3_roi[2] - \
                (self.RR3_roi[0]+self.RR3_roi[2]-640)
        if ((self.RR3_roi[1]+self.RR3_roi[3]) >= 480):
            self.RR3_roi[3] = self.RR3_roi[3] - \
                (self.RR3_roi[1]+self.RR3_roi[3]-480)

def main():
    pass


if __name__ == '__main__':
    # main()
    pass
