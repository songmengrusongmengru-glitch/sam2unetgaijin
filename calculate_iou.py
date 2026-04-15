import os
import cv2
import numpy as np
from tqdm import tqdm

def calculate_binary_iou(pred_dir, gt_dir):
    # 初始化交集和并集（用于两个类别：0和1）
    inter = np.zeros(2)
    union = np.zeros(2)
    
    files = [f for f in os.listdir(gt_dir) if f.endswith('.png')]
    
    for f in tqdm(files):
        # 读取 GT 和 Pred
        gt = cv2.imread(os.path.join(gt_dir, f), 0)
        pred = cv2.imread(os.path.join(pred_dir, f), 0)
        
        # 确保像素值为 0 或 1 (针对你的 {0, 255} 数据进行兼容)
        gt = (gt > 128).astype(np.uint8)
        pred = (pred > 128).astype(np.uint8)
        
        for i in range(2):
            p = (pred == i)
            g = (gt == i)
            inter[i] += (p & g).sum()
            union[i] += (p | g).sum()

    iou_background = inter[0] / union[0]
    iou_disease = inter[1] / union[1]
    miou = (iou_background + iou_disease) / 2
    
    print("-" * 30)
    print(f"背景 IoU (Class 0): {iou_background:.4f}")
    print(f"病害 IoU (Class 1): {iou_disease:.4f}  <-- 这是你想要的")
    print(f"平均 mIoU: {miou:.4f}")
    print("-" * 30)

if __name__ == "__main__":
    calculate_binary_iou(
        pred_dir='/root/lanyun-tmp/basline/SAM2-UNet/exp/mural/preds_test',
        gt_dir='/root/lanyun-tmp/basline/MuralDH/Mural_seg_standardized/test/labels'
    )