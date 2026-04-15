import os
import cv2
import py_sod_metrics
import argparse
import numpy as np

FM = py_sod_metrics.Fmeasure()
WFM = py_sod_metrics.WeightedFmeasure()
SM = py_sod_metrics.Smeasure()
EM = py_sod_metrics.Emeasure()
MAE = py_sod_metrics.MAE()

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_name", type=str, required=True,
                    help="path to the prediction results")
parser.add_argument("--pred_path", type=str, required=True,
                    help="path to the prediction results")
parser.add_argument("--gt_path", type=str, required=True,
                    help="path to the ground truth masks")
parser.add_argument("--threshold", type=float, default=0.5,
                    help="binarization threshold for IoU confusion-matrix calculation")
args = parser.parse_args()

sample_gray = dict(with_adaptive=True, with_dynamic=True)
sample_bin = dict(with_adaptive=False, with_dynamic=False, with_binary=True, sample_based=True)
overall_bin = dict(with_adaptive=False, with_dynamic=False, with_binary=True, sample_based=False)
FMv2 = py_sod_metrics.FmeasureV2(
    metric_handlers={
        "fm": py_sod_metrics.FmeasureHandler(**sample_gray, beta=0.3),
        "f1": py_sod_metrics.FmeasureHandler(**sample_gray, beta=1),
        "pre": py_sod_metrics.PrecisionHandler(**sample_gray),
        "rec": py_sod_metrics.RecallHandler(**sample_gray),
        "fpr": py_sod_metrics.FPRHandler(**sample_gray),
        "iou": py_sod_metrics.IOUHandler(**sample_gray),
        "dice": py_sod_metrics.DICEHandler(**sample_gray),
        "spec": py_sod_metrics.SpecificityHandler(**sample_gray),
        "ber": py_sod_metrics.BERHandler(**sample_gray),
        "oa": py_sod_metrics.OverallAccuracyHandler(**sample_gray),
        "kappa": py_sod_metrics.KappaHandler(**sample_gray),
        "sample_bifm": py_sod_metrics.FmeasureHandler(**sample_bin, beta=0.3),
        "sample_bif1": py_sod_metrics.FmeasureHandler(**sample_bin, beta=1),
        "sample_bipre": py_sod_metrics.PrecisionHandler(**sample_bin),
        "sample_birec": py_sod_metrics.RecallHandler(**sample_bin),
        "sample_bifpr": py_sod_metrics.FPRHandler(**sample_bin),
        "sample_biiou": py_sod_metrics.IOUHandler(**sample_bin),
        "sample_bidice": py_sod_metrics.DICEHandler(**sample_bin),
        "sample_bispec": py_sod_metrics.SpecificityHandler(**sample_bin),
        "sample_biber": py_sod_metrics.BERHandler(**sample_bin),
        "sample_bioa": py_sod_metrics.OverallAccuracyHandler(**sample_bin),
        "sample_bikappa": py_sod_metrics.KappaHandler(**sample_bin),
        "overall_bifm": py_sod_metrics.FmeasureHandler(**overall_bin, beta=0.3),
        "overall_bif1": py_sod_metrics.FmeasureHandler(**overall_bin, beta=1),
        "overall_bipre": py_sod_metrics.PrecisionHandler(**overall_bin),
        "overall_birec": py_sod_metrics.RecallHandler(**overall_bin),
        "overall_bifpr": py_sod_metrics.FPRHandler(**overall_bin),
        "overall_biiou": py_sod_metrics.IOUHandler(**overall_bin),
        "overall_bidice": py_sod_metrics.DICEHandler(**overall_bin),
        "overall_bispec": py_sod_metrics.SpecificityHandler(**overall_bin),
        "overall_biber": py_sod_metrics.BERHandler(**overall_bin),
        "overall_bioa": py_sod_metrics.OverallAccuracyHandler(**overall_bin),
        "overall_bikappa": py_sod_metrics.KappaHandler(**overall_bin),
    }
)

pred_root = args.pred_path
mask_root = args.gt_path
thr_u8 = int(round(args.threshold * 255.0))
total_tp = 0
total_fp = 0
total_fn = 0


def confusion_from_masks(pred_u8, gt_u8, threshold_u8=128):
    pred_bin = pred_u8 >= threshold_u8
    gt_bin = gt_u8 >= threshold_u8
    tp = np.logical_and(pred_bin, gt_bin).sum()
    fp = np.logical_and(pred_bin, np.logical_not(gt_bin)).sum()
    fn = np.logical_and(np.logical_not(pred_bin), gt_bin).sum()
    return tp, fp, fn


mask_name_list = sorted(os.listdir(mask_root))
for i, mask_name in enumerate(mask_name_list):
    print(f"[{i}] Processing {mask_name}...")
    mask_path = os.path.join(mask_root, mask_name)
    pred_path = os.path.join(pred_root, mask_name[:-4] + '.png')
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)

    tp, fp, fn = confusion_from_masks(pred, mask, threshold_u8=thr_u8)
    total_tp += int(tp)
    total_fp += int(fp)
    total_fn += int(fn)

    FM.step(pred=pred, gt=mask)
    WFM.step(pred=pred, gt=mask)
    SM.step(pred=pred, gt=mask)
    EM.step(pred=pred, gt=mask)
    MAE.step(pred=pred, gt=mask)
    FMv2.step(pred=pred, gt=mask)


fm = FM.get_results()["fm"]
wfm = WFM.get_results()["wfm"]
sm = SM.get_results()["sm"]
em = EM.get_results()["em"]
mae = MAE.get_results()["mae"]
fmv2 = FMv2.get_results()
class1_global_iou = total_tp / (total_tp + total_fp + total_fn + 1e-7)

curr_results = {
    "class1_global_iou": class1_global_iou,
    "meandice": fmv2["dice"]["dynamic"].mean(),
    "meaniou": fmv2["iou"]["dynamic"].mean(),
    "iou": fmv2["iou"]["adaptive"],
    "maxiou": fmv2["iou"]["dynamic"].max(),
    "sample_biniou": fmv2["sample_biiou"]["binary"].mean(),
    "overall_biniou": fmv2["overall_biiou"]["binary"],
    "Smeasure": sm,
    "wFmeasure": wfm,  # For Marine Animal Segmentation
    "adpFm": fm["adp"],  # For Camouflaged Object Detection
    "meanEm": em["curve"].mean(),
    "MAE": mae,
}

print(args.dataset_name)
print(
    f"Class1 IoU(TP/FP/FN @thr={args.threshold:.2f}): "
    f"{curr_results['class1_global_iou']:.3f} "
    f"(TP={total_tp}, FP={total_fp}, FN={total_fn})"
)
print("IoU:         ", format(curr_results["iou"], ".3f"))
print("mDice:       ", format(curr_results["meandice"], ".3f"))
print("mIoU:        ", format(curr_results["meaniou"], ".3f"))
print("maxIoU:      ", format(curr_results["maxiou"], ".3f"))
print("sIoU(bin):   ", format(curr_results["sample_biniou"], ".3f"))
print("oIoU(bin):   ", format(curr_results["overall_biniou"], ".3f"))
print("S_{alpha}:   ", format(curr_results["Smeasure"], ".3f"))
print("F^{w}_{beta}:", format(curr_results["wFmeasure"], ".3f"))
print("F_{beta}:    ", format(curr_results["adpFm"], ".3f"))
print("E_{phi}:     ", format(curr_results["meanEm"], ".3f"))
print("MAE:         ", format(curr_results["MAE"], ".3f"))
