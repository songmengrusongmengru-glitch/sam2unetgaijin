import argparse
import os
from datetime import datetime
import cv2
import torch
import imageio
import numpy as np
import torch.nn.functional as F
from SAM2UNet import SAM2UNet
from dataset import TestDataset


parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True,
                    help="path to the checkpoint of sam2-unet")
parser.add_argument("--test_image_path", type=str, required=True,
                    help="path to the image files for testing")
parser.add_argument("--test_gt_path", type=str, required=True,
                    help="path to the mask files for testing")
parser.add_argument("--save_path", type=str, required=True,
                    help="path to save the predicted masks")
parser.add_argument("--run_name", type=str, default="",
                    help="optional run name; empty means auto timestamp")
parser.add_argument("--image_size", type=int, default=512,
                    help="input image size for test pipeline")
parser.add_argument("--vis_path", type=str, default="",
                    help="path to save visualization panels: Image | GT | Pred | Overlay")
parser.add_argument("--pred_threshold", type=float, default=0.5,
                    help="threshold for binary prediction used in visualization")
parser.add_argument("--vis_alpha", type=float, default=0.45,
                    help="overlay alpha for TP/FP/FN visualization")
args = parser.parse_args()


def make_unique_dir(base_dir, run_name=""):
    safe_name = run_name.strip() if run_name else datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base_dir, safe_name)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=False)
        return out_dir
    idx = 1
    while True:
        cand = os.path.join(base_dir, f"{safe_name}_{idx:02d}")
        if not os.path.exists(cand):
            os.makedirs(cand, exist_ok=False)
            return cand
        idx += 1


def ensure_rgb_image(path):
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def build_overlay(img_rgb, gt_u8, pred_u8, alpha=0.45):
    gt_bin = gt_u8 >= 128
    pred_bin = pred_u8 >= 128

    tp = pred_bin & gt_bin
    fp = pred_bin & (~gt_bin)
    fn = (~pred_bin) & gt_bin

    color_layer = np.zeros_like(img_rgb, dtype=np.uint8)
    color_layer[tp] = np.array([0, 255, 0], dtype=np.uint8)      # TP: green
    color_layer[fp] = np.array([255, 0, 0], dtype=np.uint8)      # FP: red
    color_layer[fn] = np.array([0, 0, 255], dtype=np.uint8)      # FN: blue

    overlay = img_rgb.copy()
    mask = (tp | fp | fn)
    overlay[mask] = (
        (1.0 - alpha) * img_rgb[mask].astype(np.float32)
        + alpha * color_layer[mask].astype(np.float32)
    ).astype(np.uint8)
    return overlay


def to_three_channel(gray_u8):
    return np.stack([gray_u8, gray_u8, gray_u8], axis=-1)


def draw_title(img_rgb, text):
    out = img_rgb.copy()
    cv2.putText(out, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def make_panel(image_rgb, gt_u8, pred_u8, overlay_rgb):
    gt3 = to_three_channel(gt_u8)
    pred3 = to_three_channel(pred_u8)
    parts = [
        draw_title(image_rgb, "Image"),
        draw_title(gt3, "GT"),
        draw_title(pred3, "Pred"),
        draw_title(overlay_rgb, "Overlay(TP/FP/FN)"),
    ]
    return np.concatenate(parts, axis=1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
test_loader = TestDataset(args.test_image_path, args.test_gt_path, args.image_size)
model = SAM2UNet().to(device)
model.load_state_dict(torch.load(args.checkpoint, map_location=device), strict=True)
model.eval()
if torch.cuda.is_available():
    model.cuda()
os.makedirs(args.save_path, exist_ok=True)
pred_save_dir = make_unique_dir(args.save_path, args.run_name)
if args.vis_path:
    os.makedirs(args.vis_path, exist_ok=True)
    vis_save_dir = make_unique_dir(args.vis_path, os.path.basename(pred_save_dir))
else:
    vis_save_dir = ""

print(f"[Inference Config] image_size={args.image_size}, pred_dir={pred_save_dir}, vis_dir={vis_save_dir or '(disabled)'}")
if abs(args.pred_threshold - 0.5) > 1e-8:
    print(f"[Warn] pred_threshold={args.pred_threshold} is ignored. Using fixed threshold=0.5 after sigmoid.")

for i in range(test_loader.size):
    with torch.no_grad():
        image, gt, name = test_loader.load_data()
        gt = np.asarray(gt, np.float32)
        image = image.to(device)
        res, _, _ = model(image)
        res = F.interpolate(res, size=gt.shape, mode="bilinear", align_corners=False)
        probs = torch.sigmoid(res).data.cpu().numpy().squeeze()
        pred_bin = (probs >= 0.5).astype(np.uint8)
        res_u8 = pred_bin * 255

        print("Saving " + name)
        save_name = name[:-4] + ".png"
        imageio.imsave(os.path.join(pred_save_dir, save_name), res_u8)

        if args.vis_path:
            image_rgb = ensure_rgb_image(os.path.join(args.test_image_path, name))
            gt_u8 = (gt >= 0.5).astype(np.uint8) * 255
            pred_bin_u8 = res_u8
            overlay_rgb = build_overlay(image_rgb, gt_u8, pred_bin_u8, alpha=args.vis_alpha)
            panel = make_panel(image_rgb, gt_u8, pred_bin_u8, overlay_rgb)
            imageio.imsave(os.path.join(vis_save_dir, save_name), panel)
