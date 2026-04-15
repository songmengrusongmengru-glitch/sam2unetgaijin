import os
import argparse
from datetime import datetime
import torch
import torch.optim as opt
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from dataset import FullDataset
from SAM2UNet import SAM2UNet
from utils.loss import StructureLoss


parser = argparse.ArgumentParser("SAM2-UNet")
parser.add_argument("--hiera_path", type=str, required=True,
                    help="path to the sam2 pretrained hiera")
parser.add_argument("--train_image_path", type=str, required=True,
                    help="path to the training image dir")
parser.add_argument("--train_mask_path", type=str, required=True,
                    help="path to the training mask dir")
parser.add_argument("--val_image_path", type=str, required=True,
                    help="path to the validation image dir")
parser.add_argument("--val_mask_path", type=str, required=True,
                    help="path to the validation mask dir")
parser.add_argument("--save_path", type=str, required=True,
                    help="path to store checkpoints")
parser.add_argument("--run_name", type=str, default="",
                    help="optional run name; empty means auto timestamp")
parser.add_argument("--image_size", type=int, default=512,
                    help="input image size for train/val pipeline")
parser.add_argument("--epoch", type=int, default=200,
                    help="training epochs")
parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
parser.add_argument("--batch_size", default=12, type=int)
parser.add_argument("--weight_decay", default=5e-4, type=float)
parser.add_argument("--patience", type=int, default=20,
                    help="early stopping patience on val Class-1 global IoU")
parser.add_argument("--min_delta", type=float, default=1e-5,
                    help="minimum Class-1 global IoU improvement to reset patience")
parser.add_argument("--num_workers", type=int, default=8)
parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw"],
                    help="optimizer type")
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


def confusion_from_logits(logits, masks):
    probs = torch.sigmoid(logits)
    preds = probs >= 0.5
    gts = masks >= 0.5
    tp = torch.logical_and(preds, gts).sum().item()
    fp = torch.logical_and(preds, torch.logical_not(gts)).sum().item()
    fn = torch.logical_and(torch.logical_not(preds), gts).sum().item()
    return tp, fp, fn


def validate_class1_iou(model, val_loader, device, eps=1e-7):
    model.eval()
    total_tp = 0.0
    total_fp = 0.0
    total_fn = 0.0
    with torch.no_grad():
        for batch in val_loader:
            x = batch["image"].to(device)
            target = batch["label"].to(device)
            pred0, _, _ = model(x)
            tp, fp, fn = confusion_from_logits(pred0, target)
            total_tp += tp
            total_fp += fp
            total_fn += fn
    model.train()
    iou = total_tp / (total_tp + total_fp + total_fn + eps)
    return iou, total_tp, total_fp, total_fn


def main(args):
    train_dataset = FullDataset(args.train_image_path, args.train_mask_path, args.image_size, mode="train")
    val_dataset = FullDataset(args.val_image_path, args.val_mask_path, args.image_size, mode="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SAM2UNet(args.hiera_path).to(device)
    criterion = StructureLoss(gamma=2.0, alpha=0.25).to(device)
    optimizer = opt.AdamW(
        [
            {"params": model.parameters(), "weight_decay": args.weight_decay},
            {"params": criterion.parameters(), "weight_decay": 0.0},
        ],
        lr=args.lr,
    )
    scheduler = CosineAnnealingLR(optimizer, args.epoch, eta_min=1.0e-7)

    os.makedirs(args.save_path, exist_ok=True)
    save_dir = make_unique_dir(args.save_path, args.run_name)
    best_class1_iou = -1.0
    bad_epochs = 0

    print(
        f"[Train Config] optimizer={args.optimizer.upper()}, epoch={args.epoch}, "
        f"patience={args.patience}, image_size={args.image_size}, save_dir={save_dir}"
    )

    for epoch in range(args.epoch):
        model.train()
        for i, batch in enumerate(train_loader):
            x = batch["image"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad()
            out, out1, out2 = model(x)
            loss_out = criterion(out, target)
            loss_out1 = criterion(out1, target)
            loss_out2 = criterion(out2, target)
            loss = loss_out + 0.4 * loss_out1 + 0.2 * loss_out2
            loss.backward()
            optimizer.step()

            if i % 50 == 0:
                print(f"epoch:{epoch + 1}-{i + 1}: loss:{loss.item():.6f}")

        scheduler.step()
        w_focal = torch.exp(-criterion.log_var_focal).item()
        w_dice = torch.exp(-criterion.log_var_dice).item()

        val_class1_iou, total_tp, total_fp, total_fn = validate_class1_iou(model, val_loader, device)
        improved = val_class1_iou > (best_class1_iou + args.min_delta)
        if improved:
            best_class1_iou = val_class1_iou
            bad_epochs = 0
            best_path = os.path.join(save_dir, "SAM2-UNet-best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"[Best] epoch={epoch + 1}, val_class1_global_IoU={val_class1_iou:.6f}, saved={best_path}")
        else:
            bad_epochs += 1

        print(
            f"[Val] epoch={epoch + 1}, class1_global_IoU={val_class1_iou:.6f}, "
            f"best_class1_global_IoU={best_class1_iou:.6f}, "
            f"TP={int(total_tp)}, FP={int(total_fp)}, FN={int(total_fn)}, "
            f"no_improve={bad_epochs}/{args.patience}, "
            f"W_focal={w_focal:.6f}, W_dice={w_dice:.6f}"
        )

        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.epoch:
            ckpt_path = os.path.join(save_dir, f"SAM2-UNet-{epoch + 1}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"[Saving Snapshot:] {ckpt_path}")

        if bad_epochs >= args.patience:
            print(f"[Early Stop] epoch={epoch + 1}, best_class1_global_IoU={best_class1_iou:.6f}")
            break


if __name__ == "__main__":
    main(args)
