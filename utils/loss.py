import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, eps=1e-7):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        target = target.float()

        pt = probs * target + (1.0 - probs) * (1.0 - target)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        bce = -(target * torch.log(probs + self.eps) + (1.0 - target) * torch.log(1.0 - probs + self.eps))
        focal = alpha_t * torch.pow(1.0 - pt, self.gamma) * bce
        return focal.mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        target = target.float()

        dims = tuple(range(1, probs.dim()))
        intersection = (probs * target).sum(dim=dims)
        denom = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class StructureLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=0.25, eps=1e-7):
        super().__init__()
        self.eps = eps
        self.focal = FocalLoss(gamma=gamma, alpha=alpha, eps=eps)
        self.dice = DiceLoss(smooth=eps)
        self.log_var_focal = nn.Parameter(torch.zeros(1))
        self.log_var_dice = nn.Parameter(torch.zeros(1))

    def _ensure_single_channel(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.size(1) > 1:
            x = x[:, :1, ...]
        return x

    def get_task_weights(self):
        w_focal = torch.exp(-self.log_var_focal)
        w_dice = torch.exp(-self.log_var_dice)
        return w_focal.squeeze(), w_dice.squeeze()

    def forward(self, logits, target):
        logits = self._ensure_single_channel(logits)
        target = self._ensure_single_channel(target)
        target = (target > 0.5).float()

        focal_loss = self.focal(logits, target)
        dice_loss = self.dice(logits, target)
        return (
            torch.exp(-self.log_var_focal) * focal_loss
            + self.log_var_focal
            + torch.exp(-self.log_var_dice) * dice_loss
            + self.log_var_dice
        )
