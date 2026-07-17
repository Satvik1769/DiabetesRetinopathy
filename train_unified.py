"""
train_unified.py
Single multi-task model trained simultaneously on EyePACS + Messidor-2 + IDRiD.

Outputs per image:
  - DR grade 0-4 (classification + ordinal regression head)
  - 5 lesion segmentation maps: MA, HE, SE, EX, OD  (U-Net decoder)

EfficientNet-B4 encoder is shared between both tasks.
Segmentation loss is only applied to IDRiD samples (the only dataset with masks).
EyePACS and Messidor contribute classification loss only.
"""

import os
import cv2
import h5py
import contextlib
import numpy as np
import pandas as pd
from PIL import Image
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ─── CONFIG ──────────────────────────────────────────────────────────────────
EYEPACS_H5       = './data/eyepacs_preprocessed.h5'
MESSIDOR_CSV     = './data/messidor_data.csv'
MESSIDOR_IMGS    = '../../../Downloads/messidor-2/messidor-2/preprocess/'
IDRID_TRAIN_CSV  = '../../../Downloads/Disease_Grading/Groundtruths/IDRiD_Disease Grading_Training Labels.csv'
IDRID_TEST_CSV   = '../../../Downloads/Disease_Grading/Groundtruths/IDRiD_Disease Grading_Testing Labels.csv'
IDRID_TRAIN_IMGS = '../../../Downloads/Disease_Grading/Original_Images/Training_Set'
IDRID_TEST_IMGS  = '../../../Downloads/Disease_Grading/Original_Images/Testing_Set'
IDRID_SEG_TRAIN  = '../../../Downloads/Segmentation/Groundtruths/Training_Set'
IDRID_SEG_TEST   = '../../../Downloads/Segmentation/Groundtruths/Testing_Set'

IMAGE_SIZE  = 448
BATCH_SIZE  = 8
EPOCHS      = 40
LR          = 2e-4
GRAD_ACCUM  = 4
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_WORKERS = 0
CHECKPOINT  = 'unified_best.pth'

NUM_CLS     = 5
SEG_CLASSES = ['Microaneurysms', 'Haemorrhages', 'Soft_Exudates', 'Hard_Exudates', 'Optic_Disc']
SEG_SUFFIX  = {'Microaneurysms': '_MA', 'Haemorrhages': '_HE', 'Soft_Exudates': '_SE',
               'Hard_Exudates': '_EX', 'Optic_Disc': '_OD'}
NUM_SEG     = len(SEG_CLASSES)

# ─── TRANSFORMS ──────────────────────────────────────────────────────────────
# Both train and val transforms accept optional mask0..mask4 extra targets
# so the same transform object works for image-only (EyePACS/Messidor) and
# image+mask (IDRiD) calls — unused extra targets are silently ignored.
_mask_targets = {f'mask{i}': 'mask' for i in range(NUM_SEG)}

train_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Affine(scale=(0.9, 1.1), translate_percent=0.05, rotate=(-15, 15), p=0.4),
    A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
    A.HueSaturationValue(10, 20, 10, p=0.4),
    A.OneOf([A.GaussNoise(p=0.5), A.GaussianBlur(blur_limit=3, p=0.5)], p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
], additional_targets=_mask_targets)

val_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
], additional_targets=_mask_targets)


# ─── DATASETS ────────────────────────────────────────────────────────────────

def _empty_seg():
    """Placeholder seg tensor for datasets without masks."""
    return torch.zeros(NUM_SEG, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)


class EyePACSDataset(Dataset):
    """EyePACS H5 – DR classification only.  Lazy HDF5 reading (1 file handle per worker)."""

    def __init__(self, h5_path, split, transform, oversample=True):
        self.h5_path   = h5_path
        self.split     = split
        self.transform = transform
        self._h5       = None  # opened lazily per worker

        with h5py.File(h5_path, 'r') as f:
            self.labels = f[f'{split}/labels'][:]

        self.indices = self._oversample() if (oversample and split == 'train') else np.arange(len(self.labels))
        print(f"EyePACS {split}: {len(self.labels)} raw → {len(self.indices)} after oversample | "
              f"dist={dict(Counter(self.labels[self.indices]))}")

    def _oversample(self):
        max_c   = np.bincount(self.labels, minlength=5).max()
        targets = [max_c, int(max_c * 1.5), int(max_c * 1.5), max_c * 2, max_c * 2]
        idx     = []
        for c in range(5):
            ci = np.where(self.labels == c)[0]
            if not len(ci):
                continue
            reps = max(1, targets[c] // len(ci))
            idx += list(ci) * reps
            rem  = targets[c] - reps * len(ci)
            if rem > 0:
                idx += np.random.choice(ci, rem, replace=True).tolist()
        np.random.shuffle(idx)
        return np.array(idx)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, 'r')
        raw = int(self.indices[i])
        img = self._h5[f'{self.split}/images'][raw]       # (H, W, 3) uint8
        lbl = int(self.labels[raw])
        img = self.transform(image=img)['image']
        return img, torch.tensor(lbl, dtype=torch.long), _empty_seg(), torch.tensor(False)

    def __del__(self):
        if self._h5 is not None:
            try:
                self._h5.close()
            except Exception:
                pass


class MessidorDataset(Dataset):
    """Messidor-2 CSV – DR classification only."""

    def __init__(self, csv_path, img_folder, transform, train=True):
        df  = pd.read_csv(csv_path)
        df  = df[df['adjudicated_gradable'] == 1].reset_index(drop=True)
        tr, va = train_test_split(df, test_size=0.2, random_state=42, stratify=df['level'])
        self.df         = (tr if train else va).reset_index(drop=True)
        self.img_folder = img_folder
        self.transform  = transform
        split_name      = 'train' if train else 'val'
        print(f"Messidor {split_name}: {len(self.df)} images | dist={dict(Counter(self.df['level'].tolist()))}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row  = self.df.iloc[i]
        img  = np.array(Image.open(os.path.join(self.img_folder, row['image'])).convert('RGB'))
        img  = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        lbl  = int(row['level'])
        img  = self.transform(image=img)['image']
        return img, torch.tensor(lbl, dtype=torch.long), _empty_seg(), torch.tensor(False)


class IDRiDDataset(Dataset):
    """IDRiD – DR classification + 5-lesion segmentation masks."""

    def __init__(self, csv_path, img_folder, seg_folder, transform):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        valid = {f[:-4] for f in os.listdir(img_folder) if f.endswith('.jpg')}
        self.df         = df[df['Image name'].isin(valid)].reset_index(drop=True)
        self.img_folder = img_folder
        self.seg_folder = seg_folder
        self.transform  = transform
        print(f"IDRiD ({img_folder.split('/')[-1]}): {len(self.df)} images with segmentation")

    def __len__(self):
        return len(self.df)

    def _load_mask(self, name, lesion):
        path = os.path.join(self.seg_folder, lesion, f'{name}{SEG_SUFFIX[lesion]}.tif')
        if not os.path.exists(path):
            return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            return np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        m = (m > 0).astype(np.uint8)
        return cv2.resize(m, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)

    def __getitem__(self, i):
        row    = self.df.iloc[i]
        name   = row['Image name']
        img    = np.array(Image.open(os.path.join(self.img_folder, name + '.jpg')).convert('RGB'))
        masks  = [self._load_mask(name, l) for l in SEG_CLASSES]

        aug    = self.transform(image=img, **{f'mask{j}': masks[j] for j in range(NUM_SEG)})
        img_t  = aug['image']
        seg_t  = torch.stack([torch.from_numpy(aug[f'mask{j}']).float() for j in range(NUM_SEG)])
        lbl    = int(row['Retinopathy grade'])
        return img_t, torch.tensor(lbl, dtype=torch.long), seg_t, torch.tensor(True)


# ─── MODEL ───────────────────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx  = nn.AdaptiveMaxPool2d(1)
        self.fc  = nn.Sequential(nn.Conv2d(ch, max(ch // r, 1), 1, bias=False), nn.ReLU(),
                                  nn.Conv2d(max(ch // r, 1), ch, 1, bias=False))
        self.sig = nn.Sigmoid()

    def forward(self, x):
        return x * self.sig(self.fc(self.avg(x)) + self.fc(self.mx(x)))


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sig  = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(1, keepdim=True)
        mx  = x.max(1, keepdim=True).values
        return x * self.sig(self.conv(torch.cat([avg, mx], 1)))


class CBAM(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.ca = ChannelAttention(ch)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


class DecBlock(nn.Module):
    """Upsample ×2, optionally concat encoder skip, then double-conv."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up      = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        merged_ch    = in_ch // 2 + skip_ch
        self.conv    = nn.Sequential(
            nn.Conv2d(merged_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UnifiedDRModel(nn.Module):
    """
    EfficientNet-B4 backbone shared between DR classification and lesion segmentation.

    Encoder channel/spatial map at 448×448 input:
      enc0  features[0]      224×224   48ch   (stem)
      enc1  features[1]      224×224   24ch
      enc2  features[2]      112×112   32ch
      enc3  features[3]       56×56    56ch
      enc4  features[4+5]     28×28   160ch
      enc5  features[6+7]     14×14   448ch
      enc6  features[8]       14×14  1792ch

    Decoder (U-Net style skip connections):
      bottleneck  1792→512   14×14
      dec1        512→256    14→28   skip=enc4 (160ch)
      dec2        256→128    28→56   skip=enc3  (56ch)
      dec3        128→64     56→112  skip=enc2  (32ch)
      dec4         64→32    112→224  skip=enc1  (24ch)
      dec5         32→16    224→448  no skip
      seg_out      16→5     448×448  binary mask logits
    """

    def __init__(self, num_cls: int = 5):
        super().__init__()
        bb = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1)
        f  = bb.features

        self.enc0 = f[0]
        self.enc1 = f[1]
        self.enc2 = f[2]
        self.enc3 = f[3]
        self.enc4 = nn.Sequential(f[4], f[5])
        self.enc5 = nn.Sequential(f[6], f[7])
        self.enc6 = f[8]
        self.pool = bb.avgpool

        self.cbam = CBAM(1792)

        self.bottleneck = nn.Sequential(
            nn.Conv2d(1792, 512, 1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True),
        )

        # Classification heads
        self.cls_head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(1792, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(512, num_cls),
        )
        # Ordinal head: num_cls-1 binary outputs P(y > k) for k=0..3
        self.ord_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(1792, num_cls - 1),
        )

        # U-Net decoder
        self.dec1 = DecBlock(512, 160, 256)
        self.dec2 = DecBlock(256,  56, 128)
        self.dec3 = DecBlock(128,  32,  64)
        self.dec4 = DecBlock(64,   24,  32)
        self.dec5 = DecBlock(32,    0,  16)
        self.seg_out = nn.Conv2d(16, NUM_SEG, 1)

        self._all_encoder_mods = [self.enc0, self.enc1, self.enc2,
                                   self.enc3, self.enc4, self.enc5, self.enc6]
        self._freeze_encoder(True)
        self._init_new_weights()

    # ── weight init ──────────────────────────────────────────────────────────
    def _init_new_weights(self):
        new_modules = [self.cls_head, self.ord_head, self.bottleneck,
                       self.dec1, self.dec2, self.dec3, self.dec4, self.dec5, self.seg_out]
        for m in new_modules:
            for layer in m.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                elif isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                    nn.init.kaiming_normal_(layer.weight)
                elif isinstance(layer, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    nn.init.ones_(layer.weight)
                    nn.init.zeros_(layer.bias)

    # ── gradual unfreezing ───────────────────────────────────────────────────
    def _freeze_encoder(self, freeze: bool):
        for enc in self._all_encoder_mods:
            for p in enc.parameters():
                p.requires_grad = not freeze

    def unfreeze_stages(self, n: int):
        """Unfreeze last n encoder stages (call at appropriate epoch)."""
        for enc in self._all_encoder_mods[-n:]:
            for p in enc.parameters():
                p.requires_grad = True

    # ── forward ─────────────────────────────────────────────────────────────
    def forward(self, x):
        s0 = self.enc0(x)   # (B,   48, 224, 224)
        s1 = self.enc1(s0)  # (B,   24, 224, 224)
        s2 = self.enc2(s1)  # (B,   32, 112, 112)
        s3 = self.enc3(s2)  # (B,   56,  56,  56)
        s4 = self.enc4(s3)  # (B,  160,  28,  28)
        _  = self.enc5(s4)  # (B,  448,  14,  14)  — not used as skip
        s6 = self.enc6(_)   # (B, 1792,  14,  14)

        # Classification
        attn   = self.cbam(s6)
        pooled = torch.flatten(self.pool(attn), 1)   # (B, 1792)
        cls    = self.cls_head(pooled)
        ordinal = self.ord_head(pooled)

        # Segmentation decoder
        bn = self.bottleneck(s6)    # (B, 512,  14,  14)
        d1 = self.dec1(bn,  s4)    # (B, 256,  28,  28)
        d2 = self.dec2(d1,  s3)    # (B, 128,  56,  56)
        d3 = self.dec3(d2,  s2)    # (B,  64, 112, 112)
        d4 = self.dec4(d3,  s1)    # (B,  32, 224, 224)
        d5 = self.dec5(d4)         # (B,  16, 448, 448)
        seg = self.seg_out(d5)     # (B,   5, 448, 448)  raw logits

        return cls, ordinal, seg


# ─── LOSSES ──────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weights=None):
        super().__init__()
        self.gamma   = gamma
        self.weights = weights

    def forward(self, logits, targets):
        targets = targets.long()
        ce  = F.cross_entropy(logits, targets, weight=self.weights, reduction='none')
        pt  = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class OrdinalLoss(nn.Module):
    """
    Each output k represents P(y > k).
    Targets are cumulative: ordinal[b, k] = 1 if label[b] > k else 0.
    Use raw logits with binary_cross_entropy_with_logits (no sigmoid before loss).
    """

    def __init__(self, num_cls: int = 5):
        super().__init__()
        self.k = num_cls - 1

    def forward(self, logits, targets):
        targets = targets.long()
        ord_t   = torch.zeros(targets.size(0), self.k, device=targets.device)
        for j in range(self.k):
            ord_t[:, j] = (targets > j).float()
        return F.binary_cross_entropy_with_logits(logits, ord_t)


def dice_bce_loss(pred_logits, targets, eps=1e-6):
    """Balanced Dice + BCE for highly imbalanced binary seg maps."""
    bce = F.binary_cross_entropy_with_logits(pred_logits, targets)
    p   = torch.sigmoid(pred_logits)
    num = 2 * (p * targets).sum(dim=(2, 3))
    den = (p + targets).sum(dim=(2, 3)) + eps
    dice = (1 - num / den).mean()
    return 0.5 * bce + 0.5 * dice


class UnifiedLoss(nn.Module):
    def __init__(self, cls_weights=None):
        super().__init__()
        self.focal   = FocalLoss(gamma=2.0, weights=cls_weights)
        self.ordinal = OrdinalLoss(NUM_CLS)

    def forward(self, cls, ordinal, seg, labels, seg_masks, has_seg):
        cls_loss = self.focal(cls, labels)
        ord_loss = self.ordinal(ordinal, labels)

        seg_loss = torch.tensor(0.0, device=cls.device)
        if has_seg.any():
            idx      = has_seg.nonzero(as_tuple=True)[0]
            seg_loss = dice_bce_loss(seg[idx], seg_masks[idx].to(cls.device))

        # 0.6 cls + 0.25 ordinal + 0.15 seg
        total = 0.6 * cls_loss + 0.25 * ord_loss + 0.15 * seg_loss
        return total, cls_loss, ord_loss, seg_loss


# ─── PREDICTION HELPERS ──────────────────────────────────────────────────────

def ordinal_to_class(ord_logits):
    """Sum P(y > k) gives E[y]; round to nearest integer class."""
    probs = torch.sigmoid(ord_logits)          # (B, k)
    return probs.sum(dim=1).round().long().clamp(0, NUM_CLS - 1)


def ensemble_predict(cls_logits, ord_logits):
    """Weighted ensemble of softmax class probs + ordinal one-hot."""
    cls_probs = cls_logits.softmax(1)                                   # (B, C)
    ord_cls   = ordinal_to_class(ord_logits)                            # (B,)
    ord_probs = torch.zeros_like(cls_probs)
    ord_probs.scatter_(1, ord_cls.unsqueeze(1), 1.0)
    return (0.7 * cls_probs + 0.3 * ord_probs).argmax(1)


# ─── TRAINING ────────────────────────────────────────────────────────────────

def make_autocast():
    if DEVICE == 'cuda':
        return torch.amp.autocast('cuda')
    return contextlib.nullcontext()


def train_epoch(model, loader, optimizer, criterion, scaler, epoch):
    model.train()
    total_loss = cls_sum = ord_sum = seg_sum = 0.0
    preds_all, labels_all = [], []

    bar = tqdm(loader, desc=f"Epoch {epoch + 1} train")
    optimizer.zero_grad()

    for step, (imgs, labels, seg_masks, has_seg) in enumerate(bar):
        imgs      = imgs.to(DEVICE, non_blocking=True)
        labels    = labels.to(DEVICE, non_blocking=True)
        seg_masks = seg_masks.to(DEVICE, non_blocking=True)
        has_seg   = has_seg.to(DEVICE, non_blocking=True)

        with make_autocast():
            cls, ordinal, seg         = model(imgs)
            loss, c_l, o_l, s_l = criterion(cls, ordinal, seg, labels, seg_masks, has_seg)
            loss_scaled = loss / GRAD_ACCUM

        if scaler is not None:
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        if (step + 1) % GRAD_ACCUM == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item()
        cls_sum    += c_l.item()
        ord_sum    += o_l.item()
        seg_sum    += s_l.item()

        with torch.no_grad():
            preds_all.extend(ensemble_predict(cls, ordinal).cpu().numpy())
            labels_all.extend(labels.cpu().numpy())

        bar.set_postfix(loss=f'{loss.item():.3f}', seg=f'{s_l.item():.3f}')

    # Flush remaining grads if loader size not divisible by GRAD_ACCUM
    if len(loader) % GRAD_ACCUM != 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        optimizer.zero_grad()

    n   = len(loader)
    acc = accuracy_score(labels_all, preds_all)
    qwk = cohen_kappa_score(labels_all, preds_all, weights='quadratic')
    print(f"  Train | loss={total_loss/n:.4f}  cls={cls_sum/n:.4f}  "
          f"ord={ord_sum/n:.4f}  seg={seg_sum/n:.4f}  acc={acc:.4f}  qwk={qwk:.4f}")
    return total_loss / n, acc, qwk


def evaluate(model, loader, has_idrid=False):
    model.eval()
    preds_all, labels_all = [], []
    iou_sum, iou_n = 0.0, 0

    with torch.no_grad():
        for imgs, labels, seg_masks, has_seg in tqdm(loader, desc="Val"):
            imgs   = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            # TTA: original + horizontal flip
            with make_autocast():
                cls1, ord1, seg1 = model(imgs)
                cls2, ord2, seg2 = model(imgs.flip(3))

            cls    = (cls1 + cls2) / 2
            ordinal = (ord1 + ord2) / 2
            seg    = (seg1 + seg2) / 2

            preds_all.extend(ensemble_predict(cls, ordinal).cpu().numpy())
            labels_all.extend(labels.cpu().numpy())

            # IoU only for IDRiD samples
            if has_idrid and has_seg.any():
                idx      = has_seg.nonzero(as_tuple=True)[0]
                pred_bin = (seg[idx].sigmoid() > 0.5)
                true_bin = seg_masks[idx].to(DEVICE).bool()
                inter    = (pred_bin & true_bin).float().sum((2, 3))
                union    = (pred_bin | true_bin).float().sum((2, 3))
                valid    = union > 0
                if valid.any():
                    iou_sum += ((inter[valid] + 1e-6) / (union[valid] + 1e-6)).mean().item()
                    iou_n   += 1

    acc = accuracy_score(labels_all, preds_all)
    qwk = cohen_kappa_score(labels_all, preds_all, weights='quadratic')
    f1  = f1_score(labels_all, preds_all, average='weighted', zero_division=0)
    iou = iou_sum / iou_n if iou_n > 0 else 0.0
    return qwk, acc, f1, iou


# ─── MAIN ────────────────────────────────────────────────────────────────────

def main():
    print(f"Device: {DEVICE}  |  Image size: {IMAGE_SIZE}  |  Batch: {BATCH_SIZE}")

    # ── Build datasets (skip if paths don't exist) ───────────────────────────
    train_parts, val_parts = [], []

    if os.path.exists(EYEPACS_H5):
        train_parts.append(EyePACSDataset(EYEPACS_H5, 'train', train_transform, oversample=True))
        val_parts.append(EyePACSDataset(EYEPACS_H5,   'val',   val_transform,   oversample=False))
    else:
        print(f"[SKIP] EyePACS H5 not found at {EYEPACS_H5}")

    if os.path.exists(MESSIDOR_CSV) and os.path.exists(MESSIDOR_IMGS):
        train_parts.append(MessidorDataset(MESSIDOR_CSV, MESSIDOR_IMGS, train_transform, train=True))
        val_parts.append(MessidorDataset(MESSIDOR_CSV,   MESSIDOR_IMGS, val_transform,   train=False))
    else:
        print("[SKIP] Messidor-2 not found")

    has_idrid = False
    if os.path.exists(IDRID_TRAIN_CSV) and os.path.exists(IDRID_TRAIN_IMGS):
        train_parts.append(IDRiDDataset(IDRID_TRAIN_CSV, IDRID_TRAIN_IMGS, IDRID_SEG_TRAIN, train_transform))
        has_idrid = True
    else:
        print("[SKIP] IDRiD train not found")

    if os.path.exists(IDRID_TEST_CSV) and os.path.exists(IDRID_TEST_IMGS):
        val_parts.append(IDRiDDataset(IDRID_TEST_CSV, IDRID_TEST_IMGS, IDRID_SEG_TEST, val_transform))
    else:
        print("[SKIP] IDRiD test not found")

    if not train_parts:
        raise RuntimeError("No training datasets found. Check your paths in CONFIG.")

    train_ds = ConcatDataset(train_parts) if len(train_parts) > 1 else train_parts[0]
    val_ds   = ConcatDataset(val_parts)   if len(val_parts)   > 1 else val_parts[0]

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=(DEVICE == 'cuda'), drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=(DEVICE == 'cuda'))

    print(f"\nTotal train samples: {len(train_ds)},  val samples: {len(val_ds)}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = UnifiedDRModel(num_cls=NUM_CLS).to(DEVICE)

    # Class weights from EyePACS (largest dataset; drives class imbalance)
    ey_labels = train_parts[0].labels if hasattr(train_parts[0], 'labels') else np.zeros(1)
    cw = compute_class_weight('balanced', classes=np.arange(NUM_CLS), y=ey_labels)
    class_weights = torch.FloatTensor(cw).to(DEVICE)
    print(f"Class weights: {cw.round(3)}")

    criterion = UnifiedLoss(cls_weights=class_weights)

    # Separate LRs: frozen backbone gets LR×0.01, decoder+heads get full LR
    backbone_params, head_params = [], []
    enc_names = {'enc0', 'enc1', 'enc2', 'enc3', 'enc4', 'enc5', 'enc6'}
    for name, p in model.named_parameters():
        if any(e in name for e in enc_names):
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': LR * 0.01, 'weight_decay': 1e-4},
        {'params': head_params,     'lr': LR,         'weight_decay': 1e-3},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler('cuda') if DEVICE == 'cuda' else None

    # Gradual unfreezing: epoch → how many encoder stages to unfreeze
    UNFREEZE = {0: 0, 10: 2, 20: 4, 30: 7}

    # ── Resume checkpoint ─────────────────────────────────────────────────────
    best_qwk, patience_count = 0.0, 0
    PATIENCE    = 15
    start_epoch = 0

    if os.path.exists(CHECKPOINT):
        try:
            ck = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ck['state_dict'])
            optimizer.load_state_dict(ck['optimizer'])
            scheduler.load_state_dict(ck['scheduler'])
            start_epoch = ck['epoch']
            best_qwk    = ck['qwk']
            print(f"Resumed from epoch {start_epoch}, best QWK={best_qwk:.4f}")
        except Exception as e:
            print(f"Could not resume checkpoint: {e}")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, EPOCHS):

        # Gradual backbone unfreezing
        if epoch in UNFREEZE:
            n = UNFREEZE[epoch]
            model.unfreeze_stages(n)
            print(f"Epoch {epoch}: backbone stages unfrozen = {n}")

        train_epoch(model, train_loader, optimizer, criterion, scaler, epoch)
        val_qwk, val_acc, val_f1, val_iou = evaluate(model, val_loader, has_idrid=has_idrid)
        scheduler.step()

        print(f"  Val  | QWK={val_qwk:.4f}  Acc={val_acc:.4f}  "
              f"F1={val_f1:.4f}  IoU={val_iou:.4f}  LR={optimizer.param_groups[1]['lr']:.1e}")

        if val_qwk > best_qwk:
            best_qwk      = val_qwk
            patience_count = 0
            torch.save({
                'epoch':      epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer':  optimizer.state_dict(),
                'scheduler':  scheduler.state_dict(),
                'qwk':        best_qwk,
                'acc':        val_acc,
                'iou':        val_iou,
            }, CHECKPOINT)
            print(f"  >> Saved best model (QWK={best_qwk:.4f})")
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    print(f"\nDone. Best QWK: {best_qwk:.4f}")


if __name__ == '__main__':
    main()
