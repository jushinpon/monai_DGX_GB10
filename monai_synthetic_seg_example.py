#!/home/opt_arm/anaconda3/envs/monai/bin/python
# -*- coding: utf-8 -*-

"""
MONAI minimal example:
Synthetic 2D binary segmentation with UNet

Environment:
    /home/opt_arm/anaconda3/envs/monai

Run:
    BUILD_MONAI=1 /home/opt_arm/anaconda3/envs/monai/bin/python monai_synthetic_seg_example.py
"""

import os
import random
import numpy as np
import torch

from monai.config import print_config
from monai.utils import set_determinism
from monai.data import Dataset, DataLoader, decollate_batch
from monai.transforms import (
    Compose,
    EnsureTyped,
    RandFlipd,
    RandRotate90d,
    ScaleIntensityd,
)
from monai.networks.nets import UNet
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete


# ============================================================
# 1. 基本設定
# ============================================================
SEED = 1234
IMAGE_SIZE = 128
NUM_TRAIN = 80
NUM_VAL = 20
BATCH_SIZE = 8
MAX_EPOCHS = 5
LEARNING_RATE = 1e-3
MODEL_OUT = "best_monai_unet_synthetic.pth"

set_determinism(seed=SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 2. 建立合成資料 (synthetic data)
#    這裡做簡單的圓形/橢圓形前景分割
# ============================================================
def make_one_sample(image_size=128):
    """
    回傳:
        image: shape (1, H, W), float32
        label: shape (1, H, W), float32
    """
    h, w = image_size, image_size
    yy, xx = np.mgrid[0:h, 0:w]

    # 隨機圓心與半徑
    cx = np.random.randint(w // 4, 3 * w // 4)
    cy = np.random.randint(h // 4, 3 * h // 4)
    rx = np.random.randint(w // 10, w // 5)
    ry = np.random.randint(h // 10, h // 5)

    # 橢圓 mask
    mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
    label = np.zeros((h, w), dtype=np.float32)
    label[mask] = 1.0

    # 背景 + 前景 + 雜訊
    image = np.random.normal(loc=0.15, scale=0.05, size=(h, w)).astype(np.float32)
    image += label * np.random.uniform(0.55, 0.85)
    image += np.random.normal(loc=0.0, scale=0.03, size=(h, w)).astype(np.float32)

    # clip 到合理範圍
    image = np.clip(image, 0.0, 1.0)

    # 加 channel 維度 -> (1, H, W)
    image = np.expand_dims(image, axis=0).astype(np.float32)
    label = np.expand_dims(label, axis=0).astype(np.float32)

    return {"image": image, "label": label}


def build_dataset(num_samples, image_size=128):
    return [make_one_sample(image_size=image_size) for _ in range(num_samples)]


train_files = build_dataset(NUM_TRAIN, IMAGE_SIZE)
val_files = build_dataset(NUM_VAL, IMAGE_SIZE)


# ============================================================
# 3. MONAI transforms
# ============================================================
train_transforms = Compose(
    [
        ScaleIntensityd(keys=["image"]),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandRotate90d(keys=["image", "label"], prob=0.5, max_k=3),
        EnsureTyped(keys=["image", "label"], dtype=torch.float32),
    ]
)

val_transforms = Compose(
    [
        ScaleIntensityd(keys=["image"]),
        EnsureTyped(keys=["image", "label"], dtype=torch.float32),
    ]
)

train_ds = Dataset(data=train_files, transform=train_transforms)
val_ds = Dataset(data=val_files, transform=val_transforms)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)


# ============================================================
# 4. 建立 MONAI 模型 (UNet)
# ============================================================
model = UNet(
    spatial_dims=2,
    in_channels=1,
    out_channels=1,
    channels=(16, 32, 64, 128),
    strides=(2, 2, 2),
    num_res_units=2,
).to(device)

loss_function = DiceLoss(sigmoid=True)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

dice_metric = DiceMetric(include_background=True, reduction="mean")
post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
post_label = Compose([AsDiscrete(threshold=0.5)])


# ============================================================
# 5. 顯示環境資訊
# ============================================================
print("=" * 60)
print("MONAI example: synthetic 2D segmentation")
print("=" * 60)
print(f"Device                : {device}")
print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU                   : {torch.cuda.get_device_name(0)}")
    print(f"Capability            : {torch.cuda.get_device_capability(0)}")
print(f"BUILD_MONAI           : {os.environ.get('BUILD_MONAI', '0')}")
print_config()
print("=" * 60)


# ============================================================
# 6. 訓練與驗證
# ============================================================
best_metric = -1.0
best_metric_epoch = -1

for epoch in range(MAX_EPOCHS):
    print(f"\nEpoch {epoch + 1}/{MAX_EPOCHS}")
    print("-" * 60)

    # ----------------------------
    # Training
    # ----------------------------
    model.train()
    epoch_loss = 0.0
    step = 0

    for batch_data in train_loader:
        step += 1
        images = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        print(f"Train step {step:02d}/{len(train_loader):02d}, loss = {loss.item():.6f}")

    epoch_loss /= max(step, 1)
    print(f"Average training loss: {epoch_loss:.6f}")

    # ----------------------------
    # Validation
    # ----------------------------
    model.eval()
    dice_metric.reset()

    with torch.no_grad():
        for val_data in val_loader:
            val_images = val_data["image"].to(device)
            val_labels = val_data["label"].to(device)

            val_outputs = model(val_images)

            val_outputs_list = [post_pred(i) for i in decollate_batch(val_outputs)]
            val_labels_list = [post_label(i) for i in decollate_batch(val_labels)]

            dice_metric(y_pred=val_outputs_list, y=val_labels_list)

    metric = dice_metric.aggregate().item()
    dice_metric.reset()

    print(f"Validation Dice: {metric:.6f}")

    if metric > best_metric:
        best_metric = metric
        best_metric_epoch = epoch + 1
        torch.save(model.state_dict(), MODEL_OUT)
        print(f"Best model saved to: {MODEL_OUT}")

print("\n" + "=" * 60)
print("Training finished")
print(f"Best validation Dice : {best_metric:.6f}")
print(f"Best metric epoch    : {best_metric_epoch}")
print(f"Saved model          : {MODEL_OUT}")
print("=" * 60)