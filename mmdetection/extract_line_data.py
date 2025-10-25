import os
import cv2
import torch
import numpy as np
import pandas as pd
from mmcv import Config
from mmdet.apis import init_detector, inference_detector
from mmdet.utils import replace_cfg_vals, update_data_root

# ======== 用户配置 ========
CONFIG_PATH = r"D:\ZXS\LineFormer\mmdetection\work_dirs\lineformer_swin_t_new\lineformer_swin_t_config.py"
CKPT_PATH = r"D:\ZXS\LineFormer\mmdetection\work_dirs\lineformer_swin_t_new\iter_100000.pth"
IMG_PATH = r"D:\ZXS\dataset\val\images\spectrum_00003_clean.png"
SAVE_CSV = r"D:\ZXS\dataset\val\extract\spectrum_00003_clean.csv"

# 自动检测到的坐标范围（你可从 axis_ranges_v3.csv 获取或改成固定值）
X_MIN, X_MAX = 0, 4000
Y_MIN, Y_MAX = 0, 85
# 绘图区位置（如果你有检测结果就填进去；否则脚本会自动估计）
PLOT_BOX = None
# ==========================

os.makedirs(os.path.dirname(SAVE_CSV), exist_ok=True)

# 1️⃣ 加载模型
cfg = Config.fromfile(CONFIG_PATH)
cfg = replace_cfg_vals(cfg)
update_data_root(cfg)
model = init_detector(cfg, CKPT_PATH, device='cuda:0')

# 2️⃣ 推理
result = inference_detector(model, IMG_PATH)

# 3️⃣ 提取 mask 点
masks = result[1][0] if isinstance(result, tuple) else result
mask = np.zeros_like(cv2.imread(IMG_PATH)[:, :, 0], dtype=np.uint8)
for m in masks:
    mask = np.logical_or(mask, m).astype(np.uint8)

# 可视化保存
vis = cv2.imread(IMG_PATH)
vis[mask > 0] = [0, 0, 255]
cv2.imwrite(SAVE_CSV.replace('.csv', '_mask.png'), vis)

# 4️⃣ 找绘图区范围（若未给出）
def detect_plot_box(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    for c in cnts:
        x, y, w_, h_ = cv2.boundingRect(c)
        if w_ > 0.6*w and h_ > 0.6*h:
            return (x, y, x+w_, y+h_)
    return (50, 50, w-50, h-50)

img = cv2.imread(IMG_PATH)
if PLOT_BOX is None:
    PLOT_BOX = detect_plot_box(img)
x1, y1, x2, y2 = PLOT_BOX
print(f"绘图区检测结果：{PLOT_BOX}")

# 5️⃣ 像素转坐标
ys, xs = np.where(mask > 0)
x_real = X_MIN + (xs - x1) / (x2 - x1) * (X_MAX - X_MIN)
y_real = Y_MAX - (ys - y1) / (y2 - y1) * (Y_MAX - Y_MIN)

# 6️⃣ 去噪 & 排序
df = pd.DataFrame({'x': x_real, 'y': y_real})
df = df.groupby('x')['y'].mean().reset_index()
df = df.sort_values('x')

# 7️⃣ 保存CSV
df.to_csv(SAVE_CSV, index=False)
print(f"✅ 数据提取完成: {SAVE_CSV}")
