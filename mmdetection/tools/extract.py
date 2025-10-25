import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# ========== 配置部分 ==========
RESULT_DIR = r"D:\ZXS\results"                # 模型推理输出的mask图像
SAVE_DIR = r"D:\ZXS\extracted_points"         # 输出结果路径
IMG_SIZE = (1024, 1024)                       # 模型训练图像大小
GLOBAL_XMIN, GLOBAL_XMAX = 0, 4000            # 横轴真实范围
GLOBAL_YMIN, GLOBAL_YMAX = 0, 85              # 纵轴真实范围
# ============================================

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "figs"), exist_ok=True)

def extract_mask_curve(img_path):
    """提取推理图中红色mask区域的像素坐标"""
    img = cv2.imread(img_path)
    if img is None:
        return np.empty((0, 2))

    # HSV颜色空间提取红色区域
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([165, 30, 30])
    upper_red2 = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

    # 细化红线
    skel = skeletonize(mask > 0)
    pts = np.column_stack(np.where(skel > 0))
    if len(pts) == 0:
        return np.empty((0, 2))
    pts = np.array([[y, x] for x, y in pts])
    pts = pts[np.argsort(pts[:, 0])]

    # ✅ 新增：过滤掉靠近边界的噪声点
    h, w = img.shape[:2]
    border_margin = int(0.03 * w)  # 去掉距离边界 3% 以内的点
    pts = pts[(pts[:, 0] > border_margin) &
              (pts[:, 0] < w - border_margin) &
              (pts[:, 1] > border_margin) &
              (pts[:, 1] < h - border_margin)]

    # 自适应缩放
    scale_x = IMG_SIZE[0] / w
    scale_y = IMG_SIZE[1] / h
    pts = pts.astype(float)
    pts[:, 0] *= scale_x
    pts[:, 1] *= scale_y
    return pts

def pixel_to_data(pts):
    """像素坐标转 wavelength–intensity"""
    if len(pts) == 0:
        return np.empty((0, 2))
    x, y = pts[:, 0], pts[:, 1]
    wav = x / IMG_SIZE[0] * (GLOBAL_XMAX - GLOBAL_XMIN) + GLOBAL_XMIN
    inten = (1 - y / IMG_SIZE[1]) * (GLOBAL_YMAX - GLOBAL_YMIN) + GLOBAL_YMIN
    return np.stack([wav, inten], axis=1)

def process_one(img_file):
    img_path = os.path.join(RESULT_DIR, img_file)
    pts_px = extract_mask_curve(img_path)
    pts_data = pixel_to_data(pts_px)

    if len(pts_data) == 0:
        print(f"❌ 未提取到曲线: {img_file}")
        return

    # 保存为 CSV
    save_csv = os.path.join(SAVE_DIR, img_file.replace(".png", ".csv"))
    pd.DataFrame(pts_data, columns=["wavelength", "intensity"]).to_csv(save_csv, index=False)
    print(f"✅ 提取完成: {img_file} -> {save_csv}")

    # 可视化
    plt.figure(figsize=(10, 6))
    plt.plot(pts_data[:, 0], pts_data[:, 1], 'r.', markersize=1)
    plt.xlabel("Wavelength")
    plt.ylabel("Intensity")
    plt.title(f"Extracted Line from {img_file}")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(os.path.join(SAVE_DIR, "figs", img_file))
    plt.close()

def main():
    imgs = [f for f in os.listdir(RESULT_DIR) if f.endswith(".png")]
    for img_file in imgs:
        process_one(img_file)
    print(f"\n🎉 全部完成！输出目录: {SAVE_DIR}")

if __name__ == "__main__":
    main()
