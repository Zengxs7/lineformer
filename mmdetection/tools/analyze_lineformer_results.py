import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# ========== 路径配置 ==========
IMG_DIR = r"D:\ZXS\dataset\val\images"       # 原图文件夹
CSV_DIR = r"D:\ZXS\dataset\val\csvs"          # 原始数据CSV
RESULT_DIR = r"D:\ZXS\results"                # 模型推理保存的mask结果（红色区域）
SAVE_DIR = r"D:\ZXS\analysis_results"         # 输出结果目录

IMG_SIZE = (1024, 1024)                       # 模型训练时的输入尺寸
GLOBAL_XMIN, GLOBAL_XMAX = 0, 4000
GLOBAL_YMIN, GLOBAL_YMAX = 0, 85
# ============================================

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "pred_points"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "compare_figs"), exist_ok=True)

def find_csv(image_name):
    """根据图像名寻找对应CSV"""
    base = os.path.splitext(image_name)[0]
    # 去掉常见后缀
    base_clean = base.replace("_clean", "").replace("_mask", "").replace("_pred", "")
    for f in os.listdir(CSV_DIR):
        if f.startswith(base_clean) and f.endswith(".csv"):
            return os.path.join(CSV_DIR, f)
    return None

def extract_mask_curve(img_path):
    """从推理图中提取红色mask的像素坐标"""
    img = cv2.imread(img_path)
    if img is None:
        return np.empty((0, 2))

    # 提取红色区域
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 80, 80])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 80, 80])
    upper_red2 = np.array([180, 255, 255])
    mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

    # 细化曲线
    skel = skeletonize(mask > 0)
    pts = np.column_stack(np.where(skel > 0))
    # 转换为(x, y)
    pts = np.array([[y, x] for x, y in pts])
    pts = pts[np.argsort(pts[:, 0])]
    return pts

def pixel_to_data(pts):
    """像素坐标转为 wavelength–intensity 坐标"""
    if len(pts) == 0:
        return np.empty((0, 2))
    x, y = pts[:, 0], pts[:, 1]
    wav = x / IMG_SIZE[0] * (GLOBAL_XMAX - GLOBAL_XMIN) + GLOBAL_XMIN
    inten = (1 - y / IMG_SIZE[1]) * (GLOBAL_YMAX - GLOBAL_YMIN) + GLOBAL_YMIN
    return np.stack([wav, inten], axis=1)

def process_one(img_file):
    csv_path = find_csv(img_file)
    if not csv_path:
        print(f"⚠️ 找不到对应CSV: {img_file}")
        return

    img_path = os.path.join(RESULT_DIR, img_file)
    pts_px = extract_mask_curve(img_path)
    pts_data = pixel_to_data(pts_px)
    if len(pts_data) == 0:
        print(f"❌ 未提取到曲线: {img_file}")
        return

    # 保存预测坐标
    pred_csv = os.path.join(SAVE_DIR, "pred_points", img_file.replace(".png", ".csv"))
    pd.DataFrame(pts_data, columns=["wavelength", "intensity"]).to_csv(pred_csv, index=False)

    # 可视化对比
    df_gt = pd.read_csv(csv_path)
    plt.figure(figsize=(10, 6))
    plt.plot(df_gt["wavelength"], df_gt["intensity"], 'k-', label='Ground Truth')
    plt.plot(pts_data[:, 0], pts_data[:, 1], 'r.', markersize=1.2, label='Predicted (from mask)')
    plt.xlabel("Wavelength")
    plt.ylabel("Intensity")
    plt.title(f"Compare: {img_file}")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.savefig(os.path.join(SAVE_DIR, "compare_figs", img_file))
    plt.close()

    # 简单误差评估（线性插值对齐）
    gt_interp = np.interp(pts_data[:, 0], df_gt["wavelength"], df_gt["intensity"])
    mse = np.mean((gt_interp - pts_data[:, 1]) ** 2)
    print(f"✅ {img_file}: 提取{len(pts_data)}点, MSE={mse:.3f}")

def main():
    imgs = [f for f in os.listdir(RESULT_DIR) if f.endswith(".png")]
    for img_file in imgs:
        process_one(img_file)

    print("\n🎉 所有结果已完成！")
    print(f"📁 输出目录: {SAVE_DIR}")

if __name__ == "__main__":
    main()
