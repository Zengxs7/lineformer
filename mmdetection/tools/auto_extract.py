# 文件：tools/auto_extract_coords.py
import cv2
import pytesseract
import numpy as np
import json, os, re
import pandas as pd
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# ========== 路径配置 ==========
IMG_DIR = r"D:\ZXS\dataset\val\images"
RESULT_DIR = r"D:\ZXS\results"
CSV_DIR = r"D:\ZXS\dataset\val\csvs"
SAVE_DIR = r"D:\ZXS\analysis_results"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "auto_coords"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "compare_figs"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "pred_points"), exist_ok=True)

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # 你要安装 tesseract

# ========== 1. 检测绘图区和刻度 ==========
def detect_axes_and_range(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 200)

    # 找外边框
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(roi)

    # 识别数字
    text = pytesseract.image_to_string(gray, config='--psm 6 digits')
    nums = re.findall(r'\d+', text)
    nums = sorted(set(map(int, nums)))
    if len(nums) >= 4:
        # 假设最小2个是y轴, 最大2个是x轴
        y_min, y_max = nums[0], nums[1]
        x_min, x_max = nums[-2], nums[-1]
    else:
        x_min, x_max, y_min, y_max = 0, 4000, 0, 85  # fallback

    return (x, y, w, h), (x_min, x_max, y_min, y_max)

# ========== 2. 提取红色mask ==========
def extract_mask_curve(img_path):
    img = cv2.imread(img_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 80, 80), (10, 255, 255)) | cv2.inRange(hsv, (170, 80, 80), (180, 255, 255))
    skel = skeletonize(mask > 0)
    pts = np.column_stack(np.where(skel > 0))
    pts = np.array([[y, x] for x, y in pts])
    pts = pts[np.argsort(pts[:, 0])]
    return pts

# ========== 3. 坐标变换 ==========
def map_pixel_to_data(pts, roi, ranges):
    if len(pts) == 0:
        return np.empty((0, 2))
    x0, y0, w, h = roi
    x_min, x_max, y_min, y_max = ranges
    # 限制到绘图区
    pts = pts[(pts[:,0]>=x0)&(pts[:,0]<=x0+w)&(pts[:,1]>=y0)&(pts[:,1]<=y0+h)]
    if len(pts)==0: return np.empty((0,2))
    x_norm = (pts[:,0]-x0)/w
    y_norm = 1 - (pts[:,1]-y0)/h
    wav = x_norm*(x_max-x_min)+x_min
    inten = y_norm*(y_max-y_min)+y_min
    return np.stack([wav, inten], axis=1)

# ========== 4. 主流程 ==========
def process_one(img_name):
    print(f"🔍 处理 {img_name}...")
    img_path = os.path.join(RESULT_DIR, img_name)
    csv_path = os.path.join(CSV_DIR, img_name.replace("_clean.png",".csv"))

    roi, ranges = detect_axes_and_range(os.path.join(IMG_DIR, img_name))
    pts = extract_mask_curve(img_path)
    pts_data = map_pixel_to_data(pts, roi, ranges)

    # 保存坐标
    pd.DataFrame(pts_data, columns=["wavelength", "intensity"]).to_csv(
        os.path.join(SAVE_DIR, "pred_points", img_name.replace(".png",".csv")), index=False)

    # 保存范围信息
    json.dump({"roi": roi, "range": ranges},
              open(os.path.join(SAVE_DIR, "auto_coords", img_name.replace(".png",".json")), "w"), indent=2)

    # 可视化
    df_gt = pd.read_csv(csv_path)
    plt.figure(figsize=(8,5))
    plt.plot(df_gt["wavelength"], df_gt["intensity"], 'k-', label="Ground Truth")
    plt.plot(pts_data[:,0], pts_data[:,1], 'r.', markersize=1, label="Predicted")
    plt.legend(); plt.grid(True,linestyle='--',alpha=0.4)
    plt.title(img_name)
    plt.savefig(os.path.join(SAVE_DIR, "compare_figs", img_name))
    plt.close()

# ========== 主入口 ==========
def main():
    imgs = [f for f in os.listdir(RESULT_DIR) if f.endswith(".png")]
    for f in imgs:
        process_one(f)
    print("\n✅ 全部处理完成！")

if __name__ == "__main__":
    main()
