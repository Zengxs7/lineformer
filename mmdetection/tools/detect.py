import os
import cv2
import numpy as np
import pytesseract
import pandas as pd
from PIL import Image

# 设置 tesseract 路径
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ====== 路径配置 ======
IMG_DIR = r"D:\ZXS\dataset\val\images"      # 输入图像目录
SAVE_DIR = r"D:\ZXS\axis_detect_results_v3" # 输出保存路径
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "annotated"), exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "ocr_raw"), exist_ok=True)

# ====== 参数 ======
OCR_CONF_THRESH = 40
MIN_RECT_AREA = 20000

# ====== 工具函数 ======
def ocr_text(image, rotate=False):
    """OCR识别（可选择旋转90°）"""
    if rotate:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    text = pytesseract.image_to_string(Image.fromarray(image), config="--psm 6 digits")
    nums = []
    for t in text.replace("\n", " ").split():
        try:
            nums.append(float(t.replace("O", "0").replace(",", "")))
        except:
            continue
    return nums

def find_plot_box(gray):
    """检测绘图区矩形框"""
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    edges = cv2.Canny(th, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9,9))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_RECT_AREA: continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02*peri, True)
        if len(approx) == 4:
            xs, ys = approx[:,0,0], approx[:,0,1]
            x1,x2,y1,y2 = xs.min(), xs.max(), ys.min(), ys.max()
            pad = int(0.02*min(h,w))
            candidates.append((area,(max(0,x1-pad), max(0,y1-pad), min(w-1,x2+pad), min(h-1,y2+pad))))
    if not candidates: return None
    return sorted(candidates, key=lambda x:-x[0])[0][1]

def infer_axis_range(img, box):
    """检测X/Y轴范围"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    x1,y1,x2,y2 = box
    h,w = gray.shape[:2]
    crop = gray[y1:y2, x1:x2]

    # ---- X轴 ----
    bottom = crop[int(0.85*(y2-y1)):, :]
    x_vals = ocr_text(bottom)

    # ---- Y轴（旋转后识别）----
    left = gray[y1:y2, max(0, x1-80):x1+40]
    y_vals = ocr_text(left, rotate=True)

    # ---- 估计或默认 ----
    x_min, x_max = (min(x_vals), max(x_vals)) if len(x_vals)>=2 else (0,4000)
    y_min, y_max = (min(y_vals), max(y_vals)) if len(y_vals)>=2 else (0,85)

    # === 自动修正逻辑 ===
    if (y_max - y_min) < 20 and y_max < 10:
        y_min, y_max = y_min * 10, y_max * 10

    return x_min, x_max, y_min, y_max, x_vals, y_vals

def annotate(img, box, ranges, out_path):
    x1,y1,x2,y2 = box
    x_min,x_max,y_min,y_max = ranges
    vis = img.copy()
    cv2.rectangle(vis, (x1,y1),(x2,y2),(0,0,255),2)
    txt = f"x:[{x_min:.1f},{x_max:.1f}] y:[{y_min:.1f},{y_max:.1f}]"
    cv2.putText(vis, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0),2,cv2.LINE_AA)
    cv2.imwrite(out_path, vis)

# ====== 主流程 ======
def process(img_name):
    path = os.path.join(IMG_DIR, img_name)
    img = cv2.imread(path)
    if img is None: return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    box = find_plot_box(gray)
    if box is None:
        print(f"❌ 无法检测绘图区: {img_name}")
        return None

    x_min,x_max,y_min,y_max,x_vals,y_vals = infer_axis_range(img, box)

    out_path = os.path.join(SAVE_DIR,"annotated",img_name)
    annotate(img, box, (x_min,x_max,y_min,y_max), out_path)
    return [img_name, x_min,x_max,y_min,y_max,len(x_vals),len(y_vals)]

def main():
    imgs = [f for f in os.listdir(IMG_DIR) if f.endswith(".png")]
    results = []
    for f in imgs:
        print("📷 处理:", f)
        r = process(f)
        if r: results.append(r)
    df = pd.DataFrame(results, columns=["image","x_min","x_max","y_min","y_max","x_detected","y_detected"])
    df.to_csv(os.path.join(SAVE_DIR,"axis_ranges_v3.csv"), index=False, encoding='utf-8-sig')
    print("\n🎯 完成！结果已保存至:", SAVE_DIR)

if __name__ == "__main__":
    main()
