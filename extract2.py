# -*- coding: utf-8 -*-
"""
extract_to_physical.py
从模型预测的 mask 中提取单像素曲线点，并把像素坐标映射为 CSV 里的物理坐标 (wavelength, intensity)。

使用：
    conda activate lineformer
    cd D:\ZXS\LineFormer
    python extract_to_physical.py

输出：
 - D:\ZXS\LineFormer\results_points_per_image\{image_name}.csv
 - D:\ZXS\LineFormer\all_results_points.csv
"""
import os
import csv
import numpy as np
import pandas as pd
from mmdet.apis import init_detector, inference_detector
from skimage.morphology import skeletonize
from skimage import img_as_ubyte
from skimage.measure import label
from PIL import Image

# -------- 配置区（根据实际修改） --------
CONFIG = r'D:\ZXS\LineFormer\lineformer_swin_t_config.py'
CHECKPOINT = r'D:\ZXS\LineFormer\work_dirs\lineformer_swin_t_config\iter_100000.pth'
IMG_DIR = r'D:\ZXS\LineFormer\test'
OUT_DIR = r'D:\ZXS\LineFormer\results_points_per_image'
OUT_ALL = r'D:\ZXS\LineFormer\all_results_points.csv'
CSV_SEARCH_PATHS = [
    r'D:\ZXS\dataset\train\csvs',
    r'D:\ZXS\dataset\val\csvs',
    r'D:\ZXS\dataset\csvs',
    r'D:\ZXS\LineFormer\csvs',
    r'D:\ZXS\LineFormer'
]
# 置信度阈值（用 model detection bbox score 过滤）
SCORE_THR = 0.3
# -----------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

print("加载模型：", CONFIG, CHECKPOINT)
model = init_detector(CONFIG, CHECKPOINT, device='cuda:0')
print("模型加载完成。")

all_rows = []

def find_corresponding_csv(img_name):
    """尝试根据图片名找到同名 csv（或多种常见变体）"""
    base = img_name
    if base.endswith(".png"):
        base_no_ext = base[:-4]
    elif base.endswith(".jpg") or base.endswith(".jpeg"):
        base_no_ext = os.path.splitext(base)[0]
    else:
        base_no_ext = os.path.splitext(base)[0]

    # 常见替换： _clean.png -> .csv
    candidates = [
        os.path.join(os.path.dirname(IMG_DIR), 'csvs', base_no_ext + '.csv'),
        os.path.join(os.path.dirname(IMG_DIR), base_no_ext + '.csv'),
        os.path.join(os.path.dirname(IMG_DIR), base_no_ext.replace('_clean','') + '.csv'),
        os.path.join(os.path.dirname(IMG_DIR), base_no_ext.replace('_clean','') + '_clean.csv'),
        os.path.join(os.path.dirname(IMG_DIR), base_no_ext.replace('_clean','') + '.CSV'),
    ]
    # add search paths
    for sp in CSV_SEARCH_PATHS:
        candidates.append(os.path.join(sp, base_no_ext + '.csv'))
        candidates.append(os.path.join(sp, base_no_ext.replace('_clean','') + '.csv'))

    for c in candidates:
        if os.path.exists(c):
            return c
    return None

def map_pixel_to_physical(px, py, img_w, img_h, csv_df):
    """
    将像素坐标 (px,py) 映射为 (wavelength, intensity)
    假设绘图时 x 对应 wavelength 的线性映射，y 对应 intensity 的线性映射（并且图像 y 是从上到下）
    csv_df: DataFrame with columns like ['wavelength','intensity'] or first two columns
    """
    # 取 csv 中的 x,y 范围（实际数据范围）
    # 尝试列名匹配
    cols = [c.lower() for c in csv_df.columns]
    if 'wavelength' in cols:
        x_col = csv_df.columns[cols.index('wavelength')]
    else:
        x_col = csv_df.columns[0]
    if 'intensity' in cols or 'absorbance' in cols or 'value' in cols:
        if 'intensity' in cols:
            y_col = csv_df.columns[cols.index('intensity')]
        elif 'absorbance' in cols:
            y_col = csv_df.columns[cols.index('absorbance')]
        else:
            y_col = csv_df.columns[1]
    else:
        y_col = csv_df.columns[1]

    x_vals = csv_df[x_col].to_numpy(dtype=float)
    y_vals = csv_df[y_col].to_numpy(dtype=float)

    x_min, x_max = np.min(x_vals), np.max(x_vals)
    y_min, y_max = np.min(y_vals), np.max(y_vals)

    # 像素系到数据系的线性映射
    # 像素 x: 0 -> img_w-1  映射到 x_min -> x_max
    wav = x_min + (px / (img_w - 1.0)) * (x_max - x_min)
    # 像素 y (图像坐标从上到下)，通常 y=0(top) 对应数据中的 y_max（图上高值向上）
    intensity = y_max - (py / (img_h - 1.0)) * (y_max - y_min)
    return float(wav), float(intensity)

def extract_mask_from_result(result, score_thr=SCORE_THR):
    """
    兼容多种 mmdet 返回格式，返回 list of masks (H,W) 和 scores
    masks can be numpy boolean arrays or polygon objects (we handle masks per common case)
    """
    masks_list = []
    scores_list = []

    # 如果是新版 Result object （带 .pred_masks / pred_scores）
    if hasattr(result, 'pred_masks') and hasattr(result, 'pred_scores'):
        pred_masks = result.pred_masks  # Tensor or np
        pred_scores = result.pred_scores
        # convert
        try:
            masks_np = pred_masks.cpu().numpy()
            scores_np = pred_scores.cpu().numpy()
        except Exception:
            masks_np = np.array(pred_masks)
            scores_np = np.array(pred_scores)
        for m, s in zip(masks_np, scores_np):
            if s >= score_thr:
                masks_list.append(m.astype(np.uint8))
                scores_list.append(float(s))
        return masks_list, scores_list

    # 如果返回 tuple (bbox_results, segm_results)
    if isinstance(result, tuple) or isinstance(result, list):
        if len(result) == 2:
            bbox_results, segm_results = result
            # segm_results: list per class, each is list of masks (either RLE or HxW bool arrays)
            for cls_idx, (bboxes, segms_per_cls) in enumerate(zip(bbox_results, segm_results)):
                for bbox, seg in zip(bboxes, segms_per_cls):
                    score = float(bbox[-1])
                    if score < score_thr:
                        continue
                    # seg could be either a binary mask (H,W) numpy array OR polygons (list)
                    if isinstance(seg, np.ndarray):
                        masks_list.append(seg.astype(np.uint8))
                        scores_list.append(score)
                    else:
                        # seg might be a polygon or mask encoded; try to convert via model.show_result normally, but here we skip if unknown
                        try:
                            # some versions return mask as bitmap in PIL image? try to coerce
                            seg_arr = np.array(seg, dtype=np.uint8)
                            masks_list.append(seg_arr)
                            scores_list.append(score)
                        except Exception:
                            pass
            return masks_list, scores_list

    # 其他未知格式
    return masks_list, scores_list

# 主流程
for img_name in sorted(os.listdir(IMG_DIR)):
    if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue
    img_path = os.path.join(IMG_DIR, img_name)
    print("Processing:", img_name)

    try:
        result = inference_detector(model, img_path)
    except Exception as e:
        print("推理失败:", e)
        continue

    masks, scores = extract_mask_from_result(result, score_thr=SCORE_THR)
    if len(masks) == 0:
        print("  -> 没有满足置信度的 mask")
        continue

    # 取置信度最高的 mask
    best_idx = int(np.argmax(scores))
    mask = masks[best_idx]
    # 如果 mask 是 polygon list 的形式（如 COCO polygons），尝试 rasterize? 这里先确保是 HxW array
    if mask.ndim != 2:
        # try squeeze or convert
        try:
            mask = np.squeeze(mask)
        except Exception:
            print("  -> mask 形状异常，跳过")
            continue

    # 确保是二值 0/1
    mask_bin = (mask > 0).astype(np.uint8)

    # 如果 mask 大面（填充），先做连通组件，保留最大连通域
    labeled = label(mask_bin)
    if labeled.max() > 1:
        # 选择像素最多的连通域
        counts = [(labeled == i).sum() for i in range(1, labeled.max()+1)]
        best_label = np.argmax(counts) + 1
        mask_bin = (labeled == best_label).astype(np.uint8)

    # 细化为单像素骨架（skeleton），先转 bool
    skeleton = skeletonize(mask_bin > 0)
    sk = skeleton.astype(np.uint8)

    # 读取图像尺寸（若 mask 与原图尺寸不同，可从图像读）
    with Image.open(img_path) as im:
        img_w, img_h = im.size

    # 尝试找到对应 CSV
    csv_path = find_corresponding_csv(img_name)
    csv_df = None
    if csv_path:
        try:
            csv_df = pd.read_csv(csv_path)
            print("  找到对应 CSV:", csv_path)
        except Exception as e:
            print("  找 CSV 失败:", e)
            csv_df = None
    else:
        print("  未找到对应 CSV（将只输出像素坐标），建议把 CSV 放在 csvs/ 或与图片同名。")

    # 提取 skeleton 上的点
    ys, xs = np.where(sk > 0)
    npoints = len(xs)
    if npoints == 0:
        print("  skeleton 上无点，尝试从 mask 边界提取...")
        # fallback: use mask edge
        from skimage import filters
        edges = mask_bin - img_as_ubyte(np.logical_and(mask_bin, np.roll(mask_bin,1,axis=0)))
        ys, xs = np.where(mask_bin > 0)
        npoints = len(xs)
        if npoints == 0:
            print("  仍无点，跳过该图")
            continue

    # 对点按 x 从小到大排序（方便后续绘图 / 导出）
    order = np.argsort(xs)
    xs_sorted = xs[order]
    ys_sorted = ys[order]

    # 保存每个点（像素 + 如果有 CSV 则映射为物理坐标）
    out_rows = []
    for px, py in zip(xs_sorted, ys_sorted):
        if csv_df is not None:
            wav, inten = map_pixel_to_physical(px, py, img_w, img_h, csv_df)
        else:
            wav, inten = np.nan, np.nan
        out_rows.append([img_name, int(px), int(py), wav, inten])
        all_rows.append([img_name, int(px), int(py), wav, inten])

    # 保存该图专用 CSV
    out_file = os.path.join(OUT_DIR, img_name + '.csv')
    with open(out_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['image_name', 'pixel_x', 'pixel_y', 'wavelength', 'intensity'])
        writer.writerows(out_rows)

    print(f"  -> 保存 {npoints} 点到 {out_file}")

# 保存合并 CSV
with open(OUT_ALL, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['image_name', 'pixel_x', 'pixel_y', 'wavelength', 'intensity'])
    writer.writerows(all_rows)

print("全部完成：", OUT_ALL)
