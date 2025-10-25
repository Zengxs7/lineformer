import os
import csv
import numpy as np
from mmdet.apis import init_detector, inference_detector

# === 1. 路径配置 ===
config_file = r'D:\ZXS\LineFormer\lineformer_swin_t_config.py'
checkpoint_file = r'D:\ZXS\LineFormer\work_dirs\lineformer_swin_t_config\iter_100000.pth'
img_dir = r'D:\ZXS\LineFormer\test'
out_csv = r'D:\ZXS\LineFormer\results_test_points.csv'

# === 2. 初始化模型 ===
model = init_detector(config_file, checkpoint_file, device='cuda:0')

# === 3. 推理并提取坐标 ===
results = []

for img_name in os.listdir(img_dir):
    if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    img_path = os.path.join(img_dir, img_name)
    result = inference_detector(model, img_path)

    # 兼容 tuple 输出
    if isinstance(result, tuple):
        bbox_results, segm_results = result
        segms = []
        scores = []
        for cls_idx, (bboxes, segms_per_cls) in enumerate(zip(bbox_results, segm_results)):
            for bbox, seg in zip(bboxes, segms_per_cls):
                score = bbox[-1]
                if score > 0.3:
                    segms.append(seg)
                    scores.append(score)

        if len(segms) == 0:
            print(f"⚠️ 没有检测到曲线: {img_name}")
            continue

        best_idx = int(np.argmax(scores))
        mask = segms[best_idx].astype(np.uint8)
    else:
        # 兼容新版结构化输出
        mask = result.pred_masks[np.argmax(result.pred_scores)].cpu().numpy()

    # 提取 mask 中的像素点坐标
    ys, xs = np.where(mask > 0)
    for x, y in zip(xs, ys):
        results.append([img_name, int(x), int(y)])

    print(f"✅ {img_name} 提取点数: {len(xs)}")

# === 4. 保存结果 ===
with open(out_csv, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['image_name', 'x', 'y'])
    writer.writerows(results)

print(f"\n🎯 提取完成，共保存 {len(results)} 个点 -> {out_csv}")
