import cv2
import infer
import line_utils
import csv

# 输入图像路径
IMG_PATH = "demo/PMC5959982___3_HTML.jpg"
# 模型配置和权重
CONFIG = "lineformer_swin_t_config.py"
CKPT = "iter_3000.pth"
DEVICE = "cpu"   # 如果有GPU，可以改成 "cuda"

# 读取图像
img = cv2.imread(IMG_PATH)

# 加载模型
infer.load_model(CONFIG, CKPT, DEVICE)

# 提取数据系列（每条曲线都是一组点）
line_dataseries = infer.get_dataseries(img, to_clean=False)

# -------------------------------
# 保存提取的坐标点到 CSV（保持像素坐标）
# -------------------------------
csv_path = "demo/extracted_points.csv"
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["line_id", "x", "y"])  # 表头
    for i, line in enumerate(line_dataseries):
        for (x, y) in line:
            writer.writerow([i, x, y])  # 不做 float 转换

print(f"[INFO] 提取的坐标点已保存到: {csv_path}")

# -------------------------------
# 可视化结果并保存图片
# -------------------------------
img_vis = line_utils.draw_lines(img, line_utils.points_to_array(line_dataseries))
cv2.imwrite("demo/sample_result.png", img_vis)
print("[INFO] 检测结果图已保存到: demo/sample_result.png")
