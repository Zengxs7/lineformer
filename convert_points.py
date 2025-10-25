import pandas as pd

# 输入像素坐标 CSV
input_csv = "20250926170215_points.csv"
output_csv = "converted_points.csv"

# 坐标映射参数
x_pixel_min, x_pixel_max = 74, 603
x_real_min, x_real_max = 3800, 300

y_pixel_min, y_pixel_max = 492, 10
y_real_min, y_real_max = 0, 120

# 读取数据
df = pd.read_csv(input_csv)

# 计算缩放比例
x_scale = (x_real_max - x_real_min) / (x_pixel_max - x_pixel_min)
y_scale = (y_real_max - y_real_min) / (y_pixel_max - y_pixel_min)

# 转换公式
df["x_real"] = x_real_min + (df["x"] - x_pixel_min) * x_scale
df["y_real"] = y_real_min + (y_pixel_min - df["y"]) * y_scale

# 保存结果
df.to_csv(output_csv, index=False)
print(f"[INFO] 已保存转换后的真实坐标: {output_csv}")
