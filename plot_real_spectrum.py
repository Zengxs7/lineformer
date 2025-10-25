import pandas as pd
import matplotlib.pyplot as plt

# 读取转换后的 CSV
csv_path = "converted_points.csv"
df = pd.read_csv(csv_path)

# 绘制谱图
plt.figure(figsize=(8, 5))
plt.plot(df["x_real"], df["y_real"], color="blue", linewidth=1)

# 设置坐标轴
plt.xlabel("Wavenumber (cm⁻¹)")
plt.ylabel("Absorbance (a.u.)")
plt.title("Spectrum (Converted from Pixels)")

# 如果需要横坐标反向（常见于红外光谱从大到小）
plt.gca().invert_xaxis()

# 保存和显示
plt.savefig("spectrum_converted.png", dpi=300, bbox_inches="tight")
plt.show()
