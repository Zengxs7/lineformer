import pandas as pd
import matplotlib.pyplot as plt
import os

# === 1. 读取 CSV 文件 ===
csv_path = r"D:\ZXS\LineFormer\all_results_points.csv"
save_dir = r"D:\ZXS\LineFormer\visual_results"

os.makedirs(save_dir, exist_ok=True)
df = pd.read_csv(csv_path)

# === 2. 按图像名分组绘图 ===
for img_name, group in df.groupby("image_name"):
    x = group["wavelength"].values
    y = group["intensity"].values

    plt.figure(figsize=(8, 5))
    plt.plot(x, y, color='red', linewidth=2, label="Detected Line")
    plt.gca().invert_yaxis()  # 注意：如果你的图像原点在左上角，就加这一句
    plt.title(f"Extracted Line - {img_name}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    save_path = os.path.join(save_dir, f"{os.path.splitext(img_name)[0]}_vis.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

print(f"✅ 可视化完成！结果已保存到：{save_dir}")
