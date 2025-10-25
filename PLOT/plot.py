import pandas as pd
import matplotlib.pyplot as plt
import os

csv_dir = "D:/ZXS/csv"
img_dir = "D:/ZXS/images"
os.makedirs(img_dir, exist_ok=True)

for fname in os.listdir(csv_dir):
    if fname.endswith(".csv"):
        df = pd.read_csv(os.path.join(csv_dir, fname))
        plt.figure(figsize=(6, 6))
        plt.plot(df["wavelength"], df["intensity"], linewidth=2, color="black")
        plt.axis("off")  # 去掉坐标轴
        plt.savefig(os.path.join(img_dir, fname.replace(".csv", ".png")), dpi=150, bbox_inches="tight", pad_inches=0)
        plt.close()
