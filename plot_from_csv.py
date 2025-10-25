import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_single_line(csv_path, output_path=None):
    """
    从 CSV 文件绘制单条折线图

    参数:
    - csv_path: 输入的 CSV 文件路径
    - output_path: 保存输出图片的路径 (默认不保存，只显示)
    """
    # 读取 CSV
    df = pd.read_csv(csv_path)

    # 检查是否有 wavelength 和 intensity 列
    if not {"wavelength", "intensity"}.issubset(df.columns):
        raise ValueError("CSV 必须包含 'wavelength' 和 'intensity' 两列！")

    # 提取数据
    x = df["wavelength"]
    y = df["intensity"]

    # 绘制折线图
    plt.figure(figsize=(8, 5))
    plt.plot(x, y, marker="o", markersize=3, linewidth=1, color="blue", label=os.path.basename(csv_path))

    plt.xlabel("Wavelength")
    plt.ylabel("Intensity")
    plt.title("Spectrum Line Plot")
    plt.legend()
    plt.grid(True)

    # 保存或显示
    if output_path:
        plt.savefig(output_path, dpi=300)
        print(f"[INFO] 已保存折线图到 {output_path}")
    else:
        plt.show()


if __name__ == "__main__":
    # 修改这里的路径即可绘制其他 CSV
    csv_file = r"D:\ZXS\LineFormer\20250926170215_points.csv"   # 换成你的其他 CSV 文件
    output_file = r"D:\ZXS\LineFormer\20250926170215_points.csv.png"  # 如果不想保存，可以改成 None

    plot_single_line(csv_file, output_file)
