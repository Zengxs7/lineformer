import cv2
import infer
import line_utils
import csv
import os
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--img", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print("[DEBUG] args:", args)

    os.makedirs(args.out, exist_ok=True)

    # 读图
    print("[DEBUG] loading image:", args.img)
    img = cv2.imread(args.img)
    print("[DEBUG] img is None?", img is None)
    if img is None:
        raise FileNotFoundError(f"找不到图像 {args.img}")

    # 加载模型
    print("[DEBUG] loading model...")
    infer.load_model(args.config, args.checkpoint, args.device)
    print("[DEBUG] model loaded")

    # 提取折线
    print("[DEBUG] running get_dataseries...")
    line_dataseries = infer.get_dataseries(img, to_clean=False)
    print("[DEBUG] got dataseries, count =", len(line_dataseries))

    # 保存 CSV
    base = os.path.splitext(os.path.basename(args.img))[0]
    csv_path = os.path.join(args.out, f"{base}_points.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["line_id", "x", "y"])
        for i, line in enumerate(line_dataseries):
            for pt in line:
                writer.writerow([i, pt["x"], pt["y"]])
    print("[INFO] 坐标点保存到:", csv_path)

    # 保存可视化
    img_vis = line_utils.draw_lines(img, [ [ (p["x"], p["y"]) for p in line ] for line in line_dataseries ])
    out_img = os.path.join(args.out, f"{base}_result.png")
    cv2.imwrite(out_img, img_vis)
    print("[INFO] 可视化结果保存到:", out_img)

if __name__ == "__main__":
    main()
