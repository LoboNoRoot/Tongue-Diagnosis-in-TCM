# =============================================================================
# visualize.py — 数据加载与标注可视化
# 功能：读取 images + labels（或 labels16），在图片上绘制边界框和类别名，
#       检查标注是否正确

# =============================================================================

import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ── 直接复用 tongue_dataset.py 中已维护好的类别名映射 ─────────────────────────
# 后续只要 tongue_dataset.py 的 CLASS_CN_NAMES 有改动，这里自动跟随
from tongue_dataset import CLASS_CN_NAMES

# ── 可视化参数（其余训练/推理参数仍在 config.py）────────────────────────────────
from config import TRAIN_DIR, VAL_DIR, TEST_DIR, VIS_CONFIG

matplotlib.rcParams["font.family"] = "SimHei"    # Windows 中文字体
matplotlib.rcParams["axes.unicode_minus"] = False


# ─────────────────────────────────────────────────────────────────────────────
# 全局开关：选择使用哪套标签目录
# "labels"   → 原始 21 类（class 0-20，含健康舌和稀有凸类）
# "labels16" → 重映射后 16 类（剔除了健康舌和4个稀有凸类，需先运行 prepare_labels.py）
# ─────────────────────────────────────────────────────────────────────────────
LABEL_FOLDER = "labels16"   # ← 按需改为 "labels" 或 "labels16"


# ─────────────────────────────────────────────────────────────────────────────
# 16 类重映射后的名称（与 prepare_labels.py 的 OLD_TO_NEW 严格对应）
# key = 新 id (0-15), value = 中文名
# ─────────────────────────────────────────────────────────────────────────────
CLASS_CN_NAMES_16 = {
    0:  "剥苔舌",    # 原 id 1
    1:  "红舌",      # 原 id 2
    2:  "紫舌",      # 原 id 3
    3:  "胖大舌",    # 原 id 4
    4:  "瘦舌",      # 原 id 5
    5:  "红点舌",    # 原 id 6
    6:  "裂纹舌",    # 原 id 7
    7:  "齿痕舌",    # 原 id 8
    8:  "白苔",      # 原 id 9
    9:  "黄苔",      # 原 id 10
    10: "黑苔",      # 原 id 11
    11: "滑苔",      # 原 id 12
    12: "肾区凹",    # 原 id 13
    13: "肝胆凹",    # 原 id 15
    14: "脾胃凹",    # 原 id 17
    15: "心肺凹",    # 原 id 19
    16: "其它",      # 与 config.CLASS_NAMES / remap_labels_other.py 一致
}

# 根据全局开关选择实际使用的映射，后续代码统一用 ACTIVE_CLASS_MAP
ACTIVE_CLASS_MAP: dict = (
    CLASS_CN_NAMES_16 if LABEL_FOLDER == "labels16" else CLASS_CN_NAMES
)


# ─────────────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────────────

def scan_and_complete_class_map(labels_dir: Path) -> dict:
    """
    扫描 labels 目录，找出所有实际出现的 class_id。
    以 ACTIVE_CLASS_MAP 为基础，对未知 id 自动补全为 "class_N"，
    并打印警告（方便排查标签文件是否有误）。

    Args:
        labels_dir: labels 或 labels16 文件夹路径

    Returns:
        完整的 {class_id: 中文名} 字典
    """
    found_ids: set = set()
    for txt in labels_dir.glob("*.txt"):
        for line in txt.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    found_ids.add(int(line.split()[0]))
                except ValueError:
                    pass  # 跳过格式异常行

    merged = dict(ACTIVE_CLASS_MAP)
    for cid in found_ids:
        if cid not in merged:
            merged[cid] = f"class_{cid}"
            print(f"[WARN] 发现未定义的 class_id={cid}，已自动补全 —— "
                  f"请检查 {'CLASS_CN_NAMES_16' if LABEL_FOLDER == 'labels16' else 'CLASS_CN_NAMES'}")
    return merged


def get_color(class_id: int) -> tuple:
    """
    根据 class_id 生成稳定的 BGR 颜色（相同 id 颜色永远一致）。
    使用固定种子，每次运行结果相同。
    """
    rng = random.Random(class_id * 17 + 42)
    return (rng.randint(50, 255), rng.randint(50, 255), rng.randint(50, 255))


def yolo_to_pixel(
    x_c: float, y_c: float, w: float, h: float,
    img_w: int, img_h: int,
) -> tuple:
    """
    YOLO 归一化坐标 → 像素坐标，结果已 clamp 到图像边界内。
    """
    x1 = int((x_c - w / 2) * img_w)
    y1 = int((y_c - h / 2) * img_h)
    x2 = int((x_c + w / 2) * img_w)
    y2 = int((y_c + h / 2) * img_h)
    return max(0, x1), max(0, y1), min(img_w - 1, x2), min(img_h - 1, y2)


def draw_annotations(img_bgr, label_path, class_map, cfg):
    # 每次进入函数都深拷贝一份原图，防止在旧图上重复绘图导致重叠
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    
    if not label_path.exists():
        return canvas

    lines = label_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        parts = line.strip().split()
        # 跳过格式不正确的行或类别 ID 不在有效集合中的行
        if len(parts) < 5:
            continue
            
        try:
            cls_id = int(parts[0])
        except ValueError:
            continue
            
        # 【核心过滤逻辑】如果 cls_id 不在有效列表中，直接跳过，不绘制
        if cls_id not in valid_class_ids:
            continue 
            
        # 自动获取置信度：如果是 6 列则取第 6 列，否则默认为 1.00 (标注)
        conf = float(parts[5]) if len(parts) >= 6 else 1.00
        
        # 归一化坐标转像素
        x_c, y_c, bw, bh = map(float, parts[1:5])
        x1 = int((x_c - bw/2) * w)
        y1 = int((y_c - bh/2) * h)
        x2 = int((x_c + bw/2) * w)
        y2 = int((y_c + bh/2) * h)
        
        # 获取中文名
        name = class_map.get(cls_id, f"未知_{cls_id}")
        
        # --- 绘图逻辑 ---
        # 1. 画框 (使用稳定的颜色种子)
        # 为了颜色稳定，这里简单用 cls_id 取模
        color = get_color(cls_id) 
        
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, cfg["box_thickness"])
        
        # 2. 中文标签 (使用 PIL 处理防止中文乱码)
        canvas_pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(canvas_pil)
            
        # 显示格式：类别名 + 小数
        display_text = f"{name} {conf:.2f}"
        
        # 画文字背景（增强可读性）
        # 注意：textbbox 的用法在不同 PIL 版本可能略有不同，这里使用较通用的
        bbox = draw.textbbox((x1, y1 - 10), display_text) # 获取文字包围盒
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.rectangle([x1, y1 - th - 2, x1 + tw + 4, y1], fill=color)
        draw.text((x1 + 2, y1 - th - 2), display_text, font=font, fill=(255, 255, 255))
        
        canvas = cv2.cvtColor(np.array(canvas_pil), cv2.COLOR_RGB2BGR)
        
    return canvas


# ─────────────────────────────────────────────────────────────────────────────
# 统计信息
# ─────────────────────────────────────────────────────────────────────────────

def print_dataset_stats(label_folder: str = LABEL_FOLDER) -> None:
    """
    打印各 split 的图片数、总标注框数、逐类别框数分布（含简易柱状图）。

    Args:
        label_folder: "labels" 或 "labels16"
    """
    active_map = CLASS_CN_NAMES_16 if label_folder == "labels16" else CLASS_CN_NAMES

    print("=" * 62)
    print(f"数据集统计  【标签目录：{label_folder}】")
    print("=" * 62)

    for split_name, split_dir in [
        ("train", TRAIN_DIR), ("val", VAL_DIR), ("test", TEST_DIR)
    ]:
        images_dir = split_dir / "images"
        labels_dir = split_dir / label_folder

        if not images_dir.exists():
            print(f"[SKIP] {split_name}: images 目录不存在")
            continue
        if not labels_dir.exists():
            print(f"[SKIP] {split_name}: {label_folder}/ 不存在 "
                  f"→ 请先运行 prepare_labels.py")
            continue

        img_count = (
            len(list(images_dir.glob("*.jpg"))) +
            len(list(images_dir.glob("*.png")))
        )
        class_counter: dict = {}
        total_boxes = 0
        empty_imgs  = 0

        for txt in labels_dir.glob("*.txt"):
            lines = [
                l for l in txt.read_text(encoding="utf-8").splitlines()
                if len(l.strip().split()) >= 5
            ]
            if not lines:
                empty_imgs += 1
            for line in lines:
                cid = int(line.strip().split()[0])
                class_counter[cid] = class_counter.get(cid, 0) + 1
                total_boxes += 1
        print(f"\n[{split_name}]"
        print(f"  图片总数：{img_count}  |  空注图：{empty_imgs}")
        print(f"  总标注框：{total_boxes}"
        print("  类别分布（框数）：")
        for cid in sorted(class_counter.keys()):
            name = active_map.get(cid, f"class_{cid}")
            bar  = "█" * min(class_counter[cid] // 5, 30)   # 每5框一格，最长30格
            print(f"    [{cid:>2d}] {name:<8s}  {class_counter[cid]:>4d}  {bar}")

    print("=" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# 主可视化函数
# ─────────────────────────────────────────────────────────────────────────────

def visualize_split(
    split_dir: Path,
    label_folder: str = LABEL_FOLDER,
    n: int = VIS_CONFIG["max_show"],  # 展示数量在 config.py 的 VIS_CONFIG 中调整
    seed: int = 42,
    filter_class: int = None,  # 只展示含某 class_id 的图片，None=不过滤
) -> None:
    """
    随机抽取 n 张图片，绘制标注后以 matplotlib 网格展示。

    Args:
        split_dir:    train / val / test 目录（来自 config.py）
        label_folder: "labels" 或 "labels16"
        n:            展示数量（默认值来自 config.py VIS_CONFIG["max_show"]）
        seed:         随机种子，固定则每次展示相同的图
        filter_class: 若指定 class_id，仅展示含该类别的图片，便于针对性检查标注
    """
    images_dir = split_dir / "images"
    labels_dir = split_dir / label_folder

    if not images_dir.exists():
        print(f"[ERROR] 图像目录不存在：{images_dir}")
        return
    if not labels_dir.exists():
        print(f"[ERROR] {label_folder}/ 不存在：{labels_dir}")
        print("  → 请先运行 prepare_labels.py 生成 labels16/")
        return

    # 扫描并补全类别映射
    class_map = scan_and_complete_class_map(labels_dir)

    # 收集所有图片路径
    img_paths = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    if not img_paths:
        print(f"[ERROR] 未找到图片：{images_dir}")
        return

    # ── 按 class 过滤（可选）────────────────────────────────────────────────
    if filter_class is not None:
        filtered = []
        for p in img_paths:
            txt = labels_dir / (p.stem + ".txt")
            if txt.exists():
                ids = {
                    int(l.split()[0])
                    for l in txt.read_text(encoding="utf-8").splitlines()
                    if len(l.strip().split()) >= 5
                }
                if filter_class in ids:
                    filtered.append(p)
        img_paths = filtered
        if not img_paths:
            print(f"[WARN] 未找到含 class_id={filter_class} "
                  f"({ACTIVE_CLASS_MAP.get(filter_class, '?')}) 的图片")
            return
        print(f"[INFO] 含 class_id={filter_class} 的图片：{len(img_paths)} 张")

    # 随机采样
    random.seed(seed)
    sample = random.sample(img_paths, min(n, len(img_paths)))

    # ── 绘图网格 ─────────────────────────────────────────────────────────────
    cols = min(3, len(sample))
    rows = (len(sample) + cols - 1) // cols
    # 关键修改：设置画布大小时，明确指定不重叠
    fig, axes = plt.subplots(rows, cols, figsize=(15, 10), clear=True) # 增加 clear=True
    axes_flat = axes.flatten()
    mode_str = "16类（labels16）" if label_folder == "labels16" else "21类（labels）"
    title = (
        f"数据标注可视化 — {split_dir.name} / {mode_str}\n"
        f"共 {len(img_paths)} 张，随机展示 {len(sample)} 张"
    )
    if filter_class is not None:
        title += f"  [仅 class {filter_class}: {ACTIVE_CLASS_MAP.get(filter_class, '?')}]"
    fig.suptitle(title, fontsize=13, y=1.01)

    for ax in axes_flat:
        ax.cla()
    axes_flat = np.array(axes).flatten() if len(sample) > 1 else [axes]

    for ax, img_path in zip(axes_flat, sample):
        # 修改点：改用支持中文的读取方式
        img_bgr = cv_imread_chinese(img_path) 
        if img_bgr is None:
            ax.set_title("读取失败"); ax.axis("off")
            continue

        label_path = labels_dir / (img_path.stem + ".txt")
        annotated  = draw_annotations(img_bgr, label_path, class_map, VIS_CONFIG)
        ax.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        ax.set_title(img_path.name, fontsize=8)
        ax.axis("off")

    for ax in axes_flat[len(sample):]:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
    print(f"[INFO] 可视化完成，展示 {len(sample)} 张，标签目录：{label_folder}")
    plt.close(fig) # 显式关闭，防止内存中多张图堆叠

# 在这里请加入你的入口  ↓ (●ˇ∀ˇ●)