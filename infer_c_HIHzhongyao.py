# =============================================================================
# infer.py — 推理 + 中医证候辅助诊断
# 功能：
#   1. 加载训练好的 YOLO 权重，对单张图或目录进行推理
#   2. 根据检测到的特征组合，通过规则引擎推断可能的中医证候
#   3. 在图片上叠加可视化结果，并输出结构化诊断报告
# =============================================================================
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import argparse
import sys
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# 导入集中配置
from config import (
    CLASS_NAMES,
    SYNDROME_RULES,
    INFER_CONFIG,
    VIS_CONFIG,
    TEST_DIR,       # 用于 --source 的默认值
)
# ── HIH 分层后处理（可选模块，导入失败不影响主流程）──────────────────────────
try:
    from hih import apply_hih_to_detections
    from hih_mutex import apply_mutex_filter
    _HIH_OK = True
except ImportError:
    _HIH_OK = False
    logger.warning("hih.py 或 hih_mutex.py 未找到，HIH 后处理已跳过")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# output excel report
try:
    import openpyxl                          # 生成 Excel 用；pip install openpyxl
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    _EXCEL_OK = True
except ImportError:
    _EXCEL_OK = False
    logger.warning("未安装 openpyxl，Excel 报告功能不可用。请执行：pip install openpyxl")

# ─────────────────────────────────────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """单个检测框的信息"""
    class_id:   int
    class_name: str
    conf:       float
    xyxy:       tuple[int, int, int, int]   # (x1, y1, x2, y2) 像素坐标


@dataclass
class SyndromeResult:
    """单条证候推断结果"""
    name:        str
    score:       float           # 匹配得分（0~1）
    hit_classes: list[str]       # 命中的特征类别名
    description: str


@dataclass
class DiagnosisReport:
    """完整诊断报告"""
    image_path:   str
    detections:   list[Detection] = field(default_factory=list)
    syndromes:    list[SyndromeResult] = field(default_factory=list)
    raw_class_ids: set[int] = field(default_factory=set)   # 本图出现的所有 class_id

    def to_dict(self) -> dict:
        """序列化为字典，便于保存为 JSON"""
        return {
            "image_path": self.image_path,
            "detections": [
                {
                    "class_id":   d.class_id,
                    "class_name": d.class_name,
                    "conf":       round(d.conf, 3),
                    "bbox":       list(d.xyxy),
                }
                for d in self.detections
            ],
            "syndromes": [
                {
                    "name":        s.name,
                    "score":       round(s.score, 3),
                    "hit_classes": s.hit_classes,
                    "description": s.description,
                }
                for s in self.syndromes
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# 模块 1：证候推断引擎（纯逻辑，与 YOLO 解耦）
# 可单独替换为机器学习分类器，不影响其他模块
# ─────────────────────────────────────────────────────────────────────────────

class SyndromeEngine:
    """
    基于规则的中医证候推断引擎。
    规则定义在 config.py 的 SYNDROME_RULES 中，可随时增删而不改动此类。

    推断逻辑：
        - 每条规则包含 "required"（必要集合）和 "optional"（加分集合）
        - 若检测到的 class_id 完全包含 required → 规则触发
        - optional 中命中的 id 数量越多，得分越高
        - 得分 = 1.0 (required 全部命中) + 0.2 × (命中 optional 比例)
        - 最终得分归一化到 [0, 1.2]，便于排序
    """

    def __init__(self, rules: list[dict] = SYNDROME_RULES):
        self.rules = rules

    def infer(self, detected_ids: set[int]) -> list[SyndromeResult]:
        results: list[SyndromeResult] = []

        # 【配置】最低必要特征命中比例，低于此比例不显示该证候
        # 例如：规则需要3个特征，min_req_ratio=0.6，则至少要命中2个(2/3>0.6)才会显示
        min_req_ratio = 0.55

        for rule in self.rules:
            required = rule["required"]
            optional = rule.get("optional", set())
            name = rule["name"]
            desc = rule["description"]

            # 1. 计算命中的必要特征
            hit_required = required & detected_ids
            req_ratio = len(hit_required) / len(required)

            # 2. 只有当命中比例达到阈值时，才认为是有效匹配
            if req_ratio < min_req_ratio:
                continue

            # 3. 计算得分
            opt_hit = optional & detected_ids
            opt_ratio = len(opt_hit) / len(optional) if optional else 0.0

            score = req_ratio + 0.2 * opt_ratio

            # 4. 命中的特征名称（用于报告）
            all_hit_ids = hit_required | opt_hit
            hit_names = [CLASS_NAMES.get(i, f"class_{i}") for i in sorted(all_hit_ids)]

            results.append(SyndromeResult(
                name=name,
                score=score,
                hit_classes=hit_names,
                description=desc,
            ))

        results.sort(key=lambda x: x.score, reverse=True)
        return results


# ─────────────────────────────────────────────────────────────────────────────
# 模块 2：YOLO 推理器
# ─────────────────────────────────────────────────────────────────────────────

class TongueDetector:
    """
    封装 Ultralytics YOLO 推理，对外提供 detect() 接口。
    若未来替换为其他检测框架，只需修改此类即可。
    """

    def __init__(
        self,
        weights: str = INFER_CONFIG["weights"],
        conf:    float = INFER_CONFIG["conf"],
        iou:     float = INFER_CONFIG["iou"],
        imgsz:   int   = INFER_CONFIG["imgsz"],
        device:  str   = INFER_CONFIG["device"],
    ):
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.error("未安装 ultralytics，请执行：pip install ultralytics")
            sys.exit(1)

        if not Path(weights).exists():
            logger.error(f"权重文件不存在：{weights}")
            logger.error("请先运行 train.py 完成训练，或修改 config.py 中的 INFER_CONFIG['weights']")
            sys.exit(1)

        logger.info(f"加载权重：{weights}")
        self.model  = YOLO(weights)
        self.conf   = conf
        self.iou    = iou
        self.imgsz  = imgsz
        self.device = device

    def detect(self, img_bgr: np.ndarray) -> list[Detection]:
        """
        对单张 BGR 图像进行检测。

        Args:
            img_bgr: OpenCV 读入的 BGR numpy 数组

        Returns:
            Detection 列表
        """
        results = self.model.predict(
            source=img_bgr,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                cid  = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append(Detection(
                    class_id   = cid,
                    class_name = CLASS_NAMES.get(cid, f"class_{cid}"),
                    conf       = conf,
                    xyxy       = (x1, y1, x2, y2),
                ))
        return detections


# ─────────────────────────────────────────────────────────────────────────────
# 模块 3：结果可视化
# ─────────────────────────────────────────────────────────────────────────────

def get_color(class_id: int) -> tuple[int, int, int]:
    """根据 class_id 生成稳定的 BGR 颜色"""
    import random
    rng = random.Random(class_id * 17 + 42)
    return (rng.randint(50, 255), rng.randint(50, 255), rng.randint(50, 255))


def draw_detections(img_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """在图像上绘制所有检测框和标签 (支持中文和置信度)"""
    # 1. 初始化结果图
    result = img_bgr.copy()
    h, w = result.shape[:2]
    
    # 2. 将 OpenCV 的 BGR 图片转为 PIL 图片，准备画中文
    # 注意：这里要转 result，因为我们要在它的拷贝上画
    img_pil = Image.fromarray(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # 加载中文字体
    try:
        font = ImageFont.truetype("simhei.ttf", 20)
    except:
        font = ImageFont.load_default()

    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        # 获取颜色 (注意：get_color 通常返回 BGR)
        color_bgr = get_color(det.class_id)
        # PIL 使用 RGB，所以要翻转颜色
        color_rgb = tuple(color_bgr[::-1])

        # A. 在 PIL 图上画标签文字和背景块
        label = f"{det.class_name} {det.conf:.2f}"
        
        # 计算文字位置（防止超出图片顶部）
        text_y = max(y1 - 25, 0)
        text_bbox = draw.textbbox((x1, text_y), label, font=font)
        
        # 画文字背景（用对应的类别颜色）
        draw.rectangle(text_bbox, fill=color_rgb)
        # 画白色的文字
        draw.text((x1, text_y), label, font=font, fill=(255, 255, 255))

    # 3. 将画好文字的 PIL 转回 OpenCV 格式，以便继续用 cv2 画框
    result = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    # 4. 最后用 cv2 画矩形框（cv2 画矩形比较高效且支持线宽）
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        color_bgr = get_color(det.class_id)
        cv2.rectangle(result, (x1, y1), (x2, y2), color_bgr, VIS_CONFIG["box_thickness"])

    return result



def draw_syndrome_panel(
    img_bgr: np.ndarray,
    syndromes: list[SyndromeResult],
    max_show: int = 5,            # 最多展示几条证候【调参】
) -> np.ndarray:
    """
    在图像右侧拼接一个"证候诊断面板"（全程使用 PIL 渲染，支持中文）。
    若无证候命中，显示"未匹配到已知证候"。

    Args:
        img_bgr:   已绘制检测框的图像（BGR）
        syndromes: 排序后的证候列表
        max_show:  面板最多显示几条

    Returns:
        左右拼接后的图像（BGR）
    """
    h, w = img_bgr.shape[:2]
    panel_w = 宽度                            # 面板宽度（像素）

    # ── 用 PIL 创建面板（RGB 模式）───────────────────────────────────────────
    panel_pil = Image.new("RGB", (panel_w, h), color=(30, 30, 30))
    draw      = ImageDraw.Draw(panel_pil)



    # ── 标题行 ───────────────────────────────────────────────────────────────
    draw.text((10, 8), "中医证候辅助诊断", font=font_title, fill=(200, 200, 200))
    draw.line([(10, 32), (panel_w - 10, 32)], fill=(100, 100, 100), width=1)

    if not syndromes:
        draw.text((10, 50), "未匹配到已知证候规则", font=font_name, fill=(150, 150, 150))
        # 转回 BGR 拼接
        panel_bgr = cv2.cvtColor(np.array(panel_pil), cv2.COLOR_RGB2BGR)
        return np.hstack([img_bgr, panel_bgr])

    # ── 证候列表 ─────────────────────────────────────────────────────────────
    y       = 42          # 当前绘制 y 坐标
    line_h  = 高度          # 行高（像素）

    for i, syn in enumerate(syndromes[:max_show]):

        # 颜色：第一名绿色，其余蓝色（RGB格式）
        name_color  = (80, 220, 120) if i == 0 else (80, 180, 220)
        score_color = (220, 220, 100)
        hit_color   = (180, 180, 80)

        # 证候名 + 排名
        draw.text((10, y), f"{i+1}. {syn.name}", font=font_name, fill=name_color)
        y += line_h

        # 得分进度条
        bar_max   = panel_w - 70          # 进度条最大长度
        bar_len   = int((syn.score / 值) * bar_max)
        bar_color = (0, 180, 90) if i == 0 else (0, 130, 180)
        draw.rectangle([(10, y), (10 + bar_len, y + 10)], fill=bar_color)
        draw.text((bar_len + 14, y - 1), f"{syn.score:.2f}", font=font_score, fill=(200, 200, 200))
        y += line_h - 4

        # 命中特征（超长时截断）
        hit_str = " ".join(syn.hit_classes)
        if len(hit_str) > :             # 截断长度
            hit_str = hit_str[:] + "…"
        draw.text((, y), f"[{hit_str}]", font=font_hit, fill=hit_color)
        y += line_h

        # 分隔线
        draw.line([(10, y + 2), (panel_w - 10, y + 2)], fill=(60, 60, 60), width=1)
        y += 10

    # ── 转回 BGR 与原图拼接 ───────────────────────────────────────────────────
    panel_bgr = cv2.cvtColor(np.array(panel_pil), cv2.COLOR_RGB2BGR)
    return np.hstack([img_bgr, panel_bgr])


# ─────────────────────────────────────────────────────────────────────────────
# 主推理流程
# ─────────────────────────────────────────────────────────────────────────────

def run_inference(
    source: str,
    detector: Optional["TongueDetector"] = None,
    engine:   Optional[SyndromeEngine]   = None,
) -> list[DiagnosisReport]:
    """
    对单张图片或目录下所有图片进行推理。

    Args:
        source:   图片路径 或 目录路径
        detector: TongueDetector 实例（为 None 时自动用 INFER_CONFIG 初始化）
        engine:   SyndromeEngine 实例（为 None 时自动初始化）

    Returns:
        DiagnosisReport 列表（每张图一份）
    """
    # 延迟初始化，支持外部注入（便于后续模块集成）
    if detector is None:
        detector = TongueDetector()
    if engine is None:
        engine = SyndromeEngine()

    # 收集图片路径
    source_path = Path(source)
    if source_path.is_file():
        img_paths = [source_path]
    elif source_path.is_dir():
        img_paths = (
            sorted(source_path.glob("*.jpg")) +
            sorted(source_path.glob("*.png")) +
            sorted(source_path.glob("*.jpeg"))
        )
    else:
        logger.error(f"source 路径不存在：{source}")
        return []

    save_dir = Path(INFER_CONFIG["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    reports: list[DiagnosisReport] = []
    total   = len(img_paths)
    # 【调参】每隔多少张打印一次进度摘要（设为 1 则每张都打印）
    PRINT_EVERY = 10

    for idx, img_path in enumerate(img_paths):
        # ── 读取图像 ─────────────────────────────────────
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            logger.warning(f"无法读取图像，跳过：{img_path}")
            continue

        # ── 检测 ─────────────────────────────────────────
        detections   = detector.detect(img_bgr)


        # ── HIH 分层重打分 + 互斥过滤（推理后处理，不需要重训）──────────────
        # 【调参】USE_HIH = False 可一键关闭，方便对比前后效果
        USE_HIH = True
        if _HIH_OK and USE_HIH:
            detections, layer_summary = apply_hih_to_detections(
                detections,
                temperature=2.0,        # 【调参】越大层内竞争越温和
            )
            detections, violations = apply_mutex_filter(
                detections,
                soft_decay=0.5,         # 【调参】软互斥降权幅度
                verbose=False,          # 改 True 可看每次触发的规则
            )
        else:
            layer_summary = {}
            violations    = []
        
        detected_ids = {d.class_id for d in detections}

        # ── 证候推断 ─────────────────────────────────────
        syndromes = engine.infer(detected_ids)

        # ── 构建报告 ─────────────────────────────────────
        report = DiagnosisReport(
            image_path    = str(img_path),
            detections    = detections,
            syndromes     = syndromes,
            raw_class_ids = detected_ids,
        )
        reports.append(report)

        # ── 可视化并保存（静默，不打印每张路径）─────────
        if INFER_CONFIG["save_img"]:
            vis      = draw_detections(img_bgr, detections)
            vis      = draw_syndrome_panel(vis, syndromes)
            out_path = save_dir / img_path.name
            cv2.imwrite(str(out_path), vis)

        # ── 每 PRINT_EVERY 张或最后一张，打印一次进度摘要 ──
        current = idx + 1
        if current % PRINT_EVERY == 0 or current == total:
            # 统计本批次（最近 PRINT_EVERY 张）的证候命中情况
            batch_start   = max(0, current - PRINT_EVERY)
            batch_reports = reports[batch_start:current]
            hit_count     = sum(1 for r in batch_reports if r.syndromes)
            miss_count    = len(batch_reports) - hit_count

            print("\n" + "─" * 60)
            print(f"[进度] {current}/{total} 张完成"
                  f"  |  本批：命中证候 {hit_count} 张，未命中 {miss_count} 张")

            # 打印本批每张的一行摘要（图名 + 所有证候 + 最高置信度特征）
            for r in batch_reports:
                name     = Path(r.image_path).name
                top_det  = max(r.detections, key=lambda d: d.conf) if r.detections else None
                top_str  = (f"{top_det.class_name}({top_det.conf:.2f})"
                            if top_det else "无检测结果")
                

    # ── 批量保存 JSON 报告 ────────────────────────────────
    if reports:
        json_out = save_dir / "diagnosis_report.json"
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in reports], f, ensure_ascii=False, indent=2)
        logger.info(f"JSON 报告已保存：{json_out}")

    # ── 导出 Excel 报告 ──────────────────────────────────────────────────────
    export_excel(reports, save_dir)
    
    return reports


def _print_report(report: DiagnosisReport) -> None:
    """格式化打印单张图的诊断报告"""
    print("\n" + "=" * 55)
    print(f"图片：{Path(report.image_path).name}")
    print(f"检测到 {len(report.detections)} 个特征：")
    for d in report.detections:
        print(f"  • {d.class_name:<10s} (class {d.class_id}) conf={d.conf:.3f}  bbox={d.xyxy}")

    print("\n中医证候辅助诊断：")
    if not report.syndromes:
        print("  — 未匹配到任何证候规则，请补充规则或检查检测结果")
    else:
        for i, s in enumerate(report.syndromes):
            flag = "★" if i == 0 else " "
            print(f"  {flag} [{s.score:.2f}] {s.name}")
            print(f"       依据：{', '.join(s.hit_classes)}")
            print(f"       释义：{s.description}")
    print("=" * 55)


# ─────────────────────────────────────────────────────────────────────────────
# 模块 4：Excel 诊断报告生成器
# 独立函数，不影响其他模块；后续可单独调用
# ─────────────────────────────────────────────────────────────────────────────

def export_excel(reports: list[DiagnosisReport], save_dir: str | Path) -> None:
    """
    将所有图片的诊断结果导出为 Excel 文件。

    每行对应一张图片，包含：
        - 图片编号（文件名）
        - 检测到的舌象特征（类别名 + 最高置信度）
        - 证候诊断结论（最高得分证候名）
        - 诊断依据（命中的特征列表）
        - 诊断得分（0~1.2）
        - 所有触发证候列表
        - 各特征置信度明细（每个检测到的类别单独一列）

    Args:
        reports:  run_inference() 返回的 DiagnosisReport 列表
        save_dir: Excel 文件保存目录（与图片结果同目录）
    """
    if not _EXCEL_OK:
        logger.error("openpyxl 未安装，无法导出 Excel。请执行：pip install openpyxl")
        return
    if not reports:
        logger.warning("没有诊断结果，跳过 Excel 导出")
        return

    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

    wb = Workbook()
    ws = wb.active
    ws.title = "舌诊报告"

    # ── 样式定义 ────────────────────────────────────────────────────────────
    # 标题行样式
    header_fill = PatternFill("solid", fgColor="1F4E79")   # 深蓝背景
    header_font = Font(color="FFFFFF", bold=True, size=12)
    center      = Alignment(horizontal="center", vertical="center", wrap_text=True)
    left        = Alignment(horizontal="left",   vertical="center", wrap_text=True)
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"),  bottom=Side(style="thin"),
    )
    # 证候命中行（浅绿）vs 未命中行（浅红）
    hit_fill  = PatternFill("solid", fgColor="E2EFDA")
    miss_fill = PatternFill("solid", fgColor="FCE4D6")
    # 高置信度单元格（>= 0.5）高亮
    high_conf_fill = PatternFill("solid", fgColor="FFF2CC")

    # ── 固定列定义 ───────────────────────────────────────────────────────────
    fixed_headers = [
        "图片编号",           # A
        "检测特征数",         # B
        "主要检测特征",       # C  置信度最高的前3个特征
        "首要证候",           # D
        "诊断依据",           # E
        "诊断得分",           # F
        "所有命中证候",       # G
        "诊断逻辑说明",       # H
    ]

    # 收集所有出现过的类别名，作为动态列（置信度明细）
    # 按 class_id 排序，保证每次列顺序一致
    all_class_ids = sorted({
        d.class_id for r in reports for d in r.detections
    })
    # 【调参】只显示置信度 >= 此阈值的动态列（避免大量噪声列）
    DETAIL_CONF_THRESHOLD = 0.05

    dynamic_headers = [
        CLASS_NAMES.get(cid, f"class_{cid}") + "_conf"
        for cid in all_class_ids
    ]

    all_headers = fixed_headers + dynamic_headers

    # ── 写表头 ───────────────────────────────────────────────────────────────
    ws.append(all_headers)
    for col_idx, header in enumerate(all_headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill      = header_fill
        cell.font      = header_font
        cell.alignment = center
        cell.border    = thin_border

    # ── 写数据行 ─────────────────────────────────────────────────────────────
    for row_idx, report in enumerate(reports, start=2):
        img_name = Path(report.image_path).name

        # 每个类别的最高置信度（同一图片同一类可能有多个框，取最高分）
        conf_map: dict[int, float] = {}
        for det in report.detections:
            if det.conf >= DETAIL_CONF_THRESHOLD:
                conf_map[det.class_id] = max(
                    conf_map.get(det.class_id, 0.0), det.conf
                )

        # 主要检测特征：置信度最高的前3个，格式 "黄苔(0.82) 黑苔(0.65)"
        top3 = sorted(conf_map.items(), key=lambda x: x[1], reverse=True)[:3]
        top3_str = "  ".join(
            f"{CLASS_NAMES.get(cid, f'class_{cid}')}({c:.2f})"
            for cid, c in top3
        )

        # 证候信息
        if report.syndromes:
            best   = report.syndromes[0]
            syn_name  = " + ".join([s.name for s in report.syndromes]) # 【修改】展示所有命中项
            syn_basis = " | ".join([f"{s.name}:{'、'.join(s.hit_classes)}" for s in report.syndromes]) # 【修改】展示各项依据
            syn_score = round(best.score, 3)
            all_syns  = " | ".join(s.name for s in report.syndromes)
            # 诊断逻辑说明：拼接首要证候的描述 + 命中依据
            logic_str = (
                f"【{best.name}】{best.description}。"
                f"命中特征：{syn_basis}。"
                f"得分={syn_score:.2f}（基础1.0 + 可选项加成）"
            )
        else:
            syn_name  = "未匹配任何证候"
            syn_basis = "—"
            syn_score = 0.0
            all_syns  = "—"
            logic_str = "检测到的特征组合不满足任何已定义的证候规则，请补充规则或检查检测结果"

        # 固定列数据
        row_data = [
            img_name,
            len(conf_map),
            top3_str,
            syn_name,
            syn_basis,
            syn_score,
            all_syns,
            logic_str,
        ]

        # 动态列：各类别置信度（没检测到填空）
        for cid in all_class_ids:
            val = conf_map.get(cid, None)
            row_data.append(round(val, 3) if val is not None else "")

        ws.append(row_data)

        # ── 行样式 ───────────────────────────────────────────────────────────
        row_fill = hit_fill if report.syndromes else miss_fill
        for col_idx in range(1, len(fixed_headers) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill      = row_fill
            cell.border    = thin_border
            cell.alignment = center if col_idx <= 2 else left

        # 动态列：高置信度单元格加黄色高亮
        for j, cid in enumerate(all_class_ids):
            col_idx = len(fixed_headers) + j + 1
            cell    = ws.cell(row=row_idx, column=col_idx)
            cell.border    = thin_border
            cell.alignment = center
            val = conf_map.get(cid)
            if val is not None and val >= 0.5:       # 【调参】高亮阈值
                cell.fill = high_conf_fill

    # ── 列宽自适应 ───────────────────────────────────────────────────────────
    col_widths = {
        1: 18,   # 图片编号
        2: 10,   # 检测特征数
        3: 30,   # 主要特征
        4: 16,   # 首要证候
        5: 22,   # 诊断依据
        6: 10,   # 诊断得分
        7: 30,   # 所有证候
        8: 50,   # 诊断逻辑说明
    }
    for col_idx, width in col_widths.items():
        ws.column_dimensions[
            ws.cell(row=1, column=col_idx).column_letter
        ].width = width
    # 动态列统一宽度
    for j in range(len(dynamic_headers)):
        col_letter = ws.cell(row=1, column=len(fixed_headers) + j + 1).column_letter
        ws.column_dimensions[col_letter].width = 宽度

    # 冻结首行
    ws.freeze_panes = "A2"

    # ── 保存 ─────────────────────────────────────────────────────────────────
    out_path = Path(save_dir) / "diagnosis_report.xlsx"
    wb.save(str(out_path))
    logger.info(f"Excel 诊断报告已保存：{out_path}")

# ─────────────────────────────────────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="舌诊辅助诊断推理脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,  # 帮助信息自动显示默认值
    )

    # ── 图片来源 ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--source", type=str,
        default=str(TEST_DIR / "images"),   # 直接从 config.py 的 TEST_DIR 读取，更稳定
        help="推理图片路径（单张图 或 目录）",
    )

    # ── 可覆盖 INFER_CONFIG 的参数（不修改 config.py 本身）────────────────────
    parser.add_argument(
        "--weights", type=str,
        default=INFER_CONFIG["weights"],
        help="YOLO 权重文件路径",
    )
    parser.add_argument(
        "--conf", type=float,
        default=INFER_CONFIG["conf"],
        help="检测置信度阈值（低于此值的框会被过滤）",
    )
    parser.add_argument(
        "--iou", type=float,
        default=INFER_CONFIG["iou"],
        help="NMS IoU 阈值（越小框越少，越大框越多）",
    )
    parser.add_argument(
        "--imgsz", type=int,
        default=INFER_CONFIG["imgsz"],
        help="推理输入分辨率，必须是 32 的倍数",
    )
    parser.add_argument(
        "--device", type=str,
        default=INFER_CONFIG["device"],
        help='"0" = GPU，"cpu" = 仅 CPU',
    )
    parser.add_argument(
        "--save_dir", type=str,
        default=INFER_CONFIG["save_dir"],
        help="推理结果保存目录",
    )
    parser.add_argument(
        "--no_save",                        # 加上此 flag 则不保存结果图
        action="store_true",
        help="加上此参数则只打印报告，不保存可视化结果图",
    )

    args = parser.parse_args()

    # ── 将命令行参数写回 INFER_CONFIG（运行时覆盖，不修改 config.py）──────────
    INFER_CONFIG["weights"]  = args.weights
    INFER_CONFIG["conf"]     = args.conf
    INFER_CONFIG["iou"]      = args.iou
    INFER_CONFIG["imgsz"]    = args.imgsz
    INFER_CONFIG["device"]   = args.device
    INFER_CONFIG["save_dir"] = args.save_dir
    INFER_CONFIG["save_img"] = not args.no_save  # --no_save 时关闭保存

    run_inference(source=args.source)