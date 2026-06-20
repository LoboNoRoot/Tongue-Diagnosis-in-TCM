# 全局配置文件

from pathlib import Path

BASE_DIR   = Path(r"地址地址")   # 数据集根目录，按需修改
TRAIN_DIR  = BASE_DIR / "train"
VAL_DIR    = BASE_DIR / "val"
TEST_DIR   = BASE_DIR / "test"

OUTPUT_DIR = Path(r"地址地址")             # 训练输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 训练实验子目录名（与 README 中 runs/tongue_yolo/weights/ 一致；勿与 TRAIN_CONFIG["name"] 脱节）
TRAIN_RUN_NAME = "tongue_yolo"
# 训练完成后写入 best.pt；续训与推理默认均使用该路径（见 README 工作流）
BEST_WEIGHTS_PT = OUTPUT_DIR / TRAIN_RUN_NAME / "weights" / "best.pt"
BEST_WEIGHTS_STR = str(BEST_WEIGHTS_PT)

# ─────────────────────────────────────────────
# 2. 类别映射
# 若你已知类别名，直接在此定义；未知时，训练脚本会自动扫描并补全
# key = class_id (int), value = 中文名称 (str)
# ─────────────────────────────────────────────
# 2. 类别映射 (适配 prepare_labels.py 后的 16 类)
# key = class_id (int), value = 中文名称 (str)
# ─────────────────────────────────────────────
CLASS_NAMES = {
    0: "剥苔舌",   # 原 id 1
    1: "红舌",     # 原 id 2
    2: "紫舌",     # 原 id 3
    3: "胖大舌",   # 原 id 4
    4: "瘦舌",     # 原 id 5
    5: "红点舌",   # 原 id 6
    6: "裂纹舌",   # 原 id 7
    7: "齿痕舌",   # 原 id 8
    8: "白苔",     # 原 id 9
    9: "黄苔",     # 原 id 10
    10: "黑苔",    # 原 id 11
    11: "滑苔",    # 原 id 12
    12: "肾区凹",  # 原 id 13
    13: "肝胆凹",  # 原 id 15
    14: "脾胃凹",  # 原 id 17
    15: "心肺凹",  # 原 id 19
    16: "其它",    # 非上述 16 类的框统一映射到此 id（见 remap_labels_other.py）
}

# ─────────────────────────────────────────────
# 3. 中医证候推断规则（可任意增删规则）
# 每条规则：{ "name": 证候名, "required": 必须同时出现的 class_id 集合,
#             "optional": 加权项（可选）, "description": 解释 }
# ─────────────────────────────────────────────
SYNDROME_RULES = [
    {
        "name":        "气虚证",
        "required":    {1, 8},          # 淡白舌 + 薄苔
        "optional":    {14},            # 齿痕舌
        "description": "舌淡苔薄，常见于气虚体质",
    },
    {
        "name":        "阳虚证",
        "required":    {1, 5},          # 淡白舌 + 白苔
        "optional":    {14},            # 齿痕舌
        "description": "舌淡胖嫩，苔白，提示阳气不足",
    },
    {
        "name":        "阴虚证",
        "required":    {3, 11},         # 绛舌 + 燥苔
        "optional":    {15},            # 裂纹舌
        "description": "舌红少津或裂纹，提示阴液亏虚",
    },
    {
        "name":        "血瘀证",
        "required":    {4},             # 青紫舌
        "optional":    {10},            # 瘀点瘀斑
        "description": "舌质青紫或有瘀点，提示血瘀阻络",
    },
    {
        "name":        "痰湿证",
        "required":    {5, 12},         # 白苔 + 腻苔
        "optional":    {14},            # 齿痕舌
        "description": "舌胖苔腻，提示痰湿内停",
    },
    {
        "name":        "湿热证",
        "required":    {2, 6, 12},      # 红舌 + 黄苔 + 腻苔
        "optional":    {9},             # 厚苔
        "description": "舌红苔黄腻，提示湿热内蕴",
    },
    {
        "name":        "实热证",
        "required":    {2, 6, 9},       # 红舌 + 黄苔 + 厚苔
        "optional":    {11},            # 燥苔
        "description": "舌红苔黄厚，提示里热炽盛",
    },
]

# ─────────────────────────────────────────────
# 4. 训练超参数（YOLO / Ultralytics）
# ─────────────────────────────────────────────
TRAIN_CONFIG = {
    # ── 模型 ──────────────────────────────────
        # 【调参建议】数据集细粒度高、类别混淆严重时，优先升级模型尺寸
    "model":        "D://应用案例大赛//wsh.pt",   # 默认：上次训练的 best.pt
    # ── 基础训练参数 ──────────────────────────
    "epochs":       200,            # 训练轮数，初跑可先用 50
    "batch":        16,             # batch size；显存不足时调小（如 8）
    "imgsz":        640,            # 输入图像尺寸（像素），必须是 32 的倍数
    "workers":      4,              # DataLoader 线程数；Windows 建议 0~4
    "device":       "0",            # "0"=第一块 GPU，"cpu"=仅 CPU
    # ── 优化器 ────────────────────────────────
    "optimizer":    "AdamW",        # SGD / Adam / AdamW
    "lr0":          0.001,          # 初始学习率
    "lrf":          0.01,           # 最终学习率 = lr0 * lrf
    "momentum":     ,          # SGD momentum / Adam beta1
    "weight_decay": ,         # L2 正则化系数
    # ── 损失函数权重（针对不平衡数据集的关键调整）──────────────────────────
    "box":          3.0,    
    "cls":          ,    # 分类损失权重
    "dfl":          ,    
    # ── 数据增强（针对舌象医疗图像优化）────────
    # 舌色是最重要的诊断特征，颜色增强需要精细控制
    "hsv_h":        ,           
    "hsv_s":        ,          
    "hsv_v":        ,         
    "degrees":      ,        
    "translate":    ,
    "scale":        ,         
    "fliplr":       ,       
    "flipud":       ,        
    "mosaic":       ,          
    "mixup":        ,          
    "copy_paste":   ,     
    "erasing":      ,            # 随机擦除，模拟遮挡
    # ── 早停与保存 ────────────────────────────
    "patience":     30,             # 早停等待轮数（连续 N 轮无提升则停止）
    "save_period":  10,             # 每隔 N 轮保存一次 checkpoint
    "project":      str(OUTPUT_DIR),# 输出根目录
    "name":         TRAIN_RUN_NAME,   # 本次实验子目录名称（决定 best.pt 所在路径）
    "exist_ok":     True,           # True=覆盖同名实验目录
    "verbose":      True,
    "cos_lr":       ,        
    "close_mosaic": ,            
    "amp":                     
}

# ─────────────────────────────────────────────
# 5. 可视化配置
# ─────────────────────────────────────────────
VIS_CONFIG = {
    "max_show":         9,          # visualize.py 最多展示几张图
    "box_thickness":    2,          # 边界框线宽（像素）
    "font_scale":       0.55,       # 类别文字大小
    "font_thickness":   1,          # 文字笔画宽度
    "conf_threshold":   ,       # 推理时显示的最低置信度
    "iou_threshold":   ,       # NMS IoU 阈值
    "alpha":           ,       # 边界框填充透明度（0=完全透明，1=不透明）
}

# ─────────────────────────────────────────────
# 6. 推理配置
# ─────────────────────────────────────────────
INFER_CONFIG = {
    "weights":      BEST_WEIGHTS_STR,   # 与训练产出一致：runs/tongue_yolo/weights/best.pt
    "conf":         ,           # 检测置信度阈值
    "iou":          ,           # NMS IoU 阈值
    "imgsz":        640,
    "device":       "0",
    "save_img":     True,           # 是否保存推理结果图
    "save_dir":     str(OUTPUT_DIR / "inference_results"),
}
