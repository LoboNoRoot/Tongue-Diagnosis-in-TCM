# TongueDiagnosis-YOLO

> 基于YOLO的中医舌象多标签目标检测与智能诊断系统


## 📋 项目简介

本项目是一个中医舌诊智能化诊断系统，实现了从舌象图像采集、多标签特征检测、证候智能推断到可解释性分析的全流程解决方案。系统基于YOLO目标检测框架，能够识别21种舌象特征（舌质、舌苔、脏腑分区），并结合中医诊断知识库推断可能的证候类型。

**核心：**
- **多标签检测**：单张舌象图可同时检测多种特征（如胖大舌+白苔+脾胃区凹陷）
- **证候智能推断**：基于中医诊断规则引擎，自动推断可能的证候类型
- **可解释性分析**：集成GradCAM++等可视化技术，提供诊断依据解释
- **完整工程化**：模块化架构设计，易于扩展和维护
- **医疗场景优化**：包含Cohen's Kappa等医疗评估指标

## 🎯 主要功能

### 1. 舌象特征检测
识别 **21类舌象特征**，涵盖舌质、舌苔、脏腑分区三大语义组：

| 类别组 | 具体特征 |
|--------|---------|
| **舌质特征** (8类) | 健康舌、红舌、紫舌、胖大舌、瘦舌、红点舌、裂纹舌、齿痕舌 |
| **舌苔特征** (5类) | 剥苔舌、白苔、黄苔、黑苔、滑苔 |
| **脏腑分区** (8类) | 肾区凹凸、肝胆区凹凸、脾胃区凹凸、心肺区凹凸 |

### 2. 证候智能推断
基于 HIH（Hierarchical Inheritance Hierarchy）逻辑引擎：
- 层级分类：将检测结果按舌质/舌苔/脏腑分区归类
- 互斥校验：自动排除不合中医理论的矛盾组合（如"健康舌"与"红舌"）
- 规则匹配：匹配中医诊断知识库，推断证候可能性

### 3. 可解释性分析
- GradCAM/GradCAM++ 热力图可视化
- 展示模型关注的舌象区域
- 为诊断结果提供直观解释

## 🛠️ 技术栈

```
核心框架：YOLOv8 / YOLO26 (Ultralytics)
深度学习：PyTorch 2.0+
数据处理：OpenCV, Pillow, NumPy
可解释性：pytorch-grad-cam
评估指标：Cohen's Kappa, mAP, AUC
可视化：Matplotlib, Seaborn
配置管理：PyYAML, Dataclasses
```
实验硬件：RTX 3060 laptop + AMD R7 5000 series

## 技术路线图
![alt text](所有图片/fig_roadmap_v5.svg)

## 📁 项目结构

```
TongueDiagnosis-YOLO/
│
│
├── yolo/                         
│   ├── config.py                   # 集中配置文件
│   ├── train.py                    # 训练主脚本
│   ├── infer_c.py                  # 推理+证候诊断脚本
│   ├── infer_c_HIH.py              # 推理+HIH逻辑增强版
│   ├── hih_logic.py                # HIH层级分类+互斥校验引擎
│   ├── hih_mutex.py                # 互斥规则定义
│   ├── tongue_loss.py              # 定制损失函数
│   ├──gradcam.py              # GradCAM++可视化
│   └ ultralytics/                  # Ultralytics框架源码
│
├── 数据预处理/                      # 数据分析工具
│   ├── tongue_dataset.py           # 统一数据集接口
│   ├── prepare_labels.py           # 标签预处理
|
├── tuner.py                # 超参数搜索（Ray Tune/Optuna）
├── yolo11n.pt, yolo11m.pt, etc.    # YOLO预训练权重
├── shezhenv3-coco.rar              # SheZhenV3数据集（COCO格式）
│
└── README.md                       # 项目文档
```
这个项目并不十分完善，并且有课题组同门接手过去做论文，故在此只公开了核心思路和部分代码，关键参数已隐去。请需要使用的朋友们自行微调参数`(*^_^*)`


##  如何使用


### 1.数据准备

#### 📊 数据集说明
**SheZhenV3 数据集**

- **来源**：TCM-Tongue公开数据集，采用北京工商大学联合中国中医科学院和北京大学人民医院发布的公共开源的中医舌象多标签目标检测数据集TCM-Tongue（https://github.com/btbuIntelliSense/Intelligent-tongue-diagnosis-detection-dataset）。
- **规模**：经过我们处理后，数据集图像总数 6719张，标注框总数18768个；其中训练集5594张，15218个标注框，验证集572张，1878个标注框，以及测试集553张，1,672个标注框。
- **标注**：COCO格式多标签标注
- **分布**：train/val/test 三集合已划分
- **特点**：
  - 多标签标注（单图多特征）
  - 覆盖21类舌象特征
  - 包含舌质、舌苔、脏腑分区

##### 类别分布统计

```python
# 使用数据集接口快速统计
from tongue_dataset import TongueDataset

ds = TongueDataset("shezhenv3-coco")
print(ds.total_class_counter())  # 全数据集类别频次
print(ds.split_class_counter('train'))  # 训练集分布
```
SheZhenV3数据集支持多种命名格式，系统自动识别并转换为YOLO格式：
先检查数据，有重复的就去除，有无标注框的也去除（也可以补个标签）

支持的文件命名格式：
- `{id}_{label}.jpg` （如：001_胖大舌.jpg）
- `{label}_{id}.jpg` （如：胖大舌_001.jpg）
- 配对的 `.txt` 标签文件（优先级最高）


### 3. 模型训练

```bash
# 使用默认配置训练
python tongue_diagnosis/main.py train --epochs 100 --batch 32

# 启用超参数搜索
python tongue_diagnosis/main.py train --tune

# 从断点续训
python yolo26/train.py --resume
```

**训练参数示例**（可在 `config.py` 或 `base_config.py` 中配置）：
- 模型：YOLO11s-cls / YOLO26n
- 输入尺寸：224×224（分类）或 640×640（检测）
- 数据增强：RandAugment + Mixup + Random Erasing
- 优化器：AdamW + 混合精度训练


### 4. 模型推理与证候诊断
模型会出每一张原图对应标注的图，以及所有输入图的标注解释excel（精美
```bash
# 单张图像推理
python yolo26/infer_c.py --source D:/test_images/tongue.jpg

# 批量推理（目录）
python yolo26/infer_c.py --source D:/test_images/

# 输出Excel诊断报告
python yolo26/infer_c.py --source D:/test_images/ --output_excel
```

**输出示例**：
```
检测特征：胖大舌、白苔、脾胃区凹陷
推断证候：脾虚湿盛（置信度: 0.85）
匹配规则：胖大舌+白苔 → 脾虚证候群
```


### 5. 可解释性分析
使用GradCAM，目前效果如图

![alt text](image-1.png)

最终系统效果如图

![alt text](tongue_grid-1.png)

### 6. 模型指标和表现
主要用`mAP@0.5`和`mAP@0.5:95`来衡量效果。最终发现YOLOv11m进行最初训练的效果最好，进行了1轮再训练，使用best.pt再跑了73个epoch，其他参数都不变。

本模型其实再训练不太充分，在这个前提下达到和同类别模型（类似舌诊模型的YOLOv11l baseline为0.3495）精度齐平的性能，模型在`mAP@0.5`指标上高于其它类似舌诊模型的YOLOv11l基准线0.3495，且整体性能维持在0.3的水平。

在黄苔、脾胃凹、肾区凹和心肺凹四个指标上显著高于同类别模型，最高`mAP@0.5 = 0.4514`。

---

## 🎯 项目亮点总结

1. **完整的中医舌诊AI系统**：从数据预处理到证候推断的全流程解决方案
2. **21类舌象特征检测**：涵盖舌质、舌苔、脏腑分区
3. **证候智能推断**：基于HIH逻辑引擎，符合中医理论
4. **可解释性分析**：GradCAM可视化，提供诊断依据
5. **工程化架构**：模块化、可扩展、易维护
6. **医疗场景优化**：医疗指标集成
- 📝 **项目论文**：《基于YOLO的中医舌象多标签目标检测研究——以TCM-Tongue数据集舌象为例的病灶检测与可解释性分析》
- 🔬 **定制模型**：YOLO + HIH逻辑增强 + GradCAM病灶标注


## 目前存在的问题！
- GradCAM定位还有问题
- 权重文件再训练不足，精度理论上可以更高
- 没有做剥离背景，先识别舌头再判断应该更好
> "望舌诊病，AI赋能传统医学" 🌿
