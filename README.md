# 摄像头人物检测项目

基于 YOLOv8 的实时摄像头人物检测程序。

## 功能特性

- 实时摄像头视频流捕获
- 使用 YOLOv8 进行目标检测
- 专注于检测人物（person 类）
- 可视化显示检测框和置信度
- 实时统计画面中的人物数量

## 环境要求

- Python 3.8+
- 摄像头设备

## 安装步骤

1. 进入项目目录：
```bash
cd person-detection
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

> 首次运行时会自动下载 YOLOv8 模型文件（约 6MB）

## 使用方法

运行程序：
```bash
python main.py
```

### 操作说明

- 程序启动后会自动打开摄像头
- 画面中检测到的人物会用绿色方框标注
- 左上角显示当前检测到的人物数量
- 按 `q` 键退出程序

## 配置选项

在 `main.py` 中可以调整以下参数：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `PERSON_CLASS_ID` | COCO 数据集中 person 类的 ID | 0 |
| `CONFIDENCE_THRESHOLD` | 检测置信度阈值 (0-1) | 0.5 |
| `model_name` | YOLO 模型版本 | yolov8n.pt |

### 可用模型

| 模型 | 大小 | 速度 | 精度 |
|------|------|------|------|
| yolov8n.pt | 6MB | 最快 | 较低 |
| yolov8s.pt | 22MB | 快 | 中等 |
| yolov8m.pt | 52MB | 中等 | 较高 |
| yolov8l.pt | 87MB | 慢 | 高 |
| yolov8x.pt | 131MB | 最慢 | 最高 |

修改模型示例：
```python
model = load_model("yolov8s.pt")  # 使用 small 模型
```

## 项目结构

```
person-detection/
├── main.py           # 主程序
├── requirements.txt  # 依赖列表
└── README.md         # 项目说明
```

## 常见问题

**Q: 无法打开摄像头？**
- 检查摄像头是否正确连接
- 确认没有其他程序占用摄像头
- 尝试修改 `cv2.VideoCapture(0)` 中的索引（0, 1, 2...）

**Q: 检测速度慢？**
- 使用更小的模型（yolov8n.pt）
- 降低摄像头分辨率
- 确保安装了 CUDA 版本的 PyTorch（如有 NVIDIA 显卡）

**Q: 检测不准确？**
- 调整 `CONFIDENCE_THRESHOLD` 值
- 使用更大的模型（yolov8s/m/l/x.pt）
- 确保光线充足

## 技术栈

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - 目标检测模型
- [OpenCV](https://opencv.org/) - 视频捕获和图像处理
