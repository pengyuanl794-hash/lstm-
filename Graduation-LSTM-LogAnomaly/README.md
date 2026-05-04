# 基于 LSTM AutoEncoder 的软件系统日志异常检测

本项目是一个可运行的毕业设计实现模板，面向“基于深度神经网络的软件系统日志异常检测系统设计与实现”。

核心思想：
- 使用正常日志训练 `LSTM AutoEncoder`，学习正常行为模式；
- 通过重构误差衡量日志序列是否异常；
- 提供从数据预处理、模型训练、阈值选择到在线推理的完整流程。

## 1. 项目结构

```text
Graduation-LSTM-LogAnomaly
├─ data/
│  ├─ raw/                  # 原始日志
│  └─ processed/            # 处理后数据
├─ checkpoints/             # 模型权重与阈值
├─ reports/                 # 评估报告
├─ docs/                    # 设计文档
├─ src/
│  ├─ data/
│  │  └─ preprocess.py
│  ├─ models/
│  │  └─ lstm_autoencoder.py
│  ├─ utils/
│  │  └─ io_utils.py
│  ├─ config.py
│  ├─ train.py
│  └─ infer.py
├─ requirements.txt
└─ README.md
```

## 2. 环境准备

建议 Python 3.9+。

```bash
pip install -r requirements.txt
```

## 3. 准备日志数据

默认读取 `data/raw/sample_logs.txt`，每行一条日志。

示例格式：
```text
2026-04-01 10:00:00 INFO user login success
2026-04-01 10:00:01 INFO api request /orders 200
2026-04-01 10:00:02 ERROR db timeout on connection pool
```

## 4. 模型训练

```bash
python -m src.train --log_file data/raw/sample_logs.txt --seq_len 20 --epochs 15
```

输出：
- `checkpoints/lstm_ae.pt`：模型权重
- `checkpoints/scaler.pkl`：特征缩放器
- `checkpoints/threshold.json`：异常阈值（基于训练误差分位数）

## 5. 异常检测推理

```bash
python -m src.infer --log_file data/raw/sample_logs.txt --seq_len 20
```

输出：
- 终端打印异常分数与判定
- `reports/infer_result.csv`：每个窗口的异常检测结果

## 6. 启动 Web 系统（FastAPI + 前端）

先确保已完成训练并生成 `checkpoints/` 下的模型文件。

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

浏览器访问：
- `http://127.0.0.1:8000/`：前端页面（上传日志或粘贴文本）
- `http://127.0.0.1:8000/docs`：API 文档

## 7. 方法说明（可写入论文）

1. **日志预处理**：对日志做清洗与分词，构建词表并转为 token 序列。  
2. **序列构建**：采用固定窗口长度 `seq_len` 生成时间序列样本。  
3. **模型训练**：仅用正常日志训练 LSTM AutoEncoder 最小化重构误差。  
4. **阈值选择**：采用训练集重构误差 `q` 分位点（默认 0.98）作为阈值。  
5. **在线检测**：新日志窗口误差超过阈值则判定为异常。  

## 8. 可扩展方向

- 接入公开日志数据集（HDFS/BGL/Thunderbird）；
- 增加 Attention、BiLSTM、Transformer 对比实验；
- 增加 API 服务（FastAPI）与前端可视化（Vue/React）；
- 引入 F1、AUC、PR 曲线并进行消融实验。

## 9. 快速论文结构建议

详见 `docs/design.md`，可直接作为“系统设计与实现”章节基础。
