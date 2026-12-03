# PhysioToM（中文说明）

PhysioToM 是一个以本人报告为锚、只使用接触式生理信号的共情准确性 benchmark，包含三个任务：

- **任务 1 读懂身体**：10,200 题。
- **任务 2 共情推断（正向）**：影片 2,676 行，其中测试 1,396 行；另有 VR 1,366 行。
- **任务 3 诱因归因（反向）**：800 题，其中 750 道为报告题。

题目来自八个公开数据集。完整英文说明见 [README.md](README.md)。

## 发布什么

本仓库只发布以下内容：

- **题目定义**（`manifests/`）：数据集、被试 ID、刺激 ID、窗口起点、选项。
- **校验和**：只能用来核对重建结果，无法反推出标签或信号。
- **代码**：在使用者自己申请到的数据集副本上重建 benchmark、调用模型、打分，并生成 ToM-CoT 训练数据。

本仓库**不发布**任何信号、标签或视频。

## 需要 GPU 吗

不需要，除非要在本地部署开源模型。

- **只需 CPU**：从原始数据预处理、抽帧、构建题目、校验、打分、生成 CoT 数据。
- **需要 GPU**：在本地用 vLLM 等部署开源模型来回答题目。
- **不需要 GPU**：用 API 模型（OpenAI 兼容接口）、随机基线（`--model random`）或模拟服务器（`tests/mock_server.py`）测试流程。

## 最短流程

```bash
pip install -e .
cp configs/paths.example.yaml configs/paths.yaml        # 填写数据集路径
python -m physiotom prepare && python -m physiotom frames && python -m physiotom build && python -m physiotom verify
python -m physiotom run --task 2 --model <模型名> --base-url http://<GPU服务器>:8000/v1 --vision
python -m physiotom score --task 2
python -m physiotom cot --fold 0                        # 第 0 个测试单元的 ToM-CoT 训练数据（不共享人和片段）
```
