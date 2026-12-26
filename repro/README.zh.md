下载与环境准备请从 [根目录运行说明](../README.md) 开始。

# MedEyes 独立复现入口（基于上游 44dae169）

这不是作者的 checkpoint，也不是对论文 +8.5pp 的验证。这个入口让人能固定数据和模型，运行**基线 → 双流训练 → 保存 LoRA → 重载评测 → 同口径比较**。旧 `scripts/train.py` 不作为入口。原 `models/grn.py`、`models/cvs.py` 已修复，独立使用和训练路径共用同一套类。

## 安装与离线自检

仓库根目录，Python 3.11。新建虚拟环境，先按机器安装相匹配的 PyTorch 2.5.1 / torchvision 0.20.1（CPU 或 CUDA），再安装 `pip install -r repro/requirements.txt`。不需要 flash-attn、qwen-vl-utils、W&B、MedPLIB 权重或 API key 来做自检。

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q repro
# 保留可检查的 baseline、adapter、梯度日志、每题预测和比较结果：
ROOT=$(mktemp -d)
python -m repro.fixture "$ROOT/fixture"
DEVICE=cpu PIXELS=3136 LENGTH=3 WARMUP=1 OMP_NUM_THREADS=1 \
  bash repro/experiment.sh "$ROOT/fixture/base" "$ROOT/fixture/data" "$ROOT/run"
```

fixture 是小尺寸、随机初始化的真实 Qwen2.5-VL 架构，含视觉编码和因果语言模型；合成图像分数只用于检查流程。

## 单独运行原 GRN/CVS（不加载语言模型）

```bash
python -m repro.regions --image /path/to/image.png --question 'Which region should be examined?' \
  --samples 6 --length 4 --top-p .9 --threshold .85 --seed 42 --output tracks.json
# 有专家二值区域图时，加 --mask /path/to/mask.png。输出路径须为新文件。
# 全量模块验收（非 VQA 准确率评测）。数据已在本机就绪：
python -m repro.regions --data $R/vqa-rad --split test \
  --samples 2 --seed 42 --output /tmp/medeyes-regions-new
# 已验证 451 题 / 902 条轨迹 / 1798 次 scan / 1792 次 drill，重跑逐题文件逐字节一致。
# 现成结果：$R/vqarad_grn_cvs_test451/{summary.json,trajectories.jsonl}
```

GRN 先 scan 候选框，CVS 在置信度分布上做包含越界候选的 top-p 采样，GRN 再对**选中的同一个框** drill。独立入口返回每步 bbox、模式、真实裁剪大小/灰度反馈、最终置信度和结构化对话；无候选安全退出，达到阈值或步数上限停止。`RegionGuide` 不做医学诊断。未指定 mask 时，置信度来自局部对比度而非病灶概率。要接外部 detector，实现 `detect_regions`、`analyze_region`、`generate_answer` 三个方法，传入 `ConfidenceValueSampler.sample_trajectories(grn, image, provider, question)`。检测框约定为原图像素 xyxy，不是 xywh。

## 真实 VQA-RAD

```bash
# 以下均从 MedEyes 根目录执行。已有这些资产请直接复用；数据转换拒绝覆盖。
R="$(pwd)/../MedEyes_repro"
MODEL="$R/Qwen2.5-VL-3B-Instruct"; DATA="$R/vqa-rad"
hf download Qwen/Qwen2.5-VL-3B-Instruct --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --local-dir "$MODEL"
python -m repro.data --repo flaviagiammarino/vqa-rad --revision bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9 --output "$DATA"
# 先小样本检查正式权重加载、视觉输入、训练和重载；不能作为准确率实验。
python -m repro.run train --base "$MODEL" --data "$DATA" --device cuda --steps 3 --warmup 1 --output "$R/pilot_train"
python -m repro.run eval --run "$R/pilot_train" --data "$DATA" --device cuda --limit 3 --output "$R/pilot_eval"
# 正式实验：默认一轮、每题 on/off 各 4 条、最多两次区域选择、答案最多 16 tokens；单设备顺序执行。
DEVICE=cuda TEACHER=contrast bash repro/experiment.sh "$MODEL" "$DATA" "$R/vqarad_seed42_full"
```

本次已核验上述数据版本：train 1,793、test 451；两侧分别含 313/203 张不同图，按解码像素匹配有 202 张重合。**保留发布方问答划分，不是图像独立测试集**。不从 test 中挑 checkpoint 或调参。脚本默认评完整 test，单独的 `eval --limit` 才取前 N 题。`source.json` 包含仓库、revision、分片名和计数。仅在资产获取阶段使用网络（支持环境配置的 `HF_ENDPOINT`）。

## 算法、真实专家输入与消融

- 训练每一题分别采 on-policy 与独立指导的 off-policy 两组轨迹。全图和当前裁剪都进入 Qwen；A/B/C/D 对应左上/右上/左下/右下，E 停止。每次选新视野都重扫。训练/评测中的 GRN 执行 scan 和 drill；训练的外部指导流使用原 CVS 的 `draw` 和阈值判断。评测只用学到的模型策略选择区域，不读专家标注或答案来选框。
- `--teacher contrast`：无需外部资产的**代理**指导；`--teacher mask`：每条 train 记录增加 `"mask":"masks/id.png"`（与图像同大小，非零为前景）。`--teacher traces`：每条增加 `"expert_source":"来源和版本", "expert_paths":["ACE","BE"]`；A–D 相对当前窗口逐层缩放，E 结束，同前缀的后续动作频率构成指导分布。真实眼动或其他坐标体系须先映射到这个动作空间，不能直接等同于论文轨迹。指定的专家输入缺失时报错，不静默降级。
- 回报为规范化答案精确匹配 + `--focus-reward` × 选区相对置信度（默认 0.2）。on/off **各自**计算组内 advantage，用各自实际行为概率与当前策略的逐 token 对数概率计算 clipped surrogate；仅 completion / 选区动作计入损失。组内回报相同则该组不更新，检查 `steps.jsonl` 的 `std` 和 `grad_norm`。这不是发布代码里的常数 log probability。可选前 `--warmup N` 步用 train 的金答案做监督学习，需单列报告。
- 训练消融：`--depth 0` 不调用 GRN；`--no-cvs` 保留 GRN、按未经 top-p 截断的指导分布采样且不启用 CVS 置信度停止；`--off-group 0` 删除整个外部流；`--focus-reward 0` 只用答案奖励。每次用不同 `--output`；其他数据、预算、种子相同。基线默认是**同提示词和裁剪协议、未经该训练的 Qwen**；另做纯单图基线用 `eval --base ... --depth 0`。
- LoRA 训练语言层的 q/v 投影；单设备、逐轨迹回放，优先可检查性，不是原作者多卡吞吐实现。模型采用 SDPA；支持的 CUDA 卡用 BF16，否则 FP32。未校准显存、时长或跨 GPU 逐位确定性。可调整 `--pixels`、`--length`、`--depth` 以做 pilot，正式比较须保持一致。

## 其他数据与结果口径

`repro.data` 可转换 `image.bytes, question, answer` 格式的 train/test Parquet（可选 validation），例如 `--repo flaviagiammarino/path-vqa --revision <固定commit>`。其他来源可以提供同一格式的本地 `train.json` / `validation.json` / `test.json`：顶层数组，最小项 `{"id":"rad-1","image":"images/1.png","question":"...","answer":"yes"}`。目录内路径，id 在 split 内唯一。SLAKE 的语言过滤、PMC-VQA/MMMU 的选项渲染和官方评分等没有在此验证，不能将本入口的 exact match 当作所有 benchmark 的官方成绩。

`train/run.json` 记录种子、配置、基座和训练数据散列；`train/complete.json` 区分总步数、非零梯度更新和 RL 更新；`train/adapter` 须配合同一基座使用。`baseline/` 和 `trained/` 各有 `predictions.jsonl`（含逐题 GT、预测、区域轨迹）和 `metrics.json`（总数、正确数、规范化 exact match、yes/no 与其他题分组）。`comparison.json` 的 `delta_pp` 是同一测试集、同一推理预算的差值，不是 README 的跨 benchmark +8.5pp。

**与论文的差距：**四象限裁剪、上述引导分布、奖励、LoRA 和本地评分都是明确的重实现选择。默认对照实验使用 contrast 教师。训练好的 MedEyes 权重、原始专家轨迹和跨数据集评测协议仍未验证。本入口不会冒充这些资产；即使训练跑完，也必须以实际逐题结果报告差值。


## 用官方 MedPLIB 生成分割掩码

共享目录中的 `MedPLIB-7b-2e` 来自 `Huangxs/MedPLIB-7b-2e` 的 `4720f90b5b38e18cf869c4d62815e5388bbc4e8d`。三个 safetensors 分片按上游 SHA-256 校验。视觉编码器来自同一检查点。包内对应源码在 `third_party/MedPLIB-release`，版本为 `3fc2b929ae8b0665def89870e157fb606ee728d3`。

从 MedEyes 仓库根目录运行。主进程使用上文的 Qwen 环境。将 `MEDPLIB_PYTHON` 设置为安装了 CUDA PyTorch 2.5.1、torchvision 0.20.1、Transformers 4.31.0、DeepSpeed 0.16.3、sentencepiece、accelerate、opencv-python、einops 和官方推理依赖的 Python。本次节点的路径如下。

```bash
R="$(pwd)/../MedEyes_repro"
export MEDPLIB_PYTHON=$PWD/.venv-medplib/bin/python
export MEDPLIB_CHECKPOINT="$R/MedPLIB-7b-2e"
python -m repro.medplib --source "$PWD/third_party/MedPLIB-release" --checkpoint "$MEDPLIB_CHECKPOINT" \
    --image "$R/vqa-rad/images/2a1a2a41942e7908752cce34c3e122d56a329e47b3046ed63f85cfa353210f56.png" \
    --segment-prompt 'Can you segment the heart in this chest X-ray?' \
    --question 'Is cardiomegaly shown?' --output "$R/medplib_train93_repeat"
```

单图入口保存同尺寸的 `mask.png`，并在 `result.json` 写入提示词、模型回复、前景像素数、连通区域与 GRN/CVS 轨迹。概率阈值 0.1 与 MedPLIB 发布版评测一致。GRN 扫描按面积排序的连通区域，CVS 按区域前景概率采样，MedPLIB 对选中裁剪和整图分别执行问答。

对 Qwen 训练可使用 `--teacher medplib`，或在运行 `repro/experiment.sh` 时设置 `TEACHER=medplib`。训练按题目调用独立的 MedPLIB 进程，将生成的掩码用于四象限引导，每步记录分割回复和前景像素数。若模型首次只回答文本，再次推理时约束首个输出为分割任务标记 `<SEG>`，像素概率仍由官方分割解码器计算；训练日志的 `medplib_seg_token_requested` 标明是否采用了该约束。测试时仅用重载的 Qwen 策略。输出目录须为新路径。
