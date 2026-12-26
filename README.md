# MedEyes: Learning Dynamic Visual Focus for Medical Progressive Diagnosis

**Accepted at AAAI 2026** · [Proceedings](https://doi.org/10.1609/aaai.v40i16.38401) · [arXiv](https://arxiv.org/abs/2511.22018)

Chunzheng Zhu, Yangfang Lin, Shen Chen, Yijun Wang, Jianxin Lin

⭐ If you find MedEyes useful, please consider giving us a star! For questions and discussions, [open an issue](https://github.com/zhcz328/MedEyes/issues).

## 🌟 Abstract

Accurate medical diagnosis often involves progressive visual focusing and iterative reasoning, characteristics commonly observed in clinical workflows. While recent vision-language models demonstrate promising chain-of-thought (CoT) reasoning capabilities via reinforcement learning with verifiable rewards (RLVR), their purely on-policy learning paradigm tends to reinforce superficially coherent but clinically inaccurate reasoning paths. We propose MedEyes, a novel reinforcement learning framework that dynamically models clinician-style diagnostic reasoning by progressively attending to and interpreting relevant medical image regions. By incorporating off-policy expert guidance, MedEyes converts expert visual search trajectories into structured external behavioral signals, guiding the model toward clinically aligned visual reasoning. We design the Gaze-guided Reasoning Navigator (GRN) to emulate the diagnostic process through a dual-mode exploration strategy, scanning for systematic abnormality localization and drilling for detailed regional analysis. To balance expert imitation and autonomous discovery, we introduce the Confidence Value Sampler (CVS), which employs nucleus sampling and adaptive termination to create diverse yet credible exploration paths. Finally, the dual-stream GRPO optimization framework decouples on-policy and off-policy learning signals, mitigating reward assimilation and entropy collapse. Experiments demonstrate that MedEyes achieves an average performance improvement of +8.5pp across multiple medical VQA benchmarks, validating MedEyes's potential in building trustworthy medical AI systems.

![MedEyes architecture showing the visual search process and dual-stream optimization](Figure/medeyes.jpg)

## 📋 Requirements

The [VQA-RAD reproduction](repro/experiment.sh) uses Qwen2.5-VL-3B-Instruct with two choices of visual guidance. You can run the contrast experiment with Qwen alone. The MedPLIB experiment adds a segmentation teacher that runs in a separate Python environment.

- Linux, Bash and Python 3.11
- PyTorch 2.5.1 and torchvision 0.20.1
- An NVIDIA GPU for the full experiments. The reported runs used an A800 with 80 GB of memory.
- At least 40 GB for the model and dataset files, plus space for environments, caches and outputs

## 🚀 Installation

### Main environment

Run all commands from the repository root. The examples use CUDA 12.4. Select matching PyTorch wheels for your system.

```bash
git clone https://github.com/zhcz328/MedEyes.git
cd MedEyes
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Run the offline tests before downloading any weights.

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q repro
```

### MedPLIB environment

Skip this step for contrast guidance. MedPLIB and Qwen require different versions of Transformers. Keep the main environment active and point the teacher subprocess to its own interpreter.

```bash
python3.11 -m venv .venv-medplib
export MEDPLIB_PYTHON="$PWD/.venv-medplib/bin/python"
"$MEDPLIB_PYTHON" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
"$MEDPLIB_PYTHON" -m pip install -r repro/requirements-medplib.txt
```

## 📊 Datasets and Models

### VQA-RAD and Qwen2.5-VL

The commands below pin the revisions of [VQA-RAD](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) and [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Set the environment variables again when starting a new shell. Reuse an existing converted dataset by skipping the conversion command.

```bash
export R="$(pwd)/../MedEyes_repro"
mkdir -p "$R"
export MODEL="$R/Qwen2.5-VL-3B-Instruct"
export DATA="$R/vqa-rad"
export MEDPLIB_CHECKPOINT="$R/MedPLIB-7b-2e"
export MEDPLIB_PYTHON="$PWD/.venv-medplib/bin/python"

hf download Qwen/Qwen2.5-VL-3B-Instruct \
  --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --local-dir "$MODEL"
python -m repro.data --repo flaviagiammarino/vqa-rad \
  --revision bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9 --output "$DATA"
```

The converter writes `images/`, `train.json`, `test.json` and `source.json` to `$DATA`. The published split contains 1,793 training questions and 451 test questions. It splits by question, with 202 images shared between the two sets.

### MedPLIB teacher

For MedPLIB guidance, download the [checkpoint](https://huggingface.co/Huangxs/MedPLIB-7b-2e) and [CLIP configuration](https://huggingface.co/openai/clip-vit-large-patch14-336). The preparation script builds the index for the three weight shards and extracts the vision tower from the checkpoint.

```bash
hf download Huangxs/MedPLIB-7b-2e \
  --revision 4720f90b5b38e18cf869c4d62815e5388bbc4e8d \
  --include '*.safetensors' '*.json' 'tokenizer.model' --local-dir "$MEDPLIB_CHECKPOINT"
hf download openai/clip-vit-large-patch14-336 config.json preprocessor_config.json \
  --revision ce19dc912ca5cd21c8a653c79e251e808ccabcd1 \
  --local-dir "$MEDPLIB_CHECKPOINT/clip-vit-large-patch14-336"
python -m repro.prepare_medplib "$MEDPLIB_CHECKPOINT"
```

## 🔧 Training

Each command evaluates the base model, trains a LoRA adapter for one epoch, saves and reloads it, then evaluates on the same test split. Use a fresh output directory for every run. The commands run sequentially on one GPU.

```bash
CUDA_VISIBLE_DEVICES=0 TEACHER=medplib bash repro/experiment.sh "$MODEL" "$DATA" "$R/run_medplib"
CUDA_VISIBLE_DEVICES=0 TEACHER=contrast bash repro/experiment.sh "$MODEL" "$DATA" "$R/run_contrast"
```

Both runs use four image quadrants and the same decoding budget. During training, MedPLIB supplies question-conditioned masks, while contrast guidance scores local image contrast. At evaluation time, Qwen selects regions independently.

## 📈 Evaluation

```bash
cat "$R/run_medplib/comparison.json" "$R/run_contrast/comparison.json"
```

The table reports the VQA-RAD reproduction with seed 42. The baseline uses the same Qwen model and decoding settings before training. The paper's 8.5 percentage point gain in the abstract is an average across multiple benchmarks.

| Guidance | Correct | Normalized exact match | Change vs. baseline |
|---|---:|---:|---:|
| Baseline | 227/451 | 50.33% | — |
| Contrast | 234/451 | 51.88% | +1.55 pp |
| MedPLIB | **245/451** | **54.32%** | **+3.99 pp** |

Each run saves the accuracy change in percentage points as `delta_pp` in `comparison.json`. Inspect `train/steps.jsonl` for training logs and compare `baseline/predictions.jsonl` with `trained/predictions.jsonl` for individual answers.

## 🎯 Demo

Generate a heart segmentation mask for a VQA-RAD training image and overlay it on the original image.

```bash
IMG="$DATA/images/2a1a2a41942e7908752cce34c3e122d56a329e47b3046ed63f85cfa353210f56.png"
CUDA_VISIBLE_DEVICES=0 python -m repro.medplib \
  --source "$PWD/third_party/MedPLIB-release" --checkpoint "$MEDPLIB_CHECKPOINT" \
  --image "$IMG" --segment-prompt 'Can you segment the heart in this chest X-ray?' \
  --question 'Is cardiomegaly shown?' --output "$R/mask_demo"
python -m repro.overlay_mask "$IMG" "$R/mask_demo/mask.png" "$R/mask_demo/overlay.png"
```

The output directory contains the full-resolution `mask.png`, a teal foreground overlay in `overlay.png`, and the prompt, response, region and search trajectory in `result.json`.

## 📖 Architecture

- **[Gaze-guided Reasoning Navigator (GRN)](models/grn.py)** scans candidate regions, then examines the selected region in detail.
- **[Confidence Value Sampler (CVS)](models/cvs.py)** samples candidate regions using nucleus sampling and stops the search when confidence reaches the threshold or the search budget runs out.
- **[Dual-stream GRPO](repro/run.py)** separates the learning signals from the model's own trajectories and the teacher-guided trajectories.

## 📝 Citation

```bibtex
@inproceedings{zhu2026medeyes,
  title     = {MedEyes: Learning Dynamic Visual Focus for Medical Progressive Diagnosis},
  author    = {Zhu, Chunzheng and Lin, Yangfang and Chen, Shen and Wang, Yijun and Lin, Jianxin},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {16},
  pages     = {13916--13924},
  year      = {2026},
  doi       = {10.1609/aaai.v40i16.38401}
}
```

## 🤝 Acknowledgments

MedEyes builds on [MedPLIB](https://github.com/ShawnHuang497/MedPLIB) and [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL). The [bundled MedPLIB code](third_party/MedPLIB-release) includes its [license](third_party/MedPLIB-release/LICENSE) and [upstream revision](third_party/MedPLIB-release/UPSTREAM_REVISION).

## Code Structure

| Path | Purpose |
|---|---|
| [repro/experiment.sh](repro/experiment.sh) | Run the baseline, train, reload the adapter and compare results |
| [repro/data.py](repro/data.py) | Convert datasets and validate question splits |
| [repro/run.py](repro/run.py) and [repro/policy.py](repro/policy.py) | Train with dual-stream GRPO and evaluate Qwen2.5-VL |
| [repro/regions.py](repro/regions.py) | Inspect scan and drill trajectories without loading Qwen |
| [repro/medplib.py](repro/medplib.py) and [repro/overlay_mask.py](repro/overlay_mask.py) | Generate and visualize segmentation masks |
| [models/](models/) | GRN, CVS, region guidance and model wrappers |
| [third_party/](third_party/) | MedPLIB teacher source and license |
| [configs/](configs/) | Settings for the original model interface |

The VQA-RAD pipeline takes its settings from [the experiment script](repro/experiment.sh) and [command-line arguments](repro/run.py). The YAML files are for the original model interface.
