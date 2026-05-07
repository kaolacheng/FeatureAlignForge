# FeatureAlignForge

A large language model distillation and training framework based on feature alignment, supporting multi-GPU distributed training, custom Triton kernels, and comprehensive monitoring & evaluation.

## Overview

FeatureAlignForge implements an efficient knowledge distillation scheme that aligns multiple intermediate features (Attention maps, MLP intermediate features) and output logits from a large teacher LLM with a smaller student model. Key features include:

- **Multi-layer Feature Cosine Similarity Alignment** — Projects Attention and MLP intermediate representations then computes cosine similarity for fine-grained feature distillation
- **Token-level KL + CE Joint Optimization** — Knowledge distillation based on Top-k token distributions
- **Custom Triton Kernels** — `sparse_index_matmul` and `fused_matmul_cosine` significantly reduce memory usage and accelerate computation
- **Multi-GPU Distributed Training** — Layers grouped by device, automatic tensor migration across GPUs
- **Complete Monitoring & Evaluation** — MMLU benchmark, training metrics visualization

## Core Components

| Module | Description |
|--------|-------------|
| `src/trainer/Trainer.py` | Main trainer: Teacher-Student distillation logic, training loop, evaluation |
| `src/model_loader/Costom_Model.py` | Student model definition (custom Qwen3-based implementation) |
| `src/model_loader/Qwen3_Model.py` | Teacher model loading and configuration |
| `src/kernel/SparseIndexMatmul.py` | Triton sparse matrix multiplication kernel for Top-k token selection |
| `src/kernel/fuse_matmul_cosine.py` | Triton fused matmul + cosine similarity computation kernel |
| `src/config/Config.py` | Training configuration and hyperparameter management |
| `src/data_loader/` | Dataset loaders (Z1_1M, DSR1SFT) |
| `src/monitor/Monitor.py` | Training monitoring and metrics recording |
| `src/web_ui/Gradio.py` | Web UI interface |

## Quick Start

### Requirements

- Python >= 3.10
- PyTorch >= 2.0 (with CUDA)
- Triton >= 2.0
- transformers

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cuda_version
pip install triton transformers tqdm gradio
```

### Training

```python
from src.trainer.Trainer import trainer

trainer_test = trainer()
trainer_test.load_teacher()          # Load teacher model (Qwen3)
v, emb_w = trainer_test.trans_embedding_pca()  # PCA embedding dimensionality reduction
trainer_test.init_student(v=v, compressed=emb_w)  # Initialize student model
trainer_test.load_data()             # Load training data
trainer_test.train()                 # Start distillation training
```

### Evaluation

```python
from src.tool.test_generation import test

test_test = test()
test_test.load_teacher()
v, emb_w = test_test.trans_embedding_pca()
# Evaluate distillation quality on validation set
```

## Core Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `student_hidden_dim` | Student model hidden dimension | — |
| `student_Qheads` | Student model attention heads | — |
| `mask_ratio` | Token masking ratio (0=full, 1=sparse) | 0.5 |
| `temperature` | Distillation temperature | 1.0 |
| `learning_rate` | Learning rate | — |
| `optimizer` | Optimizer type (`adamw` / `fuson`) | `adamw` |

Full parameter list in `src/config/Config.py`.

## Triton Custom Kernels

### SparseIndexMatmul

Sparse Top-k token selection matrix multiplication, replacing traditional Gather operations:

```python
from src.kernel.SparseIndexMatmul import sparse_index_matmul_lib

# s: [B*S, D], embed: [V, D], topk_idx: [B*S, K]
result = sparse_index_matmul_lib(s, embed, topk_idx)  # [B*S, K]
```

Benefit: Eliminates intermediate tensor creation, reducing memory usage by orders of magnitude.

### FusedMatmulCosine

Fused matrix multiplication with cosine similarity computation:

```python
from src.kernel.fuse_matmul_cosine import fused_matmul_cosine

# Compute cos(s_mid @ proj, t_mi)
similarity = fused_matmul_cosine(s_mid, t_mi, proj, save_m=False)
```

Benefit: Single-pass `matmul -> normalize -> dot` computation, reducing memory bandwidth consumption.

## Training Metrics

| Metric | Description |
|--------|-------------|
| `kl_div` | KL divergence (distribution alignment) |
| `top1_acc` | Top-1 prediction accuracy |
| `top5_acc` | Top-5 retention rate |
| `top20_retention` | Top-20 retention rate |
| `logits_cos` | Logits cosine similarity |
| `attn_cos_sim` | Attention map cosine similarity |
| `mlp_cos_sim` | MLP intermediate cosine similarity |

## MMLU Evaluation Results

MMLU evaluation results for multiple models are stored in the `mmlu/` directory:

- `qwen3_180M_fp8kv_it.json` — Base distillation
- `qwen3_180M_fp8kv_think-M.json` — Think mode + multilingual adaptation
- `qwen3_600M_fp8kv_think.json` — Larger-scale distillation results

## GPU Memory Monitoring

Built-in `print_gpu_memory_topk()` method for grouped GPU memory statistics:

```python
trainer_test.print_gpu_memory_topk(k=20)
# Outputs tensor shapes, types, memory usage and registration names
```

## Project Structure

```
FeatureAlignForge/
├── main.py                          # Training entry point
├── bench_sparse_matmul.py           # Benchmark script
├── readme.md                        # Project documentation
│
├── src/
│   ├── trainer/                     # Trainer core
│   │   └── Trainer.py
│   ├── model_loader/               # Model definitions and loading
│   │   ├── Costom_Model.py         # Student model
│   │   ├── Qwen3_Model.py          # Teacher model
│   │   └── Engram_Model.py
│   ├── kernel/                     # Triton Custom Kernels
│   │   ├── SparseIndexMatmul.py
│   │   └── fuse_matmul_cosine.py
│   ├── config/                    # Configuration management
│   │   └── Config.py
│   ├── data_loader/              # Data loaders
│   │   ├── Z1_1M_Loader.py
│   │   └── Dsr1sft_Loader.py
│   ├── monitor/                  # Monitoring module
│   │   └── Monitor.py
│   └── web_ui/                   # Web UI
│       └── Gradio.py
│
├── cache/                         # Cached weights and logs
├── mmlu/                          # MMLU evaluation results
├── monitor_data/                  # Training monitoring data
└── resouse/                       # Resource files (models, data)
```

## Dependencies & Attribution

### Teacher Model

This project uses **Qwen3** as the teacher model for distillation. Please refer to:

```bibtex
@misc{qwen3technicalreport,
  title={Qwen3 Technical Report},
  author={Qwen Team},
  year={2025},
  eprint={2505.09388},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2505.09388},
}
```

### Training Datasets

This project uses two datasets:

**R1 SFT Dataset** (`distill_r1_110k_sft.jsonl`):

```bibtex
@misc{Chinese-Data-Distill-From-R1,
  author = {Cong Liu, Zhong Wang, ShengYu Shen, Jialiang Peng, Xiaoli Zhang, ZhenDong Du, YaFang Wang},
  title = {The Chinese dataset distilled from DeepSeek-R1-671b},
  year = {2025},
  publisher = {HuggingFace},
  howpublished = {\url{https://huggingface.co/datasets/Congliu/Chinese-DeepSeek-R1-Distill-data-110k}},
}
```

**Z1_1M Dataset**:

```bibtex
@misc{z1-1m-dataset,
  author = {SnifferCaptain},
  title = {z1-1m},
  year = {2025},
  publisher = {ModelScope},
  howpublished = {\url{https://www.modelscope.cn/datasets/SnifferCaptain/z1-1m}},
}
```

## License

This project is licensed under the **Apache License 2.0**.

```text
Copyright 2025 kaolacheng

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
