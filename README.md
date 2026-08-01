# monai_DGX_GB10

MONAI 醫學影像 AI 在 DGX GB10 上的部署。

## 程式功能說明

| 腳本 | 功能 |
|---|---|
| `monai_synthetic_seg_example.py` | MONAI 合成影像分割範例 |
| `monai_slurm.sh` | Slurm 提交腳本 |
| `monai_slurm_sm121.sh` | SM121 架構優化提交 |

## 依賴環境

| 項目 | 需求 |
|---|---|
| Python | 3.x + MONAI, PyTorch |
| GPU | NVIDIA GB10 (DGX Spark) |

## AI Agent 操控指南

```
任務: 執行醫學影像分割
步驟:
1. sbatch monai_slurm.sh 提交訓練
2. python monai_synthetic_seg_example.py 本地執行
```
