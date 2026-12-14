# STOMP · Efficient Self-Supervised Pre-Training in Endoscopy

[Paper](https://papers.miccai.org/miccai-2026-sat/paper/CaPTion_006.pdf) · [Pretrained weights](docs/stomp-pretrained.md) · [Datasets](data/README.md)

[STOMP](ssl_space/methods/stomp.py) (Semantic Token-dropping Masked Pre-training)
learns from unlabeled endoscopy videos. The student drops 80% of patch tokens
from each global view before encoding. It learns to match the teacher across
views and predict which prototype the teacher assigns to each masked patch.

This repository includes STOMP pretraining and PolypDiag classification

## Pretraining efficiency

All three methods used a ViT-B encoder, a batch size of 8 and mixed FP16 precision
on an NVIDIA A100 80 GB.

| Method | Time/step | Peak GPU memory | FLOPs/step |
| --- | ---: | ---: | ---: |
| Endo-FM | 1.38 s | 35.8 GiB | 50.4 T |
| M²CRL | 2.29 s | 67.7 GiB | 91.4 T |
| **STOMP** | 0.70 s | 20.6 GiB | 30.1 T |


## Downstream results

[Table 1 of the paper](https://papers.miccai.org/miccai-2026-sat/paper/CaPTion_006.pdf#page=7)

| Method | PolypDiag CLS F1 (%) | CVC-12k SEG Dice (%) | KUMC DET F1 (%) |
| --- | ---: | ---: | ---: |
| Endo-FM | 90.7 ± 0.4 | 73.9 ± 1.2 | 84.1 ± 1.3 |
| M²CRL | 94.2 ± 0.7 | 81.4 ± 0.8 | 86.3 ± 0.8 |
| **STOMP** | 96.5 ± 0.8 | 84.0 ± 0.2 | 86.1 ± 1.1 |


## Installation

Use Linux, Python 3.12 and an NVIDIA GPU. Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/)
with CUDA and NCCL support, then run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Pretraining

Prepare the [pretraining clips](data/README.md#pretraining) and save the
[SVT Kinetics-400 initialization](https://github.com/kahnchana/svt/releases/tag/v1.0)
at `pretrained_weights/kinetics400/kinetics400_vitb_ssl.pth`.

```bash
torchrun --standalone --nproc_per_node=1 \
  -m drivers.pretrain.main_pretrain \
  --fname configs/methods/stomp/main.yaml
```

The [default configuration](configs/methods/stomp/main.yaml) uses 12 clips per
GPU and scales the learning rate with the global batch size. After 30 epochs,
the final checkpoint is saved to `exps/stomp/stomp_<id>/models/model_final_ep30.pth`.

## PolypDiag fine-tuning

Prepare the [PolypDiag videos and splits](data/README.md#polypdiag).
Download the [STOMP checkpoint](https://github.com/NilleSnille/STOMP/releases/download/stomp-ep30/model_final_ep30.pth)
and save it at `exps/stomp/pretrained/models/model_final_ep30.pth`.
The default configuration loads it automatically.

```bash
torchrun --standalone --nproc_per_node=1 \
  -m drivers.downstream.polypdiag.main_eval_polypdiag \
  --fname configs/methods_eval/polypdiag/stomp/finetune.yaml
```

To use your own pretraining run, set `method_eval.pretrain_dir` in
[finetune.yaml](configs/methods_eval/polypdiag/stomp/finetune.yaml) to
`exps/stomp/stomp_<id>`.

Fine-tuning runs for 20 epochs per seed (0, 1 and 2). The results file
`<pretrain_dir>/polypdiag/finetuned/<id>/logs/test_result.csv` reports
clip-level binary F1 (`f1_binary`) across the three seeds.

## KUMC detection and CVC-12k segmentation

For STFT lesion detection on KUMC and TransUNet polyp segmentation on CVC-12k,
see the fine-tuning instructions in [Endo-FM](https://github.com/med-air/Endo-FM#downstream-fine-tuning)
and [M²CRL](https://github.com/MLMIP/MMCRL#fine-tuning).
