# Data

Obtain videos and splits separately from [Endo-FM](https://github.com/med-air/Endo-FM#datasets).
Paths start at the repository root.

## PolypDiag

```text
data/downstream/polypdiag/
├── videos/clip_001.mp4
└── splits/
    ├── train.txt
    └── test.txt
```

Keep the original splits. Each row gives a path relative to `videos/` and a
label (`0` or `1`), e.g. `clip_001.mp4,1`. Omit headers.

The optional [fold script](../dataset-curation/polypdiag/make_5_fold_split.py)
uses pandas to split only `train.txt` into five folds under `splits_folded/`.
This can be used for model selection.

## Pretraining

In the headerless [train.csv](pretrain/train.csv), `cholect45,00001.mp4,-1`
points to `data/pretrain/cholect45/00001.mp4`. Use `-1` for every label.
