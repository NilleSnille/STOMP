import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

polypdiag_root = Path(__file__).resolve().parents[2] / "data" / "downstream" / "polypdiag"
anno_dir = polypdiag_root / "splits"
train_path = os.path.join(anno_dir, "train.txt")

fold_anno_dir = polypdiag_root / "splits_folded"
os.makedirs(fold_anno_dir, exist_ok=True)

train_df = pd.read_csv(
    train_path,
    header=None,
    names=["path","label"],
    sep=",",
    lineterminator="\n",
    dtype={"path":str,"label":int}
)
assert list(train_df.columns) == ["path","label"]

y = train_df["label"].to_numpy()
idx = np.arange(len(train_df))

K = 5
# Guard: each class must have at least K samples
vc = train_df["label"].value_counts()
assert (vc >= K).all(), f"Each class must have ≥ {K} samples, got counts: {vc.to_dict()}"

skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)

val_indices_all = []

for i, (train_idx, val_idx) in enumerate(skf.split(idx, y), start=1):
    folded_train_path = os.path.join(fold_anno_dir, f"train_fold{i}.txt")
    folded_val_path   = os.path.join(fold_anno_dir, f"val_fold{i}.txt")

    folded_train_df = train_df.iloc[train_idx].reset_index(drop=True)
    folded_val_df   = train_df.iloc[val_idx].reset_index(drop=True)

    folded_train_df.to_csv(folded_train_path, header=False, index=False, sep=",", lineterminator="\n")
    folded_val_df.to_csv( folded_val_path,   header=False, index=False, sep=",", lineterminator="\n")

    tc = folded_train_df["label"].value_counts().to_dict()
    vc = folded_val_df["label"].value_counts().to_dict()
    print(f"Fold {i}: train {tc} | val {vc} | sizes: {len(folded_train_df)}/{len(folded_val_df)}")

    val_indices_all.append(val_idx)

# Coverage audit
all_val = np.concatenate(val_indices_all)
N = len(idx)
counts = np.bincount(all_val, minlength=N)

missing = np.where(counts == 0)[0]
duplicated = np.where(counts > 1)[0]

print("\n[Coverage across folds]")
print(f"  Total items: {N}")
print(f"  Covered in some val fold: {(counts>0).sum()} ({(counts>0).mean()*100:.2f}%)")
print(f"  Never validated (count==0): {len(missing)}")
if len(missing):
    print("   -> first missing indices:", missing[:10].tolist())
print(f"  Validated more than once (count>1): {len(duplicated)}")
if len(duplicated):
    print("   -> duplicated (idx,count):",
          [(int(i), int(counts[i])) for i in duplicated[:10]])

vals, freqs = np.unique(counts, return_counts=True)
print("  Histogram of val appearances {appearances: num_items}:",
      {int(v): int(f) for v, f in zip(vals, freqs)})
