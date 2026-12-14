# STOMP pretrained weights

The [STOMP pretraining configuration](../configs/methods/stomp/main.yaml)
matches the settings used to train this ViT-B checkpoint for 30 epochs.

The checkpoint contains the student, momentum teacher and decoder.
The full model loads with `strict=True` using
`checkpoint["model_state_dict"]`. PolypDiag fine-tuning uses the teacher
encoder and trains a new classifier.

## Use the checkpoint

Check [STOMP releases](https://github.com/NilleSnille/STOMP/releases) for
`model_final_ep30.pth` (1.20 GB). 

Save it at `exps/stomp/paper/models/model_final_ep30.pth` and verify the download
from the repository root.
```bash
sha256sum exps/stomp/paper/models/model_final_ep30.pth
```

Expected SHA-256

```text
61c84923c08140db54de04a4ba5c516e9f31d6b75198693b843c385d283f3433
```

For PolypDiag, set `method_eval.pretrain_dir` to `exps/stomp/paper` in
[finetune.yaml](../configs/methods_eval/polypdiag/stomp/finetune.yaml). 

The loader prints `unknown parameter group` for weights outside the encoder (this is intentional). Look for `All keys matched successfully` to confirm that the encoder loaded.
