# STOMP pretrained weights

The [STOMP pretraining configuration](../configs/methods/stomp/main.yaml)
matches the settings used to train this ViT-B checkpoint for 30 epochs.

The checkpoint contains the student, momentum teacher and decoder.
The full model loads with `strict=True` using
`checkpoint["model_state_dict"]`. PolypDiag fine-tuning uses the teacher
encoder and trains a new classifier.

## Use the checkpoint

From the repository root, download the [epoch 30 checkpoint](https://github.com/NilleSnille/STOMP/releases/tag/stomp-ep30)
(1.20 GB) to the default location and verify its checksum.

```bash
curl -fL --create-dirs -o exps/stomp/pretrained/models/model_final_ep30.pth \
  https://github.com/NilleSnille/STOMP/releases/download/stomp-ep30/model_final_ep30.pth
sha256sum exps/stomp/pretrained/models/model_final_ep30.pth
```

Expected SHA-256

```text
61c84923c08140db54de04a4ba5c516e9f31d6b75198693b843c385d283f3433
```

Run [PolypDiag fine-tuning](../README.md#polypdiag-fine-tuning) with the default
configuration. The loader prints `unknown parameter group` for weights outside
the encoder. Look for `All keys matched successfully` to confirm the encoder loaded.
