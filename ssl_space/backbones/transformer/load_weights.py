from typing import Tuple, Dict, Any
import re
import torch
import torch.nn as nn

def load_weights_dst(network: nn.Module, **kwargs):

    pretrain_method: str = kwargs.get('pretrain_method', None)
    path: str = kwargs.get('path', None)
    
    if pretrain_method is None:
        raise ValueError("Provide pretraining method, not None")
    
    if path is None:
        raise ValueError("Provide the path for pretraining weights")
    
    if pretrain_method.lower() == "generic":
        return _load_generic_dst(network, pretrain_method, path)

    if pretrain_method.lower() == "endofm":
        return _load_endofm_dst(network, pretrain_method, path)
    
    if pretrain_method.lower() == "mmcrl":
        return _load_mmcrl_dst(network, pretrain_method, path)
    
    if pretrain_method.lower() == "kinetics400":
        return _load_kinetics400_dst(network, pretrain_method, path)

    raise ValueError(f"{pretrain_method} not a known pretraining method to load from.")

def load_weights_masked_dst(network: nn.Module, **kwargs):

    ALLOWED_MISSING = {'masked_embed'}

    pretrain_method: str = kwargs.get('pretrain_method', None)
    path: str = kwargs.get('path', None)
    
    if pretrain_method is None:
        raise ValueError("Provide pretraining method, not None")
    
    if path is None:
        raise ValueError("Provide the path for pretraining weights")
    
    if pretrain_method.lower() == "generic":
        return _load_generic_masked_dst(network, pretrain_method, path)
    
    if pretrain_method.lower() == "kinetics400":
        return _load_kinetics400_masked_dst(network, pretrain_method, path, allowed_missing=ALLOWED_MISSING)

    raise ValueError(f"{pretrain_method} not a known pretraining method to load from.")

def _load_generic_dst(network: nn.Module, pretrain_method: str, path: str):
    ckpt: Dict[str, Any] = torch.load(path, map_location='cpu')['model_state_dict']
    ckpt_backbone, ckpt_momentum = {}, {}
    for k, v in ckpt.items():
        if k.endswith(".masked_embed") or k == "masked_embed":
            print("Not loading masked embeds into DST - if you need them, load a masked DST.")
            continue
        
        if k.startswith('momentum_backbone.'): ckpt_momentum[k[len('momentum_backbone.'):]] = v
        elif k.startswith('backbone.'): ckpt_backbone[k[len('backbone.'):]] = v
        else: print(f'unknown parameter group {k}')
    
    if ckpt_momentum:
        print("loading from momentum backbone...")
        msg = network.load_state_dict(ckpt_momentum, strict=True)
    elif ckpt_backbone:
        print("loading from backbone...")
        msg = network.load_state_dict(ckpt_backbone, strict=True)
    else:
        raise ValueError(f"No compatible weights found in checkpoint: {path}")
    print(f"Weights loaded from ({pretrain_method}|{path}) with msg: {msg}")
    return network

def _load_endofm_dst(network: nn.Module, pretrain_method: str, path: str):
    ckpt: Dict[str, Any] = torch.load(path, map_location='cpu')
    assert 'teacher' in ckpt, f"Teacher weights in ckpt from {path} not found."
    ckpt = ckpt['teacher']

    mapped_ckpt = {}

    for k, v in ckpt.items():
        # remove backbone prefix.
        if k.startswith('backbone.'): k = k[len('backbone.'):]
        if k.startswith('head.'): continue

        # top-level renaming:
        if k == "cls_token": k = "cls_tokens"
        elif k == "pos_embed": k = "pos_embeds"
        elif k == "time_embed": k = "time_embeds"

        # rename space attention from attn -> space attn
        k = re.sub(r'^blocks\.(\d+)\.attn\.', r'blocks.\1.space_attn.', k)
        mapped_ckpt[k] = v

    msg = network.load_state_dict(mapped_ckpt, strict=True)
    print(f"Weights loaded from ({pretrain_method}|{path}) with msg: {msg}")
    return network

def _load_mmcrl_dst(network: nn.Module, pretrain_method: str, path: str):
    ckpt: Dict[str, Any] = torch.load(path, map_location='cpu')
    assert 'teacher' in ckpt, f"Teacher weights in ckpt from {path} not found."
    ckpt = ckpt['teacher']

    mapped_ckpt = {}

    for k, v in ckpt.items():
        # remove backbone prefix.
        if k.startswith('backbone.'): k = k[len('backbone.'):]
        if k.startswith('head.'): continue
        # top-level renaming:
        if k == "masked_embed": 
            print(f"Skipping masked embed '{k}' when loading DST. If you need them use, use a MASKED DST")
            continue
        if k.startswith("decoder"):
            print(f"Skipping decoder param '{k}' when loading DST. If you need the decoder, extract it and create a separate module.")
            continue
        if k == "cls_token": k = "cls_tokens"
        elif k == "pos_embed": k = "pos_embeds"
        elif k == "time_embed": k = "time_embeds"

        # rename space attention from attn -> space attn
        k = re.sub(r'^blocks\.(\d+)\.attn\.', r'blocks.\1.space_attn.', k)
        mapped_ckpt[k] = v

    msg = network.load_state_dict(mapped_ckpt, strict=True)
    print(f"Weights loaded from ({pretrain_method}|{path}) with msg: {msg}")
    return network

def _load_kinetics400_dst(network: nn.Module, pretrain_method: str, path: str):
    ckpt: Dict[str, Any] = torch.load(path, map_location="cpu")
    mapped_ckpt = {}

    for k, v in ckpt.items():
        if k.startswith('backbone.'): k = k[len('backbone.'):]
        if k.startswith('head.'): continue
        # top-level renaming
        if k == "cls_token": k = "cls_tokens"
        elif k == "pos_embed": k = "pos_embeds"
        elif k == "time_embed": k = "time_embeds"
        # rename space attention from attn -> space attn
        k = re.sub(r'^blocks\.(\d+)\.attn\.', r'blocks.\1.space_attn.', k)
        mapped_ckpt[k] = v

    msg = network.load_state_dict(mapped_ckpt, strict=True)
    print(f"Weights loaded from ({pretrain_method}|{path}) with msg: {msg}")
    return network

def _load_generic_masked_dst(network: nn.Module, pretrain_method: str, path: str):
    ckpt: Dict[str, Any] = torch.load(path, map_location='cpu')['model_state_dict']
    ckpt_backbone, ckpt_momentum = {}, {}
    for k, v in ckpt.items():
        if k.startswith('momentum_backbone.'): ckpt_momentum[k[len('momentum_backbone.'):]] = v
        elif k.startswith('backbone.'): ckpt_backbone[k[len('backbone.'):]] = v
        else: print(f'unknown parameter group {k}')
    
    if ckpt_momentum:
        print("loading from momentum backbone...")
        msg = network.load_state_dict(ckpt_momentum, strict=True) # we assume a generic checkpoint has all needed keys
    elif ckpt_backbone:
        print("loading from backbone...")
        msg = network.load_state_dict(ckpt_backbone, strict=True) # we assume a generic checkpoint has all needed keys
    else:
        raise ValueError(f"No compatible weights found in checkpoint: {path}")
    print(f"Weights loaded from ({pretrain_method}|{path}), with msg: {msg}")
    return network

def _load_kinetics400_masked_dst(network: nn.Module, pretrain_method: str, path: str, allowed_missing: set):
    ckpt: Dict[str, torch.Tensor] = torch.load(path, map_location="cpu")
    mapped_ckpt: Dict[str, torch.Tensor] = {}

    # --- Map checkpoint keys ---------------------------------------------------
    for k, v in ckpt.items():

        # strip prefixes
        if k.startswith('backbone.'):
            k = k[len('backbone.'):]
        if k.startswith('head.'):
            continue  # dropped, but reported later

        # top-level renames
        if k == "cls_token":
            k = "cls_tokens"
        elif k == "pos_embed":
            k = "pos_embeds"
        elif k == "time_embed":
            k = "time_embeds"

        # rename spatial attention
        k = re.sub(r'^blocks\.(\d+)\.attn\.', r'blocks.\1.space_attn.', k)

        mapped_ckpt[k] = v

    # --- Apply weights to the model -------------------------------------------
    target_sd: Dict[str, torch.Tensor] = network.state_dict()
    dropped_keys = set()
    used_keys = set()

    for k, v in mapped_ckpt.items():
        if k in target_sd:
            if target_sd[k].shape == v.shape:
                target_sd[k] = v
                used_keys.add(k)
            else:
                raise ValueError(
                    f"Shape mismatch for '{k}': expected {target_sd[k].shape}, got {v.shape}"
                )
        else:
            dropped_keys.add(k)

    # --- Compute missing keys ---------------------------------------------------
    model_keys = set(target_sd.keys())
    ckpt_keys = set(mapped_ckpt.keys())

    missing_in_ckpt = model_keys - ckpt_keys
    required_missing = missing_in_ckpt - allowed_missing
    allowed_missing_unloaded = missing_in_ckpt & allowed_missing

    # --- Diagnostics ------------------------------------------------------------
    print("\n================ Weight Loading Diagnostics ================")

    if dropped_keys:
        print("\nDropped checkpoint keys (unused by model):")
        for k in sorted(dropped_keys):
            print("  -", k)
    else:
        print("\nNo dropped keys.")

    if required_missing:
        print("\nRequired model parameters NOT initialized by checkpoint:")
        for k in sorted(required_missing):
            print("  -", k)
    else:
        print("\nAll required model parameters were initialized.")

    if allowed_missing_unloaded:
        print("\nAllowed-missing model parameters not loaded (expected):")
        for k in sorted(allowed_missing_unloaded):
            print("  -", k)
    else:
        print("\nAll allowed-missing parameters were loaded.")

    print("\n============================================================\n")

    # Error if required parameters missing
    if required_missing:
        raise ValueError(f"Missing required pretrained keys: {required_missing}")

    # --- Final load ------------------------------------------------------------
    msg = network.load_state_dict(target_sd, strict=True)
    print(f"Weights loaded from {pretrain_method} | {path}")
    print(f"load_state_dict message: {msg}")

    return network