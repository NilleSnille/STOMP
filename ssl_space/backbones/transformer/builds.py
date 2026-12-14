from typing import Dict, Any

from .vits import (
    make_divided_space_time_vit,
)
from .masked_vits import (
    make_masked_divided_space_time_vit,
    make_dropped_divided_space_time_vit,
)

from .decoders import (
    make_decoder_masked_divided_space_time_vit,
)

from .load_weights import (
    load_weights_dst,
    load_weights_masked_dst
)


def dst_vit(method, arch_kwargs: Dict[str, Any], pretrained_kwargs: Dict[str, Any]):
    network = make_divided_space_time_vit(**arch_kwargs)
    if pretrained_kwargs:
        network = load_weights_dst(network, **pretrained_kwargs)
    return network

def masked_dst_vit(method, arch_kwargs: Dict[str, Any], pretrained_kwargs: Dict[str, Any]):
    network = make_masked_divided_space_time_vit(**arch_kwargs)
    if pretrained_kwargs:
        network = load_weights_masked_dst(network, **pretrained_kwargs)
    return network

def dropped_dst_vit(method, arch_kwargs: Dict[str, Any], pretrained_kwargs: Dict[str, Any]):
    network = make_dropped_divided_space_time_vit(**arch_kwargs)
    if pretrained_kwargs:
        network = load_weights_dst(network, **pretrained_kwargs)
    return network

def decoder_masked_dst_vit(method, arch_kwargs: Dict[str,Any], pretrained_kwargs: Dict[str,Any]):
    network = make_decoder_masked_divided_space_time_vit(**arch_kwargs)
    if pretrained_kwargs:
        raise NotImplementedError
    return network


