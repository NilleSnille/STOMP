from typing import Tuple, List, Any
from torch.utils.data import Dataset

import torch

class BaseDataset(Dataset):
    def __init__(self, transform=None, target_transform=None):
        self.transform = transform
        self.target_transform = target_transform
    
    def __len__(self):
        raise NotImplementedError("Subclasses must implement __len__")
    
    def __getitem__(self, index):
        raise NotImplementedError("Subclasses must implement __get_item__")
    
    def do_transform(self, img, target) -> Tuple[List[torch.Tensor],Any]:
        if self.transform: img = self.transform(img)
        if self.target_transform: target = self.target_transform(target)
        return img, target
