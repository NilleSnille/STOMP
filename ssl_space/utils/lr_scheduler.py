import math
import warnings
from typing import List, Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


import math
import warnings
from typing import List, Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

class LinearWarmupCosineAnnealingLR(_LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        warmup_start_lr: Optional[float] = None,  # Change to Optional
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        """
        Args:
            optimizer (Optimizer): Wrapped optimizer.
            warmup_epochs (int): Maximum number of iterations for linear warmup
            max_epochs (int): Maximum number of iterations
            warmup_start_lr (float, optional): Learning rate to start the linear warmup. 
                If None and warmup_epochs>0, uses 0.0. If None and warmup_epochs=0, uses base_lrs.
            eta_min (float): Minimum learning rate. Default: 0.
            last_epoch (int): The index of last epoch. Default: -1.
        """
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.eta_min = eta_min
        
        # Handle warmup_start_lr logic properly
        if warmup_start_lr is None:
            if warmup_epochs > 0:
                self.warmup_start_lr = 0.0
            else:
                # No warmup - start from each group's base_lr
                self.warmup_start_lr = None
        else:
            self.warmup_start_lr = warmup_start_lr

        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        """Compute learning rate using chainable form of the scheduler."""
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`.",
                UserWarning,
            )

        # No warmup case - start directly with cosine annealing from base_lrs
        if self.warmup_epochs == 0:
            progress = min(self.last_epoch / self.max_epochs, 1.0)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            
            return [
                self.eta_min + (base_lr - self.eta_min) * cosine_decay
                for base_lr in self.base_lrs
            ]
        
        # With warmup case
        if self.last_epoch == 0:
            return [self.warmup_start_lr] * len(self.base_lrs)
            
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup for each parameter group
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * 
                (self.last_epoch / self.warmup_epochs)
                for base_lr in self.base_lrs
            ]
            
        # Cosine annealing after warmup
        progress = (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
        progress = min(progress, 1.0)
        
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        
        return [
            self.eta_min + (base_lr - self.eta_min) * cosine_decay
            for base_lr in self.base_lrs
        ]

    def _get_closed_form_lr(self) -> List[float]:
        """Closed form solution for when epoch is passed as param to step()"""
        if self.warmup_epochs == 0:
            progress = min(self.last_epoch / self.max_epochs, 1.0)
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            
            return [
                self.eta_min + (base_lr - self.eta_min) * cosine_decay
                for base_lr in self.base_lrs
            ]
        
        if self.last_epoch < self.warmup_epochs:
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * 
                (self.last_epoch / self.warmup_epochs)
                for base_lr in self.base_lrs
            ]
        
        progress = (self.last_epoch - self.warmup_epochs) / (self.max_epochs - self.warmup_epochs)
        progress = min(progress, 1.0)
        
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        
        return [
            self.eta_min + (base_lr - self.eta_min) * cosine_decay
            for base_lr in self.base_lrs
        ]

"""
class LinearWarmupCosineAnnealingLR(_LRScheduler):
    '''Sets the learning rate of each parameter group to follow a linear warmup schedule
        between warmup_start_lr and base_lr followed by a cosine annealing schedule
        between base_lr and eta_min.

    .. warning::
        It is recommended to call :func:`.step()` for :class:`LinearWarmupCosineAnnealingLR`
        after each iteration as calling it after each epoch will keep the starting lr at
        warmup_start_lr for the first epoch which is 0 in most cases.

    .. warning::
        passing epoch to :func:`.step()` is being deprecated and comes with an
        EPOCH_DEPRECATION_WARNING. It calls the :func:`_get_closed_form_lr()`
        method for this scheduler instead of :func:`get_lr()`. Though this does not
        change the behavior of the scheduler, when passing epoch param to :func:`.step()`,
        the user should call the :func:`.step()` function before calling
        train and validation methods.

    Example:
        >>> import torch.nn as nn
        >>> from torch.optim import Adam
        >>> #
        >>> layer = nn.Linear(10, 1)
        >>> optimizer = Adam(layer.parameters(), lr=0.02)
        >>> scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=10, max_epochs=40)
        >>> # the default case
        >>> for epoch in range(40):
        ...     # train(...)
        ...     # validate(...)
        ...     scheduler.step()
        >>> # passing epoch param case
        >>> for epoch in range(40):
        ...     scheduler.step(epoch)
        ...     # train(...)
        ...     # validate(...)
    '''

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        warmup_start_lr: float = 0.0,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        '''
        Args:
            optimizer (Optimizer): Wrapped optimizer.
            warmup_epochs (int): Maximum number of iterations for linear warmup
            max_epochs (int): Maximum number of iterations
            warmup_start_lr (float): Learning rate to start the linear warmup. Default: 0.
            eta_min (float): Minimum learning rate. Default: 0.
            last_epoch (int): The index of last epoch. Default: -1.
        '''
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.warmup_start_lr = warmup_start_lr
        self.eta_min = eta_min

        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        '''Compute learning rate using chainable form of the scheduler.'''
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`.",
                UserWarning,
            )

        if self.last_epoch == 0:
            return [self.warmup_start_lr] * len(self.base_lrs)
        if self.last_epoch < self.warmup_epochs:
            return [
                group["lr"] + (base_lr - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]
        if self.last_epoch == self.warmup_epochs:
            return self.base_lrs
        if (self.last_epoch - 1 - self.max_epochs) % (
            2 * (self.max_epochs - self.warmup_epochs)
        ) == 0:
            return [
                group["lr"]
                + (base_lr - self.eta_min)
                * (1 - math.cos(math.pi / (self.max_epochs - self.warmup_epochs)))
                / 2
                for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups)
            ]

        return [
            (
                1
                + math.cos(
                    math.pi
                    * (self.last_epoch - self.warmup_epochs)
                    / (self.max_epochs - self.warmup_epochs)
                )
            )
            / (
                1
                + math.cos(
                    math.pi
                    * (self.last_epoch - self.warmup_epochs - 1)
                    / (self.max_epochs - self.warmup_epochs)
                )
            )
            * (group["lr"] - self.eta_min)
            + self.eta_min
            for group in self.optimizer.param_groups
        ]

    def _get_closed_form_lr(self) -> List[float]:
        '''Called when epoch is passed as a param to the `step` function of the scheduler.'''
        if self.last_epoch < self.warmup_epochs:
            return [
                self.warmup_start_lr
                + self.last_epoch * (base_lr - self.warmup_start_lr) / (self.warmup_epochs - 1)
                for base_lr in self.base_lrs
            ]

        return [
            self.eta_min
            + 0.5
            * (base_lr - self.eta_min)
            * (
                1
                + math.cos(
                    math.pi
                    * (self.last_epoch - self.warmup_epochs)
                    / (self.max_epochs - self.warmup_epochs)
                )
            )
            for base_lr in self.base_lrs
        ]    
"""

class ConstantLR(_LRScheduler):
    """
    Constant learning rate scheduler.

    Keeps the learning rate fixed throughout training. This is useful when you
    want a scheduler object in your loop (to call `.step()` uniformly) but
    don't want the LR to change.

    Args:
        optimizer (Optimizer): Wrapped optimizer.
        fixed_lr (float, optional): If provided, override all parameter groups'
            LRs with this value. If None, keep each group's base LR as set on
            the optimizer at construction time. Default: None.
        last_epoch (int): The index of last epoch. Default: -1.

    Example:
        >>> scheduler = ConstantLR(optimizer)              # use optimizer's base_lrs
        >>> # or force a specific constant LR:
        >>> scheduler = ConstantLR(optimizer, fixed_lr=1e-3)
        >>> for step in range(num_steps):
        ...     # train(...)
        ...     scheduler.step()
    """

    def __init__(
            self, optimizer: Optimizer, 
            fixed_lr: Optional[float] = None, 
            last_epoch: int = -1
        ) -> None:
        self.fixed_lr = fixed_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if not self._get_lr_called_within_step:
            warnings.warn(
                "To get the last learning rate computed by the scheduler, "
                "please use `get_last_lr()`.",
                UserWarning,
            )

        if self.fixed_lr is not None:
            return [self.fixed_lr for _ in self.base_lrs]
        # Use the optimizer's original base LRs (constant)
        return [base_lr for base_lr in self.base_lrs]

    def _get_closed_form_lr(self) -> List[float]:
        # Same as get_lr but without the runtime warning; used when `.step(epoch)` is called.
        if self.fixed_lr is not None:
            return [self.fixed_lr for _ in self.base_lrs]
        return [base_lr for base_lr in self.base_lrs]