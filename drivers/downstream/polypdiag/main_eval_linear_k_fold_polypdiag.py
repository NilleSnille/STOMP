from typing import Any, Dict, Callable, ContextManager
from types import SimpleNamespace
import os
import inspect
import atexit
from omegaconf import OmegaConf, DictConfig
from uuid import uuid4
import csv

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from ssl_space.utils import distributed
from ssl_space.configs import load_full_config_eval
from ssl_space.transforms import make_transform_pipeline
from ssl_space.datasets.polypdiag import PolypDiag

from ssl_space.methods_downstream import METHODS_DOWNSTREAM, BaseLinear
from ssl_space.utils.misc import MetricLogger, set_seed, has_batchnorms, append_csv_row

@atexit.register
def _cleanup():
    """
    Naive process group destruction to destroy process on early termination
    as well as the expected termination.
    """
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

def _kwargs_for_class_from_cfg(cls, cfg: DictConfig) -> Dict[str,Any]:
    '''
    Build kwargs for cls by intersecting cfg keys with the __init__ signature
    '''
    params = inspect.signature(cls.__init__).parameters
    allowed = set(params.keys()) - {"self", "transform", "target_transform"}
    return {k: v for k, v in cfg.items() if k in allowed}

### TRAINING ###

@torch.no_grad()
def run_validation(
    model: BaseLinear,
    loader_eval: DataLoader
):
    model.train(mode=False)
    for batch_idx, batch in enumerate(loader_eval):
        batch = model.move_batch_to_device(batch)
        model.validation_step(batch=batch)
    model.train(mode=True)

    return

def train_one_epoch(
        model: BaseLinear,
        model_ddp: DistributedDataParallel,
        dataloader: DataLoader, 
        optimizer: torch.optim.Optimizer, 
        lr_scheduler: Any,
        wd_scheduler: Any,
        autocast_ctx: Callable[[], ContextManager[None]],
        scaler: torch.amp.GradScaler,
        epoch_idx: int,
):
    metric_logger = MetricLogger(delimiter="  ")
    header = 'Epoch: [{}/{}]'.format(epoch_idx, model.max_epochs)

    for batch_idx, batch in enumerate(metric_logger.log_every(dataloader, print_freq=5, header=header)):
        batch = model.move_batch_to_device(batch)
        model.optimizer_zero_grad(optimizer)

        with autocast_ctx():
            outs: Dict[str, Any] = model_ddp(batch, batch_idx, epoch_idx)   # go through DDP to activate forward hooks correctly
            targets = batch[-1]
            outs["train_loss"] = model.learning_algorithm(outs, targets, batch_idx, epoch_idx)  # compute the loss

        scaler.scale(outs["train_loss"]).backward()
        scaler.unscale_(optimizer)
        
        scaler.step(optimizer)
        scaler.update()

        # logging
        torch.cuda.synchronize()
        metric_logger.update(train_loss=outs["train_loss"])
        metric_logger.update(acc1=outs.get('acc1', -1))
        for i, group in enumerate(optimizer.param_groups):
            name = group.get("name", f"group{i}")
            if name == "backbone":
                metric_logger.update(**{
                    f"lr_{name}": group["lr"],
                    f"wd_{name}": group["weight_decay"]
                })

        # step the schedulers
        if lr_scheduler and lr_scheduler["interval"] == "step":
            if batch_idx % lr_scheduler["frequency"] == 0:
                lr_scheduler["lr_scheduler"].step()

        if wd_scheduler and wd_scheduler["interval"] == "step":
            if batch_idx % wd_scheduler["frequency"] == 0:
                wd_scheduler["wd_scheduler"].step()

    if lr_scheduler and lr_scheduler["interval"] == "epoch":
        if epoch_idx % lr_scheduler["frequency"] == 0:
            lr_scheduler["lr_scheduler"].step()
    
    if wd_scheduler and wd_scheduler["interval"] == "epoch":
        if epoch_idx % wd_scheduler["frequency"] == 0:
            wd_scheduler["wd_scheduler"].step()


    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return

def train_model(
        model: BaseLinear,
        model_ddp: DistributedDataParallel, 
        loader_train: DataLoader, 
        optimizer: torch.optim.Optimizer, 
        lr_scheduler: Any,
        wd_scheduler: Any,
        autocast_ctx: Callable[[], ContextManager[None]],
        scaler: torch.amp.GradScaler,
        start_epoch: int,
):
    model_ddp.train(mode=True)
    for epoch_idx in range(start_epoch, model.max_epochs):

        print(f"\nEpoch {epoch_idx}/{model.max_epochs}")
        
        loader_train.sampler.set_epoch(epoch_idx)
        
        train_one_epoch(
            model,
            model_ddp,
            loader_train, 
            optimizer, 
            lr_scheduler,
            wd_scheduler,
            autocast_ctx,
            scaler,
            epoch_idx, 
        )
            
    return

def main(cfg: DictConfig, log_info: SimpleNamespace | None, fold: int) -> int:
    
    ### ------------------ AUG & DATA PIPES ------------------ ###
    aug_train_pipe = make_transform_pipeline(
        dset_cfg=cfg.dataset_train, 
        aug_cfg=cfg.augmentation_train
    )
    
    aug_eval_pipe = make_transform_pipeline(
        dset_cfg=cfg.dataset_eval, 
        aug_cfg=cfg.augmentation_eval
    )

    dset_kwargs_train = _kwargs_for_class_from_cfg(PolypDiag, cfg.dataset_train)
    dset_kwargs_train["fold"] = fold
    dset_kwargs_eval = _kwargs_for_class_from_cfg(PolypDiag, cfg.dataset_eval)
    dset_kwargs_eval["fold"] = fold

    dset_train = PolypDiag(transform=aug_train_pipe, target_transform=None, **dset_kwargs_train)
    dset_eval = PolypDiag(transform=aug_eval_pipe, target_transform=None, **dset_kwargs_eval)

    ### ------ CREATE THE SAMPLER(s) and DATA LOADER(s) ------ ###

    sampler_train = DistributedSampler(
        dataset=dset_train,
        num_replicas=distributed.get_world_size(),
        rank=distributed.get_rank(),
        shuffle=True,
        seed=cfg.meta.seed,
        drop_last=True,
    )
    sampler_eval = DistributedSampler(
        dataset=dset_eval,
        num_replicas=distributed.get_world_size(),
        rank=distributed.get_rank(),
        shuffle=False,
        seed=0,
        drop_last=False,
    ) if dset_eval else None

    loader_train = DataLoader(
        dataset=dset_train,
        batch_size=cfg.optimizer.batch_size,
        sampler=sampler_train,
        num_workers=cfg.performance.num_workers,  
        pin_memory=True,
        drop_last=True,
    )
    loader_eval = DataLoader(
        dataset=dset_eval, 
        batch_size=cfg.dataset_eval.inference_batch_size if cfg.dataset_eval.inference_batch_size is not None else cfg.optimizer.batch_size, 
        sampler=sampler_eval, 
        num_workers=cfg.performance.num_workers,
        pin_memory=True, 
        drop_last=False,
    ) if dset_eval else None

    ipe_train = len(loader_train)

    ### --------------- INITIALISE THE MODEL ------------------ ###

    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    model: BaseLinear = METHODS_DOWNSTREAM[cfg.method_eval.name](cfg, ipe_train)
    if cfg.performance.disable_channel_last:
        model = model.to(device=device)
    else:
        model = model.to(device=device, memory_format=torch.channels_last)
    
    model.device = device

    if has_batchnorms(model, include_sync_bn=True) and cfg.performance.sync_batchnorm:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    model_ddp = DistributedDataParallel(model, device_ids=[int(os.environ['LOCAL_RANK'])])

    ### ------------- INITIALISE THE OPTIMIZERS --------------- ###

    optimizers, lr_schedulers, wd_schedulers = model.configure_optimizers()
    optimizer = optimizers[0]
    lr_scheduler = lr_schedulers[0] if lr_schedulers else None
    wd_scheduler = wd_schedulers[0] if wd_schedulers else None

    ### ----------------- AMP / GRADSCALERS ------------------- ###

    use_amp = (cfg.performance.precision == "mixed-fp16")
    autocast_ctx = lambda: torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp)
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)
    print(f"Using AMP: {use_amp} | precision {cfg.performance.precision}")

    ### ----------------------- TRAIN ------------------------- ###

    train_model(
        model=model,
        model_ddp=model_ddp,
        loader_train=loader_train,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        wd_scheduler=wd_scheduler,
        autocast_ctx=autocast_ctx,
        scaler=scaler,
        start_epoch=0,
    )

    ### ---------------------- EVALUATE ---------------------- ### 

    run_validation(
        model=model, 
        loader_eval=loader_eval
    )

    val_metrics = model.on_validation_end()
    if distributed.is_main_process():
        print("VALIDATION:")
        print(val_metrics)

        if log_info is not None:
            val_row = {
                "fold": fold,
                "base_lr": cfg.optimizer.lr, 
                "epoch": model.max_epochs, 
                **{k: float(v) for k, v in val_metrics.items()}
            }
            append_csv_row(log_info.val_csv, val_row)

    ### ------------------------ SAVE ------------------------ ###
        
    return 0

def setup_logging_dirs(cfg: DictConfig) -> SimpleNamespace:
    pretrain_dir = cfg.method_eval.pretrain_dir     
    assert os.path.exists(pretrain_dir), f"pretrain dir {pretrain_dir} does not exist."
    run_id = uuid4().hex[:6]
    if cfg.method_eval.finetune:
        eval_type = "finetuned"
    else:
        eval_type = "frozen"
    eval_dir = os.path.join(pretrain_dir, cfg.dataset_train.name, eval_type, run_id)

    print('Creating directory {}'.format(eval_dir))
    os.makedirs(eval_dir, exist_ok=False)

    log_dir = os.path.join(eval_dir, 'logs')
    os.mkdir(log_dir)

    val_csv = os.path.join(log_dir, "val_metrics.csv")

    # dump the parameters to the directory for tracking
    OmegaConf.save(config=cfg, f=os.path.join(eval_dir, 'params-eval.yaml'), resolve=True)
    return SimpleNamespace(run_id=run_id, eval_dir=eval_dir, log_dir=log_dir, val_csv=val_csv)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fname", type=str, required=True)
    cli_args = parser.parse_args()

    cfg = load_full_config_eval(cli_args.fname)

    assert cfg.method_eval.name in METHODS_DOWNSTREAM, f"method {cfg.method_eval.name} not supported."

    # setup the distributed. Assumes running with torchrun
    distributed.init_distributed_mode()
    
    log_info = setup_logging_dirs(cfg) if distributed.is_main_process() else None

    # set seed
    set_seed(cfg.meta.seed)
    torch.backends.cudnn.benchmark = True
    print(OmegaConf.to_yaml(cfg))

    K = 5

    for fold in range(1, K+1):
        main(cfg, log_info, fold=fold)

    if distributed.is_main_process():
        import os, numpy as np, pandas as pd

        df = pd.read_csv(log_info.val_csv)

        # keep only the last eval per fold (in case you logged multiple epochs)
        df = df.sort_values(["fold","epoch"]).groupby("fold", as_index=False).tail(1)

        # pick ALL numeric columns, then drop admin cols
        admin = {"fold", "epoch", "base_lr"}
        num_cols = df.select_dtypes(include=[np.number]).columns
        metric_cols = [c for c in num_cols if c not in admin]

        # mean & std over all metrics
        agg = df[metric_cols].agg(["mean", "std"]).T

        # nice extras
        N = len(df)
        agg["N"] = N
        agg["stderr"] = agg["std"] / np.sqrt(N)
        agg["ci95"] = 1.96 * agg["stderr"]          # 95% CI half-width

        print("\n=== k-fold validation (last eval per fold) ===")
        for m, row in agg.iterrows():
            mean, std = row["mean"], row["std"]
            print(f"{m:18s}  mean={mean:.4f}  std={std:.4f}  N={int(N)}  95%CI±{row['ci95']:.4f}")

        # save summary
        summary_path = os.path.join(log_info.log_dir, "val_summary_epoch20.csv")
        agg.to_csv(summary_path)
        print(f"\nSaved summary: {summary_path}")    

    print(f"Training finished")