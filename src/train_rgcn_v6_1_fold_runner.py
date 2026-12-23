# MedGraph-jepa V8.3 distribution. See NOTICE.md for changes and attribution.
import logging
import sys
import os
import numpy as np
import torch
import random
import shutil
import pandas as pd
from torch.utils.tensorboard import SummaryWriter

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 引入独立模型脚本
from src.models.m3_jepe_rgcn_v5_1_local import init_m3jepa
from src.datasets.medical_dataset_v5_1_local import DatasetManager
from src.helper_v4_1 import load_checkpoint, init_opt
from src.utils.logging import CSVLogger, gpu_timer, AverageMeter
from src.utils.optimizer import EarlyStopping

try:
    from lifelines.utils import concordance_index
except ImportError:
    concordance_index = None

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

def _atomic_torch_save(payload, path):
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)

def _resume_model_state(model):
    state = {}
    for key, value in model.state_dict().items():
        if key.startswith('text_model.'):
            if 'lora' in key or 'modules_to_save' in key:
                state[key] = value.detach().cpu() if torch.is_tensor(value) else value
        else:
            state[key] = value.detach().cpu() if torch.is_tensor(value) else value
    return state

def _capture_rng_state():
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }

def _restore_rng_state(state):
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])



def _schedule_state(schedule):
    if schedule is None:
        return None
    if hasattr(schedule, 'state_dict'):
        return {'state_dict': schedule.state_dict()}
    return {'current_iter': getattr(schedule, 'current_iter', None)}

def _load_schedule_state(schedule, state):
    if schedule is None or state is None:
        return
    if 'state_dict' in state and hasattr(schedule, 'load_state_dict'):
        schedule.load_state_dict(state['state_dict'])
    elif state.get('current_iter') is not None:
        schedule.current_iter = int(state['current_iter'])

def main(args):
    seed = args.get('seed', 10)
    num_folds = args.get('num_folds', 5)
    logger.info(f"========== 🚀 全局随机种子: {seed} | 模式: {num_folds}-Fold CV (V5 local-branch prognosis) ==========")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

    task_mode = args.get('task_mode', 'align')
    metric_name = "C-index" if task_mode == "prognosis" else "Negative Val Loss"
    run_name = args.get('run_name', 'default_run')
    use_bfloat16 = args['meta'].get('use_bfloat16', True)

    opt_cfg = args['optimization']
    num_epochs = opt_cfg.get(f'{task_mode}_epochs', opt_cfg.get('epochs', 100))
    patience = opt_cfg['patience']
    base_wd = float(opt_cfg['t2i_weight_decay'])
    base_final_wd = float(opt_cfg['t2i_final_weight_decay'])
    base_warmup = opt_cfg['t2i_warmup']
    ipe_scale = opt_cfg['ipe_scale']

    task_opt = opt_cfg[task_mode]
    grad_accum_steps = max(1, int(task_opt.get('grad_accum_steps', 1)))
    base_start_lr = task_opt['start_lr']
    base_lr = task_opt['lr']
    base_final_lr = task_opt['final_lr']

    if task_mode == 'prognosis':
        logger.info(f"🚀 [Prognosis] 生存头训练已启用；可按配置选择低学习率微调融合层。LR={base_lr}, WD={base_wd}")

    batch_size = args['data'].get(f'{task_mode}_batch_size', 90)

    logger.info(f"=== Session: {run_name} | Task: {task_mode.upper()} | LR: {base_lr} | Batch: {batch_size} ===")

    pin_mem = args['data']['pin_mem']
    num_workers = args['data']['num_workers']
    csv_path = args['data'].get('csv_path')
    path_pt_path = args['data'].get('path_pt_path')
    text_pt_path = args['data'].get('text_pt_path')
    tran_pt_path = args["data"].get("tran_pt_path")
    mutation_graph_root = args["data"]["mutation_graph_root"]
    path_local_graph_dir = args["data"]["path_local_graph_dir"]
    tran_local_graph_dir = args["data"]["tran_local_graph_dir"]
    use_path_local = bool(args["models"]["use_path_local"])
    use_tran_local = bool(args["models"]["use_tran_local"])
    if not (use_path_local or use_tran_local):
        raise ValueError("V5.1–V5.3 至少需要一个局部分支")
    val_split = args['eval']['val_spilit']

    text_encoder_name = args['models']['text_encoder_name']
    path_dim = args['models'].get('path_dim', 768)
    mutation_feature_dim = args["models"].get(
        "mutation_feature_dim",
        4,
    )

    mutation_num_genes = args["models"].get(
        "mutation_num_genes",
        128,
    )

    tran_dim = args["models"].get("tran_dim", 643)
    prognosis_detach_backbone = bool(args["models"].get("prognosis_detach_backbone", True))
    prognosis_head_dropout = float(args["models"].get("prognosis_head_dropout", 0.35))
    prognosis_branch_drop = float(args["models"].get("prognosis_branch_drop", 0.25))
    prognosis_trainable_prefixes = tuple(args["models"].get("prognosis_trainable_prefixes", []))
    prognosis_backbone_lr_scale = float(args["models"].get("prognosis_backbone_lr_scale", 0.1))

    num_experts = args['MoE']['num_experts']
    k_expert = args['MoE']['k']
    drop_rate = args['MoE']['drop']
    hidden_size = args['MoE']['hidden_size']

    tag = args['logging']['write_tag']
    base_output_dir = args.get('output_path', args['logging'].get('folder', './experiment_logs'))
    folder = os.path.join(base_output_dir, run_name)
    os.makedirs(folder, exist_ok=True)

    log_file_path = os.path.join(folder, f"{run_name}_{task_mode}.log")
    file_handler = logging.FileHandler(log_file_path, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)

    if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        logger.addHandler(file_handler)

    tb_log_dir_base = os.path.join(args['tb']['log_dir'], run_name)

    data_manager = DatasetManager(
        batch_size=batch_size,
        pin_mem=pin_mem,
        num_workers=num_workers,
        world_size=1,
        rank=0,
        csv_path=csv_path,
        path_pt_path=path_pt_path,
        text_pt_path=text_pt_path,
        tran_pt_path=tran_pt_path,
        mutation_graph_root=mutation_graph_root,
        path_local_graph_dir=path_local_graph_dir,
        tran_local_graph_dir=tran_local_graph_dir,
        use_path_local=use_path_local,
        use_tran_local=use_tran_local,
        val_split=val_split,
        seed=seed,
        num_folds=num_folds,
        allow_graph_metadata_subset=bool(args.get("allow_graph_metadata_subset", False)),
    )

    fold_metrics = []
    overall_best_metric = -float('inf')
    fold_best_epochs = []
    overall_best_fold = -1
    start_fold = int(args.get('_start_fold', 0))
    if not 0 <= start_fold < num_folds:
        raise ValueError(f'_start_fold must be in [0, {num_folds - 1}]')
    for completed_fold in range(start_fold):
        completed_path = os.path.join(folder, f'fold_{completed_fold}', f'{task_mode}-best.pth.tar')
        if not os.path.isfile(completed_path):
            raise FileNotFoundError(f'Cannot skip Fold {completed_fold}; checkpoint missing: {completed_path}')
        completed = torch.load(completed_path, map_location='cpu', weights_only=False)
        fold_metrics.append(float(completed['best_metric']))
        fold_best_epochs.append(int(completed['epoch']))
        if fold_metrics[-1] > overall_best_metric:
            overall_best_metric = fold_metrics[-1]
            overall_best_fold = completed_fold
        del completed
        logger.info(f'Fold {completed_fold} already completed; preserving its checkpoint.')
    if start_fold and overall_best_fold >= 0:
        prior_best = os.path.join(folder, f'fold_{overall_best_fold}', f'{task_mode}-best.pth.tar')
        overall_path = os.path.join(folder, f'{task_mode}-best-overall.pth.tar')
        if not os.path.isfile(overall_path):
            shutil.copy(prior_best, overall_path)

    for fold in range(start_fold, num_folds):
        current_seed = seed + fold
        torch.manual_seed(current_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(current_seed)
        fold_dir = os.path.join(folder, f'fold_{fold}')
        os.makedirs(fold_dir, exist_ok=True)

        complete_path = os.path.join(fold_dir, f'{task_mode}-complete.pth.tar')
        best_path_for_completed_fold = os.path.join(fold_dir, f'{task_mode}-best.pth.tar')
        completed_record = None
        if os.path.isfile(complete_path):
            completed_record = torch.load(complete_path, map_location='cpu', weights_only=False)
        elif os.path.isfile(best_path_for_completed_fold):
            legacy_resume_path = os.path.join(fold_dir, f'{task_mode}-resume.pth.tar')
            if os.path.isfile(legacy_resume_path):
                legacy_best = torch.load(best_path_for_completed_fold, map_location='cpu', weights_only=False)
                legacy_resume = torch.load(legacy_resume_path, map_location='cpu', weights_only=False)
                legacy_early_state = legacy_resume.get('early_stopping', {})
                legacy_finished = (
                    int(legacy_resume.get('next_epoch', 0)) >= num_epochs
                    or bool(legacy_early_state.get('early_stop', False))
                )
                if legacy_finished and 'best_metric' in legacy_best and 'epoch' in legacy_best:
                    completed_record = {
                        'best_metric': legacy_best['best_metric'],
                        'best_epoch': legacy_best['epoch'],
                    }
        if completed_record is not None:
            completed_metric = float(completed_record['best_metric'])
            completed_epoch = int(completed_record['best_epoch'])
            fold_metrics.append(completed_metric)
            fold_best_epochs.append(completed_epoch)
            logger.info(
                f'Fold {fold} already complete; preserving its checkpoint '
                f'(best {task_mode}: {completed_metric:.4f}, epoch {completed_epoch}).'
            )
            if completed_metric > overall_best_metric:
                overall_best_metric = completed_metric
                overall_best_fold = fold
                best_overall_path = os.path.join(folder, f'{task_mode}-best-overall.pth.tar')
                shutil.copy(best_path_for_completed_fold, best_overall_path)
            continue

        logger.info(f"\n" + "="*50)
        logger.info(f"========== 🎯 开始训练 Fold {fold}/{num_folds-1} ==========")

        mm_jepa = init_m3jepa(
            **({"_fold_index": fold} if args.get("_pass_fold_index", False) else {}),
            text_encoder_name=text_encoder_name,
            path_dim=path_dim,
            mutation_feature_dim=mutation_feature_dim,
            mutation_num_genes=mutation_num_genes,
            tran_dim=tran_dim,
            num_experts=num_experts,
            hidden_size=hidden_size,
            k_expert=k_expert,
            dropout_rate=drop_rate,
            use_path_local=use_path_local,
            use_tran_local=use_tran_local,
            ablate_pathology=bool(args["models"].get("ablate_pathology", False)),
            ablate_transcriptome=bool(args["models"].get("ablate_transcriptome", False)),
            prognosis_head_dropout=prognosis_head_dropout,
            prognosis_branch_drop=prognosis_branch_drop,
            prognosis_detach_backbone=prognosis_detach_backbone,
        )

        log_file = os.path.join(fold_dir, f'{tag}_{task_mode}.csv')
        best_path = os.path.join(fold_dir, f'{task_mode}-best.pth.tar')
        writer = SummaryWriter(os.path.join(tb_log_dir_base, f'fold_{fold}'))
        csv_logger = CSVLogger(log_file, ('%d', 'epoch'), ('%d', 'itr'), ('%.5f', 'loss'), ('%s', 'task'), ('%d', 'time (ms)'))

        if task_mode == 'prognosis':
            resume_checkpoint = os.path.join(fold_dir, 'align-best.pth.tar')
            if os.path.exists(resume_checkpoint):
                checkpoint = torch.load(resume_checkpoint, map_location='cpu', weights_only=False)
                state_dict = {k.replace('module.', ''): v for k, v in (checkpoint['mm_jepa'] if 'mm_jepa' in checkpoint else checkpoint).items()}
                state_dict = {
                    k: v for k, v in state_dict.items()
                    if not k.startswith(
                        ("head_", "path_local_risk_head", "tran_local_risk_head")
                    )
                }
                load_result = mm_jepa.load_state_dict(
                    state_dict,
                    strict=False,
                )

                unexpected = load_result.unexpected_keys

                # head_joint 在 prognosis 时重新初始化；
                # text_model 是冻结的预训练模型，checkpoint 故意不保存。
                missing_non_head = [
                    key
                    for key in load_result.missing_keys
                    if not key.startswith(
                        ("head_joint", "text_model.", "path_local_risk_head", "tran_local_risk_head")
                    )
                ]

                if unexpected or missing_non_head:
                    raise RuntimeError(
                        "V5 align checkpoint 与 prognosis model 不一致。\n"
                        f"unexpected_keys={unexpected}\n"
                        f"missing_non_head={missing_non_head}"
                    )

                logger.info(
                    f">>> Fold {fold} mutation-PPI 对齐权重继承完毕！"
                    "(仅分类头重新初始化)"
                )
            else:
                raise FileNotFoundError(f"先运行对应版本的 ALIGN：{resume_checkpoint}")

            for name, param in mm_jepa.named_parameters():
                param.requires_grad = (
                    name.startswith("head_joint")
                    or (use_path_local and name.startswith("path_local_risk_head"))
                    or (use_tran_local and name.startswith("tran_local_risk_head"))
                    or any(name.startswith(prefix) for prefix in prognosis_trainable_prefixes)
                )

            trainable_names = [name for name, param in mm_jepa.named_parameters() if param.requires_grad]
            logger.info(
                ">>> Prognosis trainable modules: "
                + ", ".join(sorted({name.split(".")[0] for name in trainable_names}))
            )

        mm_jepa = mm_jepa.to(device)

        if use_bfloat16:
            mm_jepa = mm_jepa.bfloat16()
            for param in mm_jepa.parameters():
                if param.requires_grad:
                    param.data = param.data.to(torch.float32)

        if task_mode == 'prognosis':
            head_decay, head_no_decay = [], []
            backbone_decay, backbone_no_decay = [], []

            for name, param in mm_jepa.named_parameters():
                if not param.requires_grad:
                    continue
                is_head = name.startswith((
                    "head_joint",
                    "path_local_risk_head",
                    "tran_local_risk_head",
                ))
                is_no_decay = (
                    param.ndim <= 1
                    or name.endswith(".bias")
                    or "LayerNorm" in name
                )
                if is_head and is_no_decay:
                    head_no_decay.append(param)
                elif is_head:
                    head_decay.append(param)
                elif is_no_decay:
                    backbone_no_decay.append(param)
                else:
                    backbone_decay.append(param)

            params_to_optimize = [
                {'params': head_decay, 'lr_scale': 1.0, 'weight_decay': base_wd},
                {'params': head_no_decay, 'lr_scale': 1.0, 'weight_decay': 0.0},
                {'params': backbone_decay, 'lr_scale': prognosis_backbone_lr_scale, 'weight_decay': base_wd},
                {'params': backbone_no_decay, 'lr_scale': prognosis_backbone_lr_scale, 'weight_decay': 0.0},
            ]
            params_to_optimize = [group for group in params_to_optimize if group['params']]
        else:
            params_to_optimize = list(filter(lambda p: p.requires_grad, mm_jepa.parameters()))

        _, _, train_loader, val_loader, train_sampler, _ = data_manager.resplit_data(fold_idx=fold)

        train_dataset = train_loader.dataset
        val_dataset = val_loader.dataset
        train_csv_path = os.path.join(fold_dir, 'train.csv')
        val_csv_path = os.path.join(fold_dir, 'val.csv')
        train_dataset.df.to_csv(train_csv_path, index=False)
        val_dataset.df.to_csv(val_csv_path, index=False)

        ipe = len(train_loader)
        optimizer_steps_per_epoch = (ipe + grad_accum_steps - 1) // grad_accum_steps

        optimizer, scaler, scheduler, wd_scheduler = init_opt(
            params_to_optimize=params_to_optimize,
            wd=base_wd,
            final_wd=base_final_wd,
            start_lr=base_start_lr,
            ref_lr=base_lr,
            final_lr=base_final_lr,
            iterations_per_epoch=optimizer_steps_per_epoch,
            warmup=base_warmup,
            num_epochs=num_epochs,
            ipe_scale=ipe_scale,
            use_bfloat16=True
        )

        early_stop = EarlyStopping(patience=patience, verbose=True, delta=0, maximize=True)
        best_metric = -float('inf')
        metric_name = "Metric"
        best_epoch_for_fold = 1

        resume_path = os.path.join(fold_dir, f'{task_mode}-resume.pth.tar')
        start_epoch = 0
        resume_rng_state = None
        if os.path.isfile(resume_path):
            resume_checkpoint = torch.load(resume_path, map_location='cpu', weights_only=False)
            load_result = mm_jepa.load_state_dict(resume_checkpoint['model_state'], strict=False)
            missing_unexpected = [key for key in load_result.missing_keys if not key.startswith('text_model.')]
            if load_result.unexpected_keys or missing_unexpected:
                raise RuntimeError(
                    f'Resume checkpoint does not match current model: '
                    f'unexpected={load_result.unexpected_keys}, missing={missing_unexpected}'
                )
            optimizer.load_state_dict(resume_checkpoint['optimizer'])
            scaler.load_state_dict(resume_checkpoint.get('scaler', {}))
            _load_schedule_state(scheduler, resume_checkpoint.get('scheduler'))
            _load_schedule_state(wd_scheduler, resume_checkpoint.get('wd_scheduler'))
            best_metric = float(resume_checkpoint['best_metric'])
            best_epoch_for_fold = int(resume_checkpoint['best_epoch_for_fold'])
            early_state = resume_checkpoint.get('early_stopping', {})
            early_stop.best_score = early_state.get('best_score')
            early_stop.counter = int(early_state.get('counter', 0))
            early_stop.early_stop = bool(early_state.get('early_stop', False))
            start_epoch = int(resume_checkpoint['next_epoch'])
            resume_rng_state = resume_checkpoint.get('rng_state')
            logger.info(
                f'Resuming Fold {fold} from epoch {start_epoch + 1}; '
                f'best {metric_name}={best_metric:.4f}.'
            )

        align_protect_epochs = 15

        for epoch in range(start_epoch, num_epochs if not early_stop.early_stop else start_epoch):
            if epoch == start_epoch and resume_rng_state is not None:
                _restore_rng_state(resume_rng_state)
                resume_rng_state = None
            if task_mode == 'prognosis':
                mm_jepa.eval()
                mm_jepa.head_joint.train()
                if use_path_local:
                    mm_jepa.path_local_risk_head.train()
                if use_tran_local:
                    mm_jepa.tran_local_risk_head.train()
                trainable_modules = dict(mm_jepa.named_modules())
                for module_name in prognosis_trainable_prefixes:
                    module = trainable_modules.get(module_name.rstrip("."))
                    if module is not None:
                        module.train()
            else:
                mm_jepa.train()

            if hasattr(train_sampler, 'set_epoch') and task_mode != 'prognosis':
                train_sampler.set_epoch(epoch)

            loss_meter = AverageMeter()

            if task_mode == 'align':
                drop_target = float(args.get('modality_drop_prob', 0.35))
                if not 0.0 <= drop_target <= 1.0:
                    raise ValueError(f'modality_drop_prob must be in [0, 1], got {drop_target}')
                start_drop = min(0.05, drop_target)
                progress = min(1.0, epoch / float(max(1, align_protect_epochs)))
                scheduled_drop = start_drop + (drop_target - start_drop) * progress
                base_drop_prob = float(args.get('align_modality_drop_prob', scheduled_drop))
            elif task_mode == 'prognosis':
                base_drop_prob = float(args.get("prognosis_modality_drop_prob", 0.25))
            else:
                base_drop_prob = 0.1

            optimizer.zero_grad()

            for itr, sample in enumerate(train_loader):
                clinical_ids = sample['clinical_text']['input_ids'].to(device, non_blocking=True)
                clinical_mask = sample['clinical_text']['attention_mask'].to(device, non_blocking=True)
                clinical_type_ids = sample['clinical_text']['token_type_ids'].to(device, non_blocking=True)

                actual_max_len = int(clinical_mask.sum(dim=1).max().item())
                clinical_ids = clinical_ids[:, :actual_max_len]
                clinical_mask = clinical_mask[:, :actual_max_len]
                clinical_type_ids = clinical_type_ids[:, :actual_max_len]

                path_features = sample[
                    "path_features"
                ].to(
                    device,
                    dtype=torch.bfloat16,
                    non_blocking=True,
                )

                tran_features = sample[
                    "tran_features"
                ].to(
                    device,
                    dtype=torch.bfloat16,
                    non_blocking=True,
                )

                mutation_graph_x = sample[
                    "mutation_graph_x"
                ].to(
                    device,
                    dtype=torch.bfloat16,
                    non_blocking=True,
                )

                mutation_graph_edge_index = sample[
                    "mutation_graph_edge_index"
                ].to(
                    device,
                    dtype=torch.long,
                    non_blocking=True,
                )

                mutation_graph_available = sample[
                    "mutation_graph_available"
                ].to(
                    device,
                    dtype=torch.bool,
                    non_blocking=True,
                )

                path_local_x = sample["path_local_x"].to(device, dtype=torch.bfloat16, non_blocking=True)
                path_local_edge_index = sample["path_local_edge_index"].to(device, dtype=torch.long, non_blocking=True)
                path_local_available = sample["path_local_available"].to(device, dtype=torch.bool, non_blocking=True)
                tran_local_x = sample["tran_local_x"].to(device, dtype=torch.bfloat16, non_blocking=True)
                tran_local_edge_index = sample["tran_local_edge_index"].to(device, dtype=torch.long, non_blocking=True)
                tran_local_available = sample["tran_local_available"].to(device, dtype=torch.bool, non_blocking=True)
                should_step = ((itr + 1) % grad_accum_steps == 0) or (itr + 1 == ipe)
                final_window = ipe % grad_accum_steps
                accum_denom = final_window if final_window and itr >= ipe - final_window else grad_accum_steps

                surv_time_input = sample['survival_time'].to(device, non_blocking=True)
                surv_event = sample['survival_event'].to(device, non_blocking=True)

                def train_step():

                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bfloat16):
                        out = mm_jepa(
                            text_input_ids=clinical_ids,
                            text_attention_mask=clinical_mask,
                            text_token_type_ids=clinical_type_ids,

                            path_features=path_features,
                            tran_features=tran_features,

                            mutation_graph_x=mutation_graph_x,
                            mutation_graph_edge_index=mutation_graph_edge_index,
                            mutation_graph_available=mutation_graph_available,
                            path_local_x=path_local_x,
                            path_local_edge_index=path_local_edge_index,
                            path_local_available=path_local_available,
                            tran_local_x=tran_local_x,
                            tran_local_edge_index=tran_local_edge_index,
                            tran_local_available=tran_local_available,

                            task=task_mode,
                            surv_time=surv_time_input,
                            surv_event=surv_event,
                            drop_prob=base_drop_prob,
                        )
                        loss = out if task_mode == 'align' else out[0]

                    loss_value = loss.item()
                    (loss / accum_denom).backward()
                    new_lr = optimizer.param_groups[0]["lr"]
                    new_wd = optimizer.param_groups[0].get("weight_decay", 0.0)
                    if should_step:
                        torch.nn.utils.clip_grad_norm_(mm_jepa.parameters(), max_norm=1.0)
                        optimizer.step()
                        optimizer.zero_grad()
                        new_lr = scheduler.step()
                        new_wd = wd_scheduler.step()

                    return loss_value, new_lr, new_wd, task_mode

                (loss, new_lr, new_wd, task_type), etime = gpu_timer(train_step)
                loss_meter.update(loss)
                csv_logger.log(epoch + 1, itr, loss, task_type, etime)

                if itr % 10 == 0:
                    logger.info(f'[Fold {fold} | Epoch {epoch + 1}, {itr}/{ipe}] Loss: {loss:.4f} | LR: {new_lr:.8f} | Drop: {base_drop_prob:.3f}')

            mm_jepa.eval()
            val_loss_meter = AverageMeter()
            all_risk_scores, all_surv_times, all_surv_events = [], [], []

            with torch.no_grad():
                eval_drop_prob = 0.35 if task_mode == 'align' else 0.0

                cpu_rng_state = torch.get_rng_state()
                if torch.cuda.is_available():
                    gpu_rng_state = torch.cuda.get_rng_state(device)

                torch.manual_seed(42)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed(42)

                for val_sample in val_loader:
                    v_clin_ids = val_sample['clinical_text']['input_ids'].to(device)
                    v_clin_mask = val_sample['clinical_text']['attention_mask'].to(device)
                    v_clin_type_ids = val_sample['clinical_text']['token_type_ids'].to(device)
                    v_max_len = int(v_clin_mask.sum(dim=1).max().item())
                    v_clin_ids = v_clin_ids[:, :v_max_len]
                    v_clin_mask = v_clin_mask[:, :v_max_len]
                    v_clin_type_ids = v_clin_type_ids[:, :v_max_len]

                    v_path = val_sample[
                        "path_features"
                    ].to(
                        device,
                        dtype=torch.bfloat16,
                    )

                    v_tran = val_sample[
                        "tran_features"
                    ].to(
                        device,
                        dtype=torch.bfloat16,
                    )

                    v_mutation_graph_x = val_sample[
                        "mutation_graph_x"
                    ].to(
                        device,
                        dtype=torch.bfloat16,
                    )

                    v_mutation_graph_edge_index = val_sample[
                        "mutation_graph_edge_index"
                    ].to(
                        device,
                        dtype=torch.long,
                    )

                    v_mutation_graph_available = val_sample[
                        "mutation_graph_available"
                    ].to(
                        device,
                        dtype=torch.bool,
                    )
                    v_path_local_x = val_sample["path_local_x"].to(device, dtype=torch.bfloat16)
                    v_path_local_edge_index = val_sample["path_local_edge_index"].to(device, dtype=torch.long)
                    v_path_local_available = val_sample["path_local_available"].to(device, dtype=torch.bool)
                    v_tran_local_x = val_sample["tran_local_x"].to(device, dtype=torch.bfloat16)
                    v_tran_local_edge_index = val_sample["tran_local_edge_index"].to(device, dtype=torch.long)
                    v_tran_local_available = val_sample["tran_local_available"].to(device, dtype=torch.bool)
                    v_time_input = val_sample['survival_time'].to(device)
                    v_event = val_sample['survival_event'].to(device)

                    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_bfloat16):
                        out = mm_jepa(
                            text_input_ids=v_clin_ids,
                            text_attention_mask=v_clin_mask,
                            text_token_type_ids=v_clin_type_ids,

                            path_features=v_path,
                            tran_features=v_tran,

                            mutation_graph_x=v_mutation_graph_x,
                            mutation_graph_edge_index=v_mutation_graph_edge_index,
                            mutation_graph_available=v_mutation_graph_available,
                            path_local_x=v_path_local_x,
                            path_local_edge_index=v_path_local_edge_index,
                            path_local_available=v_path_local_available,
                            tran_local_x=v_tran_local_x,
                            tran_local_edge_index=v_tran_local_edge_index,
                            tran_local_available=v_tran_local_available,

                            task=task_mode,
                            surv_time=v_time_input,
                            surv_event=v_event,
                            drop_prob=eval_drop_prob,
                        )

                    if task_mode == 'prognosis':
                        v_loss, v_scores = out
                        all_risk_scores.extend(v_scores.float().cpu().numpy().tolist())
                        all_surv_times.extend(v_time_input.float().cpu().numpy().tolist())
                        all_surv_events.extend(v_event.float().cpu().numpy().tolist())
                    else:
                        v_loss = out

                    val_loss_meter.update(float(v_loss))

            current_metric = -val_loss_meter.avg
            metric_name = "Negative Val Loss"

            if task_mode == 'prognosis' and concordance_index is not None and len(all_surv_times) > 0:
                try:
                    c_index = concordance_index(np.array(all_surv_times), -np.array(all_risk_scores), np.array(all_surv_events))
                    current_metric = c_index
                    metric_name = "C-index"
                    logger.info(f"Fold {fold} | Epoch {epoch + 1} | Val C-index: {c_index:.4f} | Val Cox_Loss: {val_loss_meter.avg:.4f}")
                    if writer: writer.add_scalar(f'Val/{task_mode.capitalize()}_C-index', c_index, epoch)
                except Exception as e:
                    logger.warning(f"C-index failed: {e}. Fallback to Loss.")
            else:
                logger.info(f"Fold {fold} | Epoch {epoch + 1} | Val Loss: {val_loss_meter.avg:.4f}")

            torch.set_rng_state(cpu_rng_state)
            if torch.cuda.is_available():
                torch.cuda.set_rng_state(gpu_rng_state, device)

            is_valid_to_save = True
            if task_mode == 'align' and epoch < align_protect_epochs:
                is_valid_to_save = False

            if current_metric > best_metric and is_valid_to_save:
                best_metric = current_metric
                best_epoch_for_fold = epoch + 1

                clean_state_dict = {}
                for k, v in mm_jepa.state_dict().items():
                    if k.startswith('text_model.'):
                        if 'lora' in k or 'modules_to_save' in k:
                            clean_state_dict[k] = v
                    else:
                        clean_state_dict[k] = v

                checkpoint = {
                    'mm_jepa': clean_state_dict,
                    'epoch': epoch + 1,
                    'best_metric': best_metric,
                    'metric_name': metric_name
                }

                torch.save(checkpoint, best_path)
                logger.info(f'>>> Saved new best model to {best_path} ({metric_name}: {best_metric:.4f})')

            is_protected = not is_valid_to_save

            if not is_protected:
                early_stop(current_metric, mm_jepa)
            else:
                logger.info(f"Fold {fold} | Epoch {epoch + 1} | 处于难度爬升保护期，跳过保存与 EarlyStopping 计数。")

            resume_checkpoint = {
                'model_state': _resume_model_state(mm_jepa),
                'optimizer': optimizer.state_dict(),
                'scaler': scaler.state_dict(),
                'scheduler': _schedule_state(scheduler),
                'wd_scheduler': _schedule_state(wd_scheduler),
                'next_epoch': epoch + 1,
                'best_metric': best_metric,
                'best_epoch_for_fold': best_epoch_for_fold,
                'metric_name': metric_name,
                'early_stopping': {
                    'best_score': early_stop.best_score,
                    'counter': early_stop.counter,
                    'early_stop': early_stop.early_stop,
                },
                'rng_state': _capture_rng_state(),
            }
            _atomic_torch_save(resume_checkpoint, resume_path)
            if early_stop.early_stop:
                logger.info(f'Early stopping triggered for Fold {fold}!')
                break
        if writer: writer.close()

        if best_metric == -float('inf') or not os.path.isfile(best_path):
            raise RuntimeError(f'Fold {fold} ended without a valid best checkpoint.')
        _atomic_torch_save(
            {'best_metric': float(best_metric), 'best_epoch': int(best_epoch_for_fold), 'completed': True},
            complete_path,
        )
        fold_metrics.append(best_metric)
        fold_best_epochs.append(best_epoch_for_fold)
        logger.info(f"🏆 Fold {fold} 结束。最佳 {metric_name}: {best_metric:.4f}")

        if best_metric > overall_best_metric:
            overall_best_metric = best_metric
            overall_best_fold = fold
            best_overall_path = os.path.join(folder, f'{task_mode}-best-overall.pth.tar')
            shutil.copy(best_path, best_overall_path)
            logger.info(f"🌟 更新全局最优模型 (Fold {fold}): 已保存至 {best_overall_path}")

        # Free prior fold's model and optimizer before allocating the next one.
        del train_step, params_to_optimize, optimizer, scaler, scheduler, wd_scheduler
        if task_mode == 'prognosis':
            del head_decay, head_no_decay, backbone_decay, backbone_no_decay
        if 'clean_state_dict' in locals():
            del clean_state_dict
        if 'checkpoint' in locals():
            del checkpoint
        del early_stop, mm_jepa
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    avg_metric = np.mean(fold_metrics)
    std_metric = np.std(fold_metrics)
    mean_epoch = np.mean(fold_best_epochs)
    std_epoch = np.std(fold_best_epochs)
    logger.info(f"\n" + "="*50)
    logger.info(f"========== 🏅 {num_folds}-Fold Cross Validation 最终报告 ==========")
    logger.info(f"任务: {task_mode.upper()} | 评估指标: {metric_name}")
    for i, m in enumerate(fold_metrics):
        logger.info(f"  Fold {i}: {m:.4f}")
    logger.info(f"--------------------------------------------------")
    logger.info(f"  --> Average {metric_name}: {avg_metric:.4f} ± {std_metric:.4f}")
    logger.info(f"  --> Overall Best Model was from Fold {overall_best_fold} with {metric_name}: {overall_best_metric:.4f}")
    logger.info("="*50)

    epoch_log_path = os.path.join(folder, f"{run_name}_{task_mode}_epoch_summary.log")
    with open(epoch_log_path, 'w', encoding='utf-8') as f:
        f.write(f"========== {num_folds}-Fold Early Stopping & Best Epoch Summary ==========\n")
        f.write(f"Session: {run_name} | Task: {task_mode.upper()}\n")
        f.write(f"Metric Evaluated: {metric_name}\n")
        f.write("-" * 60 + "\n")
        for i in range(num_folds):
            f.write(f"Fold {i}: Best Epoch = {fold_best_epochs[i]:<3} | {metric_name} = {fold_metrics[i]:.4f}\n")
        f.write("-" * 60 + "\n")
        f.write(f"Average {metric_name} : {avg_metric:.4f} ± {std_metric:.4f}\n")
        f.write(f"Average Best Epoch : {mean_epoch:.1f}\n")
        f.write("=" * 60 + "\n")

    results_dict = {
        'Fold': [f"Fold_{i}" for i in range(num_folds)] + ['Average', 'Std_Dev'],
        'Best_Epoch': fold_best_epochs + [mean_epoch, std_epoch],
        metric_name: fold_metrics + [avg_metric, std_metric]
    }
    results_df = pd.DataFrame(results_dict)
    csv_out_path = os.path.join(folder, f'{task_mode}_cross_validation_results.csv')
    results_df.to_csv(csv_out_path, index=False)
