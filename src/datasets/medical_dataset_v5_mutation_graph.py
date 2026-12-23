# MedGraph-jepa V8.3 distribution. See NOTICE.md for changes and attribution.
import logging
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.model_selection import StratifiedKFold


logger = logging.getLogger(__name__)


class MedicalDataset(Dataset):
    """
    V5 数据集：

    - Clinical_Global：原始 clinical prompt
    - Path_Global：原始 TITAN 全局向量
    - Mutation_Global：fold-specific mutation-PPI graph
    - Tran_Global：原始 BulkFormer RNA 全局向量

    注意：不加载、不返回旧的 18003 维 geno_raw 0/1 向量。
    """

    def __init__(
        self,
        dataframe,
        path_dict,
        text_dict,
        tran_dict,
        mutation_graph_dir,
    ):
        self.df = dataframe.reset_index(drop=True)

        self.path_dict = path_dict
        self.text_dict = text_dict
        self.tran_dict = tran_dict

        self.mutation_graph_dir = Path(mutation_graph_dir)

        metadata_path = (
            self.mutation_graph_dir / "_graph_metadata.pt"
        )

        if not metadata_path.exists():
            raise FileNotFoundError(
                "找不到 V5 mutation-PPI metadata："
                f"{metadata_path}"
            )

        metadata = torch.load(
            metadata_path,
            map_location="cpu",
            weights_only=False,
        )

        self.default_edge_index = metadata["edge_index"].long()
        self.num_mutation_nodes = int(metadata["num_genes"])
        self.mutation_feature_dim = int(
            metadata["node_feature_dim"]
        )

    def __len__(self):
        return len(self.df)

    def _load_mutation_graph(self, sample_id):
        graph_path = self.mutation_graph_dir / f"{sample_id}.pt"

        if not graph_path.exists():
            logger.warning(
                "缺少 mutation-PPI graph：%s",
                graph_path,
            )

            return {
                "x": torch.zeros(
                    self.num_mutation_nodes,
                    self.mutation_feature_dim,
                    dtype=torch.float32,
                ),
                "edge_index": self.default_edge_index.clone(),
                "available": torch.tensor(False),
            }

        graph = torch.load(
            graph_path,
            map_location="cpu",
            weights_only=False,
        )

        x = graph["x"].float()
        edge_index = graph["edge_index"].long()
        available = graph.get(
            "available",
            torch.tensor(True),
        )

        if x.shape != (
            self.num_mutation_nodes,
            self.mutation_feature_dim,
        ):
            raise ValueError(
                f"{sample_id} 的 mutation graph shape 错误："
                f"得到 {tuple(x.shape)}，"
                f"应为 "
                f"({self.num_mutation_nodes}, "
                f"{self.mutation_feature_dim})"
            )

        return {
            "x": x,
            "edge_index": edge_index,
            "available": torch.as_tensor(
                available,
                dtype=torch.bool,
            ),
        }

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = str(row.get("sample_id", row.iloc[0]))

        text_data = self.text_dict[sample_id]

        text_input_ids = text_data["input_ids"].squeeze(0)
        text_attention_mask = text_data[
            "attention_mask"
        ].squeeze(0)

        text_token_type_ids = text_data.get(
            "token_type_ids",
            torch.zeros_like(text_attention_mask),
        ).squeeze(0)

        path_features = self.path_dict[sample_id]
        tran_features = self.tran_dict[sample_id]

        mutation_graph = self._load_mutation_graph(sample_id)

        survival_time = float(
            row.get("survival_time", 0.0)
        )
        survival_event = float(
            row.get("survival_event", 0.0)
        )

        # 与 V1 完全一致：打破 Cox tied survival times。
        survival_time += (idx % 1000) * 1e-5

        return {
            "sample_id": sample_id,

            "clinical_text": {
                "input_ids": text_input_ids,
                "attention_mask": text_attention_mask,
                "token_type_ids": text_token_type_ids,
            },

            "path_features": path_features,
            "tran_features": tran_features,

            # V5 突变 PPI 图输入
            "mutation_graph_x": mutation_graph["x"],
            "mutation_graph_edge_index": mutation_graph[
                "edge_index"
            ],
            "mutation_graph_available": mutation_graph[
                "available"
            ],

            "survival_time": survival_time,
            "survival_event": survival_event,
        }


class DatasetManager:
    def __init__(
        self,
        batch_size,
        pin_mem,
        num_workers,
        world_size,
        rank,
        csv_path,
        path_pt_path,
        text_pt_path,
        tran_pt_path,
        mutation_graph_root,
        val_split=0.2,
        seed=42,
        num_folds=5,
        allow_graph_metadata_subset=False,
    ):
        self.batch_size = batch_size
        self.pin_mem = pin_mem
        self.num_workers = num_workers
        self.world_size = world_size
        self.rank = rank
        self.val_split = val_split
        self.seed = seed
        self.num_folds = num_folds
        self.allow_graph_metadata_subset = bool(allow_graph_metadata_subset)

        self.mutation_graph_root = Path(
            mutation_graph_root
        )

        if not self.mutation_graph_root.exists():
            raise FileNotFoundError(
                "找不到 V5 mutation graph 根目录："
                f"{self.mutation_graph_root}"
            )

        self.full_df = pd.read_csv(csv_path)

        (
            self.path_dict,
            self.text_dict,
            self.tran_dict,
        ) = self.load_offline_dicts(
            path_pt_path,
            text_pt_path,
            tran_pt_path,
        )

        self._filter_valid_samples()

    def load_offline_dicts(
        self,
        path_pt,
        text_pt,
        tran_pt,
    ):
        if self.rank == 0:
            logger.info(
                ">>> 开始加载 V5 全局模态字典..."
            )

        path_dict = torch.load(
            path_pt,
            map_location="cpu",
            weights_only=False,
        )

        text_dict = torch.load(
            text_pt,
            map_location="cpu",
            weights_only=False,
        )

        tran_dict = torch.load(
            tran_pt,
            map_location="cpu",
            weights_only=False,
        )

        return path_dict, text_dict, tran_dict

    def _filter_valid_samples(self):
        """
        突变 PPI 图已经在构图阶段按 V1 四模态交集生成。
        这里仍要求病人拥有 Path / Clinical / RNA 三个全局输入；
        后续再显式验证 mutation graph 是否存在。
        """
        valid_indices = []

        for idx in range(len(self.full_df)):
            row = self.full_df.iloc[idx]
            sample_id = str(row.get("sample_id", row.iloc[0]))

            if (
                sample_id in self.path_dict
                and sample_id in self.text_dict
                and sample_id in self.tran_dict
            ):
                valid_indices.append(idx)

        self.full_df = (
            self.full_df
            .loc[valid_indices]
            .reset_index(drop=True)
        )

        # V5 的 graph builder 已按 V1 的 339 人队列生成。
        # 这里明确验证，不允许静默混入额外样本。
        metadata_path = (
            self.mutation_graph_root
            / "fold_0"
            / "_graph_metadata.pt"
        )

        if not metadata_path.exists():
            raise FileNotFoundError(
                "找不到 Fold 0 mutation graph metadata："
                f"{metadata_path}"
            )

        metadata = torch.load(
            metadata_path,
            map_location="cpu",
            weights_only=False,
        )

        cohort_sample_ids = metadata.get(
            "cohort_sample_ids"
        )

        if cohort_sample_ids is None:
            raise RuntimeError(
                "mutation graph metadata 缺少 cohort_sample_ids。"
                "请重新运行 build_stad_mutation_ppi_graph_v5.py。"
            )

        cohort_sample_ids = {
            str(sample_id)
            for sample_id in cohort_sample_ids
        }

        # 只使用构图 metadata 中保存的 V1 正式 339 人队列。
        # 历史残留 .pt 文件不会进入训练。
        self.full_df = self.full_df[
            self.full_df["sample_id"]
            .astype(str)
            .isin(cohort_sample_ids)
        ].reset_index(drop=True)

        if self.rank == 0:
            logger.info(
                ">>> V5 校验完成，有效样本数: %d",
                len(self.full_df),
            )

        actual_ids = set(self.full_df["sample_id"].astype(str))
        if actual_ids != cohort_sample_ids:
            if not self.allow_graph_metadata_subset or not actual_ids < cohort_sample_ids:
                raise RuntimeError(
                    "V5 最终队列与图 metadata 不一致；只有显式授权的真子集可复用原图。"
                )
            logger.warning(
                "Explicit graph metadata subset: %d of %d samples; graph files are unchanged",
                len(actual_ids), len(cohort_sample_ids),
            )

    def resplit_data(self, fold_idx=0):
        """
        该分割逻辑必须与 mutation graph builder 完全相同。
        """
        splitter = StratifiedKFold(
            n_splits=self.num_folds,
            shuffle=True,
            random_state=self.seed,
        )

        indices = list(range(len(self.full_df)))

        events = self.full_df["survival_event"].values
        times = self.full_df["survival_time"].values

        time_bins = pd.qcut(
            times,
            q=4,
            labels=False,
            duplicates="drop",
        )

        stratify_labels = [
            f"{int(event)}_{int(time_bin)}"
            for event, time_bin in zip(events, time_bins)
        ]

        if "patient_heldout_fold" in self.full_df.columns:
            assigned = self.full_df["patient_heldout_fold"].astype(int).tolist()
            if set(assigned) != set(range(self.num_folds)):
                raise ValueError("Invalid patient_heldout_fold labels")
            patient_ids = self.full_df["sample_id"].astype(str).str[:12]
            patient_fold_counts = (
                self.full_df.assign(_patient_id=patient_ids)
                .groupby("_patient_id")["patient_heldout_fold"]
                .nunique()
            )
            if (patient_fold_counts != 1).any():
                raise ValueError("A patient is assigned to multiple held-out folds")
            train_idx = [i for i, label in enumerate(assigned) if label != fold_idx]
            val_idx = [i for i, label in enumerate(assigned) if label == fold_idx]
            if not train_idx or not val_idx:
                raise ValueError(f"Empty patient-grouped split for fold {fold_idx}")
        else:
            train_idx, val_idx = list(
                splitter.split(indices, stratify_labels)
            )[fold_idx]

        train_df = (
            self.full_df
            .iloc[train_idx]
            .reset_index(drop=True)
        )

        val_df = (
            self.full_df
            .iloc[val_idx]
            .reset_index(drop=True)
        )

        fold_graph_dir = (
            self.mutation_graph_root / f"fold_{fold_idx}"
        )

        if not fold_graph_dir.exists():
            raise FileNotFoundError(
                f"找不到 Fold {fold_idx} 的 mutation graph："
                f"{fold_graph_dir}"
            )

        if self.rank == 0:
            val_events = val_df["survival_event"].sum()

            logger.info(
                ">>> Fold %d: Train samples: %d, "
                "Val samples: %d (Val Events: %d)",
                fold_idx,
                len(train_df),
                len(val_df),
                int(val_events),
            )

        train_dataset = MedicalDataset(
            train_df,
            self.path_dict,
            self.text_dict,
            self.tran_dict,
            fold_graph_dir,
        )

        val_dataset = MedicalDataset(
            val_df,
            self.path_dict,
            self.text_dict,
            self.tran_dict,
            fold_graph_dir,
        )

        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True,
        )

        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=False,
        )

        safe_drop_last = (
            len(train_dataset) > self.batch_size
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            sampler=train_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_mem,
            drop_last=safe_drop_last,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            sampler=val_sampler,
            num_workers=self.num_workers,
            pin_memory=self.pin_mem,
            drop_last=False,
        )

        return (
            train_dataset,
            val_dataset,
            train_loader,
            val_loader,
            train_sampler,
            val_sampler,
        )

    def get_full_cohort_data(self):
        """
        V5 不在当前训练流程使用全量 loader；
        保留该函数以兼容旧项目接口。
        """
        raise NotImplementedError(
            "V5 mutation graph 是 fold-specific 的；"
            "请通过 resplit_data(fold_idx) 获取数据。"
        )
