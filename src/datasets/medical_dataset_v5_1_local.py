"""V5.1–V5.3: V5 mutation-PPI cohort plus independent WSI/RNA local graphs."""
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.datasets.medical_dataset_v5_mutation_graph import DatasetManager as V5DatasetManager


class MedicalDataset(Dataset):
    def __init__(self, base, path_local_graph_dir, tran_local_graph_dir,
                 use_path_local=True, use_tran_local=True):
        self.base = base
        self.df = base.df
        self.use_path_local = bool(use_path_local)
        self.use_tran_local = bool(use_tran_local)
        self.path_dir = Path(path_local_graph_dir)
        self.tran_dir = Path(tran_local_graph_dir)

        if self.use_path_local:
            path_files = sorted(self.path_dir.glob("TCGA-*.pt"))
            if not path_files:
                raise FileNotFoundError(f"No WSI patch graphs in {self.path_dir}")
            template = torch.load(path_files[0], map_location="cpu", weights_only=False)
            self.path_shape = tuple(template["x"].shape)
            self.path_edges = template["edge_index"].long()

        if self.use_tran_local:
            meta_path = self.tran_dir / "_graph_metadata.pt"
            if not meta_path.is_file():
                raise FileNotFoundError(f"No fold-specific RNA pathway metadata: {meta_path}")
            meta = torch.load(meta_path, map_location="cpu", weights_only=False)
            expected_fold = int(self.tran_dir.name.removeprefix("fold_"))
            if int(meta["fold_idx"]) != expected_fold:
                raise ValueError(f"RNA pathway metadata is for another fold: {meta_path}")
            self.tran_shape = (int(meta["num_pathways"]), 1)
            self.tran_edges = meta["edge_index"].long()

    def __len__(self):
        return len(self.base)

    @staticmethod
    def _disabled_graph():
        # A disabled branch is not read, copied to GPU, encoded, or connected.
        return (torch.empty(0, 0), torch.empty(2, 0, dtype=torch.long),
                torch.tensor(False))

    @staticmethod
    def _read_graph(path, shape, default_edges, allow_short_wsi=False):
        if not path.is_file():
            return (torch.zeros(shape, dtype=torch.float32), default_edges.clone(),
                    torch.tensor(False))
        graph = torch.load(path, map_location="cpu", weights_only=False)
        x = graph["x"].float()
        edges = graph["edge_index"].long()
        available = torch.as_tensor(graph.get("local_available", True), dtype=torch.bool)
        if not torch.isfinite(x).all():
            raise ValueError(f"Non-finite local graph features: {path}")
        if tuple(x.shape) != shape or edges.shape != default_edges.shape:
            # Keep the patient, but mask a WSI slide with too few real patches.
            # Padding/fabricating patches would change the graph mean-pooling result.
            valid_short_wsi = (
                allow_short_wsi and x.ndim == 2 and len(shape) == 2
                and 0 < x.shape[0] < shape[0] and x.shape[1] == shape[1]
                and edges.ndim == 2 and edges.shape[0] == 2
                and edges.numel() > 0 and edges.min() >= 0
                and edges.max() < x.shape[0]
            )
            if valid_short_wsi:
                return (torch.zeros(shape, dtype=torch.float32), default_edges.clone(),
                        torch.tensor(False))
            raise ValueError(f"Wrong local graph dimensions: {path}")
        return x, edges, available

    def __getitem__(self, idx):
        sample = self.base[idx]
        sample_id = sample["sample_id"]
        if self.use_path_local:
            px, pe, pa = self._read_graph(
                self.path_dir / f"{sample_id}.pt", self.path_shape, self.path_edges,
                allow_short_wsi=True
            )
        else:
            px, pe, pa = self._disabled_graph()
        if self.use_tran_local:
            tx, te, ta = self._read_graph(
                self.tran_dir / f"{sample_id}.pt", self.tran_shape, self.tran_edges
            )
        else:
            tx, te, ta = self._disabled_graph()
        sample.update({
            "path_local_x": px, "path_local_edge_index": pe,
            "path_local_available": pa,
            "tran_local_x": tx, "tran_local_edge_index": te,
            "tran_local_available": ta,
        })
        return sample


class DatasetManager(V5DatasetManager):
    def __init__(self, *, path_local_graph_dir, tran_local_graph_dir,
                 use_path_local=True, use_tran_local=True, **kwargs):
        self.path_local_graph_dir = Path(path_local_graph_dir)
        self.tran_local_graph_dir = Path(tran_local_graph_dir)
        self.use_path_local = bool(use_path_local)
        self.use_tran_local = bool(use_tran_local)
        super().__init__(**kwargs)

    def resplit_data(self, fold_idx=0):
        # V5 controls the 339-patient cohort, stratification, and mutation panel.
        base_train, base_val, _, _, _, _ = super().resplit_data(fold_idx)
        tran_fold = self.tran_local_graph_dir / f"fold_{fold_idx}"
        train_dataset = MedicalDataset(
            base_train, self.path_local_graph_dir, tran_fold,
            self.use_path_local, self.use_tran_local,
        )
        val_dataset = MedicalDataset(
            base_val, self.path_local_graph_dir, tran_fold,
            self.use_path_local, self.use_tran_local,
        )
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=True
        )
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False
        )
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, sampler=train_sampler,
            num_workers=self.num_workers, pin_memory=self.pin_mem,
            drop_last=len(train_dataset) > self.batch_size,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, sampler=val_sampler,
            num_workers=self.num_workers, pin_memory=self.pin_mem, drop_last=False,
        )
        return train_dataset, val_dataset, train_loader, val_loader, train_sampler, val_sampler
