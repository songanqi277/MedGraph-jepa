# MedGraph-jepa V8.3 distribution. See NOTICE.md for changes and attribution.
"""Train V8 hierarchical Graph-JEPA without modifying V7.1 files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import yaml

import src.train_rgcn_v6_1_fold_runner as trainer
from src.models.m3_jepe_rgcn_v8_graph_jepa import init_m3jepa as init_v8


CONFIG = ROOT / "configs" / "STAD_full.yaml"
V8_PREFIXES = (
    "external_gene_matrix",
    "opf.reflection_vectors",
    "graph_mask_tokens",
    "graph_node_type.weight",
    "graph_predictor.",
    "target_fusion_layer_0.",
    "target_fusion_layer_1.",
)


def check_align_checkpoints(config: dict, matrices: list[torch.Tensor]) -> None:
    run_dir = Path(config["output_path"]) / config["run_name"]
    for fold, matrix in enumerate(matrices):
        path = run_dir / f"fold_{fold}" / "align-best.pth.tar"
        if not path.is_file():
            raise FileNotFoundError(f"V8 prognosis requires its own ALIGN checkpoint: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        state = saved.get("mm_jepa", saved)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        missing = [
            prefix for prefix in V8_PREFIXES
            if not any(key == prefix or key.startswith(prefix) for key in state)
        ]
        if missing:
            raise RuntimeError(f"V8 fold {fold} checkpoint is not Graph-JEPA: missing {missing}")
        actual = state["external_gene_matrix"]
        if actual.shape != matrix.shape or not torch.equal(actual, matrix.to(actual.dtype)):
            raise RuntimeError(f"V8 fold {fold} uses a different external evidence matrix")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--task", choices=["align", "prognosis"])
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--start-fold", type=int, default=0)
    parsed = parser.parse_args()

    config = yaml.safe_load(parsed.config.read_text(encoding="utf-8"))
    if not 0 <= parsed.start_fold < config["num_folds"]:
        raise ValueError("--start-fold must be within the configured folds")
    config["_start_fold"] = parsed.start_fold
    if parsed.task:
        config["task_mode"] = parsed.task
    if config["task_mode"] not in ("align", "prognosis"):
        raise ValueError("V8 task_mode must be align or prognosis")
    graph_cfg = config.get("graph_jepa")
    if not isinstance(graph_cfg, dict):
        raise ValueError("V8 config requires a graph_jepa mapping")

    knowledge_path = parsed.knowledge or Path(config["external_knowledge_path"])
    if not knowledge_path.is_file():
        raise FileNotFoundError(f"Build frozen external evidence first: {knowledge_path}")
    artifact = torch.load(knowledge_path, map_location="cpu", weights_only=False)
    if artifact.get("schema") != "OS_JEPA_external_gene_evidence_v6_1":
        raise ValueError("Unexpected external evidence artifact schema")

    matrices: list[torch.Tensor] = []
    zeros = torch.zeros(artifact["dimension"], dtype=torch.float32)
    graph_root = Path(config["data"]["mutation_graph_root"])
    for fold in range(config["num_folds"]):
        metadata = torch.load(
            graph_root / f"fold_{fold}" / "_graph_metadata.pt",
            map_location="cpu",
            weights_only=False,
        )
        expected_first_feature = (
            "mutation_binary_01"
            if config.get("data", {}).get("mutation_encoding") == "binary_01"
            else "log1p_mutation_count"
        )
        if metadata.get("feature_names", [None])[0] != expected_first_feature:
            raise ValueError(f"Fold {fold}: expected mutation feature {expected_first_feature}")
        names = metadata["gene_names"]
        matrix = torch.stack([artifact["gene_vectors"].get(name, zeros) for name in names])
        if matrix.size(0) != config["models"]["mutation_num_genes"] or not matrix.abs().any():
            raise RuntimeError(f"Fold {fold} has an invalid mutation PPI panel")
        matrices.append(matrix)

    if config["task_mode"] == "prognosis":
        check_align_checkpoints(config, matrices)

    config["_pass_fold_index"] = True
    def factory(**kwargs):
        fold = kwargs.pop("_fold_index")
        if not 0 <= fold < len(matrices):
            raise ValueError(f"Invalid fold index {fold}")
        return init_v8(
            evidence_gene_matrix=matrices[fold],
            opf_config=config["orthogonal"],
            graph_jepa_config=graph_cfg,
            **kwargs,
        )
    trainer.init_m3jepa = factory
    trainer.main(config)

    # Checkpoint-resumed fold models may load without invoking init_m3jepa again.

if __name__ == "__main__":
    main()
