"""Re-encode the full model's existing PPI panels using binary indicators."""
import argparse
from pathlib import Path

import torch
import yaml


def sample_vector(vectors, sample_id):
    sample_id = str(sample_id)
    for key in (sample_id, sample_id[:15], sample_id[:12]):
        if key in vectors:
            return vectors[key]
    raise KeyError(f'No binary mutation vector for {sample_id}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--binary-config", type=Path, required=True)
    parser.add_argument("--cancer", choices=["STAD", "BRCA"], required=True)
    parser.add_argument("--genome-dir", type=Path, default=Path("data/TCGA/TCGA_genome"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    binary = yaml.safe_load(args.binary_config.read_text())
    if cfg["models"]["mutation_feature_dim"] != 20:
        parser.error("Expected the full model with 20 features in --config")
    if binary["data"].get("mutation_encoding") != "binary_01" or binary["models"]["mutation_feature_dim"] != 1:
        parser.error("Expected binary_01 and mutation_feature_dim = 1 in --binary-config")
    if cfg["num_folds"] != binary["num_folds"] or cfg["seed"] != binary["seed"] or cfg["data"]["csv_path"] != binary["data"]["csv_path"]:
        parser.error("Both configurations must refer to the same cohort and folds")
    cancer = args.cancer
    source = Path(cfg['data']['mutation_graph_root'])
    vector_path = args.genome_dir / f'TCGA-{cancer}.pt'
    gene_path = args.genome_dir / f'TCGA-{cancer}_gene_list.txt'
    vectors = torch.load(vector_path, map_location='cpu', weights_only=False)
    gene_names = gene_path.read_text().splitlines()
    if not vectors or not gene_names or len(gene_names) != len(set(gene_names)):
        raise ValueError(f'{cancer}: gene list and vector dimensions do not agree')
    gene_index = {gene: i for i, gene in enumerate(gene_names)}
    target = Path(binary["data"]["mutation_graph_root"])
    if target.exists():
        raise FileExistsError(f"Choose a new binary graph directory: {target}")
    total = 0
    for fold in range(cfg["num_folds"]):
        src_fold = source / f'fold_{fold}'
        dst_fold = target / f'fold_{fold}'
        metadata = torch.load(src_fold / '_graph_metadata.pt', map_location='cpu', weights_only=False)
        panel = metadata['gene_names']
        missing = [gene for gene in panel if gene not in gene_index]
        if missing:
            raise ValueError(f'{cancer} fold {fold}: {len(missing)} graph genes absent from binary vector')
        indices = torch.tensor([gene_index[gene] for gene in panel], dtype=torch.long)
        metadata['node_feature_dim'] = 1
        metadata['feature_names'] = ['mutation_binary_01']
        metadata['mutation_encoding'] = 'binary_gene_indicator'
        metadata.pop('alphagenome_features', None)
        metadata.pop('alphagenome_cache', None)
        dst_fold.mkdir(parents=True, exist_ok=True)
        torch.save(metadata, dst_fold / '_graph_metadata.pt')
        for sid in metadata["cohort_sample_ids"]:
            if Path(str(sid)).name != str(sid):
                raise ValueError("Invalid sample ID in graph metadata")
            src_file = src_fold / f"{sid}.pt"
            graph = torch.load(src_file, map_location='cpu', weights_only=False)
            vector = torch.as_tensor(sample_vector(vectors, graph.get('sample_id', src_file.stem))).float().reshape(-1)
            if vector.numel() != len(gene_names) or not torch.all((vector == 0) | (vector == 1)):
                raise ValueError(f'{cancer}: invalid 0/1 vector for {src_file.name}')
            indicator = vector.index_select(0, indices)
            graph['x'] = indicator.reshape(-1, 1).contiguous()
            torch.save(graph, dst_fold / src_file.name)
            total += 1
    print(f'{cancer}: wrote {total} patient-fold graphs to {target}; {len(gene_index)} source genes, binary features')


if __name__ == "__main__":
    main()
