"""Build spatial patch graphs from a local manifest of whole slides and UNI2-h weights."""
import argparse
import logging
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import timm
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from honeybee.loaders.Slide.slide import Slide
from honeybee.processors.wsi.patch_extractor import PatchExtractor
from honeybee.processors.wsi.stain_normalization import (
    ReinhardNormalizer,
    STAIN_NORM_TARGETS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def build_uni2_h(device: torch.device, checkpoint: Path) -> torch.nn.Module:
    """Instantiate the original UNI2-h feature extractor."""
    timm_kwargs = {
        "model_name": "vit_giant_patch14_224",
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }

    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing UNI2-h checkpoint: {checkpoint}")

    model = timm.create_model(pretrained=False, **timm_kwargs)
    state_dict = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    return model


def choose_patches(coords: np.ndarray, sample_id: str, max_nodes: int) -> np.ndarray:
    """Select a deterministic subset of patch coordinates per sample."""
    n = len(coords)
    if n <= max_nodes:
        return np.arange(n)

    seed = zlib.crc32(sample_id.encode("utf-8"))
    rng = np.random.default_rng(seed)
    indices = rng.choice(n, size=max_nodes, replace=False)
    return np.sort(indices)


def make_knn_edges(coords: torch.Tensor, k: int = 8) -> torch.Tensor:
    """Build directed spatial neighbor edges without self-loops."""
    n = coords.shape[0]
    if n <= 1:
        return torch.empty((2, 0), dtype=torch.long)

    k = min(k, n - 1)
    dist = torch.cdist(coords.float(), coords.float())
    neighbors = dist.topk(k + 1, largest=False).indices[:, 1:]

    src = torch.arange(n, dtype=torch.long).repeat_interleave(k)
    dst = neighbors.reshape(-1).long()
    return torch.stack([src, dst], dim=0)


def extract_one_slide(
    sample_id: str,
    slide_id: str,
    svs_path: Path,
    model: torch.nn.Module,
    extractor: PatchExtractor,
    normalizer: ReinhardNormalizer,
    image_transform,
    device: torch.device,
    out_dir: Path,
    max_nodes: int,
    knn_k: int,
    batch_size: int,
):
    """Save a single slide graph if it does not exist."""
    out_path = out_dir / f"{sample_id}.pt"

    if out_path.exists():
        logger.info("Skip existing: %s", out_path.name)
        return

    slide = None
    try:
        slide = Slide(str(svs_path))
        slide.detect_tissue(method="otsu_hsv")

        target_level = extractor._resolve_level(slide)
        all_coords = np.asarray(extractor.get_coordinates(slide))

        if len(all_coords) == 0:
            logger.warning("No tissue patches: %s", sample_id)
            return

        selected = choose_patches(all_coords, sample_id, max_nodes)
        coords = all_coords[selected]
        features = []

        with torch.no_grad():
            for start in range(0, len(coords), batch_size):
                batch_coords = coords[start:start + batch_size]

                # Read the tissue patches at the selected coordinates.
                raw_images = extractor._read_patches(
                    slide,
                    batch_coords,
                    target_level,
                )

                batch_tensors = []
                for image in raw_images:
                    try:
                        norm_image = normalizer.transform(image)
                    except Exception:
                        norm_image = image

                    tensor = image_transform(
                        Image.fromarray(np.asarray(norm_image))
                    )
                    batch_tensors.append(tensor)

                batch = torch.stack(batch_tensors).to(
                    device=device,
                    dtype=torch.bfloat16,
                )

                # Average the last two intermediate layers.
                # [2, B, 256, 1536] -> [B, 256, 1536]
                hidden_states = model.get_intermediate_layers(batch, n=2)
                batch_features = torch.stack(hidden_states, dim=0).mean(dim=0)

                # Average the tokens within each patch.
                # [B, 256, 1536] -> [B, 1536]
                batch_features = batch_features.mean(dim=1)

                features.append(batch_features.float().cpu())

                del batch, batch_tensors, raw_images, hidden_states, batch_features
                torch.cuda.empty_cache()

        x = torch.cat(features, dim=0)
        coord_tensor = torch.as_tensor(coords, dtype=torch.int32)

        if x.shape[0] != coord_tensor.shape[0]:
            raise RuntimeError(
                f"{sample_id}: feature/coord count mismatch: "
                f"{x.shape[0]} vs {coord_tensor.shape[0]}"
            )

        edge_index = make_knn_edges(coord_tensor, k=knn_k)

        graph = {
            "x": x.to(torch.float16),                 # [N<=128, 1536]
            "coords": coord_tensor,                   # [N, 2]
            "edge_index": edge_index,                 # [2, E]
            "node_mask": torch.ones(x.shape[0], dtype=torch.bool),
            "local_available": torch.tensor(True),
            "slide_id": slide_id,
            "source_svs_path": str(svs_path),
        }

        torch.save(graph, out_path)
        logger.info(
            "Saved %s | x=%s | edges=%s",
            out_path.name,
            tuple(graph["x"].shape),
            tuple(graph["edge_index"].shape),
        )

    except Exception as exc:
        logger.exception("Failed %s: %s", sample_id, exc)

    finally:
        if slide is not None:
            del slide
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-nodes", type=int, default=128)
    parser.add_argument("--knn-k", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process the first N samples, or all if zero.",
    )
    args = parser.parse_args()

    manifest = Path(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not manifest.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest}")

    if not torch.cuda.is_available():
        raise RuntimeError("UNI2-h extraction requires CUDA.")

    device = torch.device("cuda")
    logger.info("Using GPU: %s", torch.cuda.get_device_name(0))

    df = pd.read_csv(manifest, sep="\t", dtype=str)

    required = {"patient_id", "selected_slide_id", "source_svs_path"}
    if not required.issubset(df.columns):
        raise RuntimeError(f"Manifest is missing required columns. Found: {df.columns.tolist()}")

    # Ignore incomplete slide files.
    df = df[
        df["source_svs_path"].astype(str).str.lower().str.endswith(".svs")
    ].reset_index(drop=True)

    if df["patient_id"].duplicated().any() or not df["patient_id"].str.fullmatch(r"TCGA-[A-Za-z0-9-]+").fillna(False).all():
        raise ValueError("Expected one slide per unique TCGA sample ID")
    if args.limit > 0:
        df = df.iloc[:args.limit]

    logger.info("Will process %d complete WSI files.", len(df))

    model = build_uni2_h(device, args.checkpoint)

    image_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])

    extractor = PatchExtractor(
        patch_size=224,
        stride=224,
        min_tissue_ratio=0.5,
    )

    normalizer = ReinhardNormalizer()
    normalizer.set_target_params(STAIN_NORM_TARGETS["tcga_avg"])

    for _, row in tqdm(df.iterrows(), total=len(df), desc="WSI patch graphs"):
        extract_one_slide(
            sample_id=str(row["patient_id"]),
            slide_id=str(row["selected_slide_id"]),
            svs_path=Path(row["source_svs_path"]),
            model=model,
            extractor=extractor,
            normalizer=normalizer,
            image_transform=image_transform,
            device=device,
            out_dir=out_dir,
            max_nodes=args.max_nodes,
            knn_k=args.knn_k,
            batch_size=args.batch_size,
        )


if __name__ == "__main__":
    main()
