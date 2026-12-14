"""重命名 merged_raw_trim20s_step4_autolabel 标注并与 floordata 拼接为统一语义分割总数据集。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (
    COMBINED_DATASET_DIR,
    FLOORDATA_DATASET_DIR,
    MERGED_RAW_AUTOLABEL_DIR,
    resolve_project_path,
)
from segmentation.floordata import (
    build_multi_source_temporal_split,
    discover_floordata_samples,
    load_dataset_source_map,
    merge_labelme_datasets,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--floordata-dir",
        type=Path,
        default=resolve_project_path(FLOORDATA_DATASET_DIR),
        help="原始 floordata 数据集目录（只读，不修改原文件）",
    )
    parser.add_argument(
        "--extra-dir",
        type=Path,
        default=resolve_project_path(MERGED_RAW_AUTOLABEL_DIR),
        help="新整理好的 merged_raw_trim20s_step4_autolabel LabelMe 目录（只读，不修改原文件）",
    )
    parser.add_argument(
        "--extra-source-name",
        type=str,
        default="merged_raw_trim20s_step4_autolabel",
        help="新增数据源在 manifest 中的名称标识",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=resolve_project_path(COMBINED_DATASET_DIR),
        help="拼接后的总数据集输出目录",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="若输出目录已存在则先清空重建",
    )
    args = parser.parse_args()

    manifest = merge_labelme_datasets(
        sources=[
            ("floordata", args.floordata_dir, True),
            (args.extra_source_name, args.extra_dir, False),
        ],
        output_dir=args.output_dir,
        stem_prefix="frame_",
        overwrite=args.overwrite,
    )

    samples = discover_floordata_samples(args.output_dir)
    source_map = load_dataset_source_map(args.output_dir)
    split_preview = build_multi_source_temporal_split(samples, source_map, val_ratio=0.20, target_blocks=24)

    summary = {
        "output_dir": str(args.output_dir),
        "total_samples": manifest["total_samples"],
        "sources": [
            {
                "source_dataset": s["source_dataset"],
                "paired_count": s["paired_count"],
                "empty_shapes_count": s["empty_shapes_count"],
                "excluded_unpaired_png_count": s["excluded_unpaired_png_count"],
                "new_stem_range": s["new_stem_range"],
            }
            for s in manifest["sources"]
        ],
        "label_fixes_count": manifest["label_fixes_count"],
        "unknown_labels": manifest["unknown_labels"],
        "class_frame_counts": manifest["class_frame_counts"],
        "split_preview": {
            "strategy": split_preview["strategy"],
            "train_count": split_preview["train_count"],
            "val_count": split_preview["val_count"],
            "val_ratio_actual": split_preview["val_ratio_actual"],
            "by_source": {
                k: {
                    "train_count": v["train_count"],
                    "val_count": v["val_count"],
                    "val_ratio_actual": v["val_ratio_actual"],
                    "val_block_ids": v["val_block_ids"],
                }
                for k, v in split_preview.get("by_source", {}).items()
            },
            "class_frame_counts": split_preview["class_frame_counts"],
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
