#!/usr/bin/env python3
"""Build fixed CMPhysBench train/validation/test splits by item id."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TRAIN_IDS = (
    "1,8,10,13,16,21,24,26,29,37,38,40,42,45,49,52,56,61,63,65,67,68,74,76,78,87,89,92,93,98,"
    "103,106,108,113,115,120,126,127,128,130,133,134,142,145,147,150,160,165,166,172,174,199,"
    "201,203,207,209,217,219,220,221,222,223,228,229,232,238,243,246,247,251,253,257,258,261,"
    "268,276,277,278,281,285,286,292,293,294,295,302,305,307,308,309,315,320,329,334,337,340,"
    "341,344,345,346,347,348,354,356,357,361,367,368,370,376,383,386,389,391,392,401,403,405,"
    "407,413,415,416,421,422,423,436,443,444,445,448,450,452,455,466,471,472,473,475,481,483,"
    "484,496,498,500,502,503,506,518,519,520"
)
VALIDATION_IDS = (
    "4,6,9,11,12,14,18,25,28,30,31,34,36,39,46,50,58,62,64,69,71,73,75,79,80,83,84,86,88,97,"
    "99,101,110,114,117,118,121,123,125,131,135,139,146,149,152,153,154,155,156,157,158,159,"
    "163,167,168,175,177,179,184,187,191,192,193,194,197,204,206,212,213,224,233,236,240,249,"
    "256,262,266,267,269,272,275,280,283,284,290,297,298,303,310,316,323,325,328,330,331,335,"
    "338,342,343,351,353,360,363,372,374,375,378,379,380,388,393,395,396,402,408,409,410,412,"
    "419,420,424,430,431,432,438,439,440,446,453,456,458,462,463,468,470,474,476,479,485,487,"
    "489,490,492,495,505,509,511,512,513,517"
)
TEST_IDS = (
    "2,3,5,7,15,17,19,20,22,23,27,32,33,35,41,43,44,47,48,51,53,54,55,57,59,60,66,70,72,77,"
    "81,82,85,90,91,94,95,96,100,102,104,105,107,109,111,112,116,119,122,124,129,132,136,137,"
    "138,140,141,143,144,148,151,161,162,164,169,170,171,173,176,178,180,181,182,183,185,186,"
    "188,189,190,195,196,198,200,202,205,208,210,211,214,215,216,218,225,226,227,230,231,234,"
    "235,237,239,241,242,244,245,248,250,252,254,255,259,260,263,264,265,270,271,273,274,279,"
    "282,287,288,289,291,296,299,300,301,304,306,311,312,313,314,317,318,319,321,322,324,326,"
    "327,332,333,336,339,349,350,352,355,358,359,362,364,365,366,369,371,373,377,381,382,384,"
    "385,387,390,394,397,398,399,400,404,406,411,414,417,418,425,426,427,428,429,433,434,435,"
    "437,441,442,447,449,451,454,457,459,460,461,464,465,467,469,477,478,480,482,486,488,491,"
    "493,494,497,499,501,504,507,508,510,514,515,516"
)


def parse_ids(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part.strip()]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed CMPhysBench dataset splits.")
    parser.add_argument("--source", default="CMPhysBench/CMPhysBench.json")
    parser.add_argument("--train-out-dir", default="workspace/datasets")
    parser.add_argument("--private-out-dir", default="private_workspace/datasets")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = Path(args.source)
    train_out_dir = Path(args.train_out_dir)
    private_out_dir = Path(args.private_out_dir)

    with source.open(encoding="utf-8") as f:
        records = json.load(f)

    by_id = {int(record["id"]): record for record in records}
    splits = {
        "train": parse_ids(TRAIN_IDS),
        "validation": parse_ids(VALIDATION_IDS),
        "test": parse_ids(TEST_IDS),
    }

    all_split_ids = [item_id for ids in splits.values() for item_id in ids]
    if len(all_split_ids) != len(set(all_split_ids)):
        raise ValueError("Split ids contain duplicates or overlap across splits.")
    missing = sorted(set(all_split_ids) - set(by_id))
    if missing:
        raise ValueError(f"Split ids missing from source dataset: {missing}")
    uncovered = sorted(set(by_id) - set(all_split_ids))
    if uncovered:
        raise ValueError(f"Source dataset ids not covered by splits: {uncovered}")

    write_json(private_out_dir / "split_ids.json", splits)
    for split_name, ids in splits.items():
        out_dir = train_out_dir if split_name == "train" else private_out_dir
        write_json(out_dir / f"{split_name}.json", [by_id[item_id] for item_id in ids])
        write_json(out_dir / f"{split_name}_ids.json", ids)
        print(f"{split_name}: {len(ids)}")
    print(f"total: {len(all_split_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
