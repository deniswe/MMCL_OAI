#!/usr/bin/env python3

import argparse
import csv
import re
from pathlib import Path
from typing import Optional


DEFAULT_PATIENT_LIST = Path("data/patients_to_use.txt")
DEFAULT_XRAY_ROOT = Path("/vol/miltank/projects/practical_sose26/Osteoarthritis/Xray_1year")
DEFAULT_OUTPUT = Path("data/oai_1year_image_inventory.csv")

OAI_ID_RE = re.compile(r"^9\d{6}$")


def read_patient_ids(path: Path) -> set[str]:
    ids = set()
    with path.open("r") as f:
        for line in f:
            value = line.strip()
            if value:
                ids.add(value)
    return ids


def extract_patient_id(path: Path) -> Optional[str]:
    for part in path.parts:
        if OAI_ID_RE.match(part):
            return part
    return None


def parse_local_image_path(path: Path, download_root: Path) -> dict[str, str]:
    rel = path.relative_to(download_root)
    parts = rel.parts

    # Expected:
    # image03/12m/1.E.1/9093244/20070126/001
    return {
        "image_group": parts[0] if len(parts) > 0 else "",
        "visit": parts[1] if len(parts) > 1 else "",
        "modality": parts[2] if len(parts) > 2 else "",
        "ID": extract_patient_id(path) or "",
        "exam_date": parts[4] if len(parts) > 4 else "",
        "filename": parts[-1] if parts else path.name,
    }


def load_s3_links(path: Path) -> dict[str, list[str]]:
    links_by_id: dict[str, list[str]] = {}
    if not path.exists():
        return links_by_id

    with path.open("r") as f:
        for line in f:
            link = line.strip()
            if not link:
                continue
            patient_id = extract_patient_id(Path(link))
            if patient_id:
                links_by_id.setdefault(patient_id, []).append(link)
    return links_by_id


def build_inventory(
    patient_list: Path,
    xray_root: Path,
    output: Path,
) -> None:
    download_root = xray_root / "download"
    link_file = xray_root / "xray_s3_links.txt"

    allowed_ids = read_patient_ids(patient_list)
    s3_links_by_id = load_s3_links(link_file)

    rows = []
    all_local_files = [p for p in download_root.rglob("*") if p.is_file()]

    for path in sorted(all_local_files):
        # Ignore downloader/debug text files.
        if path.suffix.lower() == ".txt":
            continue

        info = parse_local_image_path(path, download_root)
        patient_id = info["ID"]
        if not patient_id or patient_id not in allowed_ids:
            continue

        links = s3_links_by_id.get(patient_id, [])
        rows.append({
            "ID": patient_id,
            "visit": info["visit"],
            "modality": info["modality"],
            "image_group": info["image_group"],
            "exam_date": info["exam_date"],
            "filename": info["filename"],
            "local_path": str(path),
            "s3_link": links[0] if links else "",
            "num_s3_links_for_patient": len(links),
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "ID",
        "visit",
        "modality",
        "image_group",
        "exam_date",
        "filename",
        "local_path",
        "s3_link",
        "num_s3_links_for_patient",
    ]

    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    patient_ids_with_images = {row["ID"] for row in rows}
    missing_ids = sorted(allowed_ids - patient_ids_with_images)

    print(f"Patient IDs requested: {len(allowed_ids)}")
    print(f"Local files scanned: {len(all_local_files)}")
    print(f"Matched image rows: {len(rows)}")
    print(f"Patients with at least one image: {len(patient_ids_with_images)}")
    print(f"Patients without local image: {len(missing_ids)}")
    print(f"Saved inventory: {output}")

    if rows:
        print("First matched row:")
        print(rows[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--patient-list", type=Path, default=DEFAULT_PATIENT_LIST)
    parser.add_argument("--xray-root", type=Path, default=DEFAULT_XRAY_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    build_inventory(
        patient_list=args.patient_list,
        xray_root=args.xray_root,
        output=args.output,
    )


if __name__ == "__main__":
    main()
