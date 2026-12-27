"""Probe a retry after interrupted extraction of the official coco8 archive.

Run with an installed Ultralytics checkout and its normal dependencies:

    python ultralytics_interrupted_extract_probe.py --expect-missing
    python ultralytics_interrupted_extract_probe.py --expect-recovered

The probe uses a temporary Ultralytics config and dataset directory. It fetches
the public coco8 release archive once, then leaves one real training image
extracted in each retry case while the validation images remain absent.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip"


def stage_partial_archive(source: Path, destination: Path) -> None:
    """Copy coco8 into a case directory and extract one training image."""
    destination.mkdir(parents=True)
    shutil.copyfile(source, destination / "coco8.zip")
    with ZipFile(source) as archive:
        train_image = next(
            member
            for member in archive.infolist()
            if member.filename.startswith("coco8/images/train/") and not member.is_dir()
        )
        archive.extract(train_image, destination)
    assert (destination / "coco8/images/train").is_dir()
    assert not (destination / "coco8/images/val").exists()


def main() -> None:
    """Check clean and interrupted extraction using the installed package."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--expect-missing", action="store_true")
    group.add_argument("--expect-recovered", action="store_true")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="ultralytics-coco8-retry-") as temporary:
        root = Path(temporary)
        os.environ["YOLO_CONFIG_DIR"] = str(root / "config")

        from ultralytics import YOLO
        from ultralytics.data.utils import check_det_dataset
        from ultralytics.utils import SETTINGS
        from ultralytics.utils.downloads import safe_download

        asset = safe_download(URL, dir=root / "asset", unzip=False, progress=False)
        with ZipFile(asset) as archive:
            assert any(n.startswith("coco8/images/val/") for n in archive.namelist())

        clean = root / "clean"
        clean.mkdir()
        SETTINGS["datasets_dir"] = str(clean)
        clean_data = check_det_dataset("coco8.yaml")
        assert Path(clean_data["val"]).is_dir()
        print("clean download: validation directory exists")

        converted = root / "converted-argoverse"
        (converted / "images/train").mkdir(parents=True)
        (converted / "images/val").mkdir(parents=True)
        converted_yaml = root / "converted-argoverse.yaml"
        converted_yaml.write_text(
            f"path: {converted}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n",
            encoding="utf-8",
        )
        SETTINGS["datasets_dir"] = str(root / "argoverse-home")
        with patch(
            "ultralytics.data.utils.convert_ndjson_to_yolo_if_needed",
            return_value=str(converted_yaml),
        ):
            argoverse_data = check_det_dataset("Argoverse.yaml")
        assert Path(argoverse_data["val"]) == converted / "images/val"
        print("Argoverse conversion: updated validation path retained")

        partial = root / "partial"
        stage_partial_archive(asset, partial)
        SETTINGS["datasets_dir"] = str(partial)
        partial_data = check_det_dataset("coco8.yaml")
        partial_val_exists = Path(partial_data["val"]).is_dir()
        partial_archive_exists = (partial / "coco8.zip").exists()
        print(f"retry: val_exists={partial_val_exists}, archive_exists={partial_archive_exists}")
        assert not partial_archive_exists  # the downloader removes its ZIP after returning
        assert partial_val_exists is args.expect_recovered

        yolo_dir = root / "yolo"
        stage_partial_archive(asset, yolo_dir)
        SETTINGS["datasets_dir"] = str(yolo_dir)
        try:
            YOLO("yolo26n.yaml").val(
                data="coco8.yaml",
                imgsz=64,
                batch=1,
                device="cpu",
                workers=0,
                plots=False,
                project=str(root / "runs"),
                name="retry",
            )
        except FileNotFoundError as error:
            print(f"YOLO validation: {type(error).__name__}: {error}")
            assert args.expect_missing
        else:
            print("YOLO validation: completed")
            assert args.expect_recovered


if __name__ == "__main__":
    main()
