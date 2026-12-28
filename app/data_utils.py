"""Validate uploaded image datasets and maintain train/validation folders."""

import datetime
import io
import random
import re
import shutil
import stat
import tempfile
import uuid
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image, UnidentifiedImageError

from .config import DATA_DIR, VAL_RATIO


MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_EXTRACTED_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_FILES = 5000
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def unpack_zip_and_split(zip_bytes: bytes, val_ratio: float = VAL_RATIO):
    """Safely extract ``class/image`` entries and replace the current dataset.

    The current dataset remains untouched unless the complete archive validates
    and a replacement train/validation split has been prepared successfully.
    """
    if not isinstance(zip_bytes, (bytes, bytearray)) or not zip_bytes:
        raise ValueError("The uploaded dataset archive is empty.")
    if len(zip_bytes) > MAX_ARCHIVE_BYTES:
        raise ValueError("Dataset archive exceeds the 100 MB upload limit.")
    if not 0 < val_ratio < 1:
        raise ValueError("Validation ratio must be greater than zero and less than one.")

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            entries = archive.infolist()
            files = [entry for entry in entries if not entry.is_dir()]
            if not files:
                raise ValueError("The archive contains no images.")
            if len(files) > MAX_ARCHIVE_FILES:
                raise ValueError(f"Archive contains more than {MAX_ARCHIVE_FILES} files.")
            if sum(entry.file_size for entry in files) > MAX_EXTRACTED_BYTES:
                raise ValueError("Dataset expands beyond the 512 MB extraction limit.")

            with tempfile.TemporaryDirectory(
                prefix=f".{DATA_DIR.name}-stage-", dir=DATA_DIR.parent
            ) as temporary:
                staged_data = Path(temporary) / DATA_DIR.name
                raw_dir = staged_data / "raw"
                seen = set()
                extracted_total = 0

                for entry in entries:
                    normalized_name = entry.filename.replace("\\", "/")
                    archive_path = PurePosixPath(normalized_name)
                    if (
                        archive_path.is_absolute()
                        or any(part in {"..", ""} or ":" in part for part in archive_path.parts)
                    ):
                        raise ValueError("Archive contains an unsafe file path.")
                    if entry.is_dir():
                        continue
                    if len(archive_path.parts) != 2:
                        raise ValueError("Images must be stored as class_name/image_file.")
                    if stat.S_ISLNK(entry.external_attr >> 16):
                        raise ValueError("Archive symlinks are not allowed.")
                    if archive_path.suffix.lower() not in IMAGE_EXTENSIONS:
                        raise ValueError(f"Unsupported dataset file: {entry.filename}")
                    if archive_path.as_posix() in seen:
                        raise ValueError("Archive contains duplicate file paths.")
                    seen.add(archive_path.as_posix())

                    destination = raw_dir.joinpath(*archive_path.parts)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    file_size = 0
                    with archive.open(entry) as source, destination.open("xb") as output:
                        while chunk := source.read(1024 * 1024):
                            file_size += len(chunk)
                            extracted_total += len(chunk)
                            if file_size > entry.file_size or extracted_total > MAX_EXTRACTED_BYTES:
                                raise ValueError("Dataset exceeds its declared extraction size.")
                            output.write(chunk)
                    if file_size != entry.file_size:
                        raise ValueError("Archive file size did not match its contents.")
                    try:
                        with Image.open(destination) as image:
                            image.verify()
                    except (UnidentifiedImageError, OSError) as error:
                        raise ValueError(f"Invalid image file: {entry.filename}") from error

                refresh_train_val_split(val_ratio, data_dir=staged_data)
                _replace_dataset(staged_data)
    except zipfile.BadZipFile as error:
        raise ValueError("Uploaded dataset is not a valid ZIP archive.") from error


def _replace_dataset(staged_data: Path) -> None:
    backup = DATA_DIR.with_name(f"{DATA_DIR.name}.backup-{uuid.uuid4().hex}")
    moved_existing = False
    try:
        if DATA_DIR.exists():
            DATA_DIR.replace(backup)
            moved_existing = True
        staged_data.replace(DATA_DIR)
    except OSError:
        if moved_existing and backup.exists() and not DATA_DIR.exists():
            backup.replace(DATA_DIR)
        raise
    else:
        if moved_existing:
            shutil.rmtree(backup)


def save_single_image(label: str, img_bytes: bytes) -> str:
    label = label.strip() if isinstance(label, str) else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", label):
        raise ValueError("Class label may contain only letters, numbers, underscores, and hyphens.")
    cls_dir = DATA_DIR / "raw" / label
    cls_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d%H%M%S%f")
    fp = cls_dir / f"{ts}-{uuid.uuid4().hex}.jpg"
    with Image.open(io.BytesIO(img_bytes)) as image:
        image.convert("RGB").save(fp, "JPEG", quality=95)
    return str(fp)


def refresh_train_val_split(val_ratio: float = VAL_RATIO, *, data_dir: Path | None = None):
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    if not 0 < val_ratio < 1:
        raise ValueError("Validation ratio must be greater than zero and less than one.")

    raw_dir = data_dir / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Training data not found: {raw_dir}")

    classes = []
    for class_dir in sorted(raw_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        images = sorted(path for path in class_dir.iterdir() if path.is_file())
        if not images:
            continue
        if len(images) < 2:
            raise ValueError(f"Class {class_dir.name} needs at least two images for a split.")
        classes.append((class_dir, images))

    if not classes:
        raise ValueError("No class images found for the split.")

    for subset in ("train", "val"):
        directory = data_dir / subset
        if directory.exists():
            shutil.rmtree(directory)

    rng = random.Random(42)
    for class_dir, images in classes:
        rng.shuffle(images)
        split_at = min(len(images) - 1, max(1, int(len(images) * val_ratio)))
        validation_images = images[:split_at]
        training_images = images[split_at:]

        for subset, files in (("train", training_images), ("val", validation_images)):
            output_dir = data_dir / subset / class_dir.name
            output_dir.mkdir(parents=True, exist_ok=True)
            for image_path in files:
                shutil.copy2(image_path, output_dir / image_path.name)
