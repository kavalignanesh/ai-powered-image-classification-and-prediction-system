import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app import data_utils


def png_bytes(color):
    output = io.BytesIO()
    Image.new("RGB", (2, 2), color=color).save(output, format="PNG")
    return output.getvalue()


def zip_with(entries):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return output.getvalue()


class DatasetUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name) / "data"
        self.patch_data_dir = patch.object(data_utils, "DATA_DIR", self.data_dir)
        self.patch_data_dir.start()

    def tearDown(self):
        self.patch_data_dir.stop()
        self.temp_dir.cleanup()

    def test_valid_archive_creates_train_and_validation_splits(self):
        data = zip_with([
            (f"{label}/{index}.png", png_bytes((index * 20, 30, 40)))
            for label in ("cat", "dog")
            for index in (1, 2)
        ])

        data_utils.unpack_zip_and_split(data)

        for label in ("cat", "dog"):
            self.assertEqual(len(list((self.data_dir / "train" / label).iterdir())), 1)
            self.assertEqual(len(list((self.data_dir / "val" / label).iterdir())), 1)

    def test_rejects_path_traversal_without_replacing_existing_data(self):
        existing = self.data_dir / "raw" / "cat" / "keep.png"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(png_bytes((10, 20, 30)))
        archive = zip_with([("../escaped.png", png_bytes((1, 2, 3)))])

        with self.assertRaisesRegex(ValueError, "unsafe file path"):
            data_utils.unpack_zip_and_split(archive)

        self.assertTrue(existing.exists())
        self.assertFalse(self.data_dir.parent.joinpath("escaped.png").exists())

    def test_rejects_invalid_image_without_replacing_existing_data(self):
        existing = self.data_dir / "raw" / "cat" / "keep.png"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(png_bytes((10, 20, 30)))

        with self.assertRaisesRegex(ValueError, "Invalid image"):
            data_utils.unpack_zip_and_split(zip_with([("cat/bad.png", b"not an image")]))

        self.assertTrue(existing.exists())

    def test_rejects_archive_over_upload_limit_before_extraction(self):
        with patch.object(data_utils, "MAX_ARCHIVE_BYTES", 4):
            with self.assertRaisesRegex(ValueError, "upload limit"):
                data_utils.unpack_zip_and_split(b"12345")
        self.assertFalse(self.data_dir.exists())

    def test_rejects_invalid_validation_ratios(self):
        archive = zip_with([("cat/one.png", png_bytes((1, 2, 3)))])
        for ratio in (0, 1, -0.1):
            with self.subTest(ratio=ratio), self.assertRaisesRegex(ValueError, "Validation ratio"):
                data_utils.unpack_zip_and_split(archive, val_ratio=ratio)

    def test_rejects_non_image_entries(self):
        with self.assertRaisesRegex(ValueError, "Unsupported dataset file"):
            data_utils.unpack_zip_and_split(zip_with([("cat/readme.txt", b"text")]))

    def test_single_image_rejects_unsafe_class_label(self):
        with self.assertRaisesRegex(ValueError, "Class label"):
            data_utils.save_single_image("../outside", png_bytes((10, 20, 30)))


if __name__ == "__main__":
    unittest.main()
