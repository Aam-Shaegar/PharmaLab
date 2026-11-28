import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import fetch_data


class DataDownloadTests(unittest.TestCase):
    def test_download_verifies_before_publishing_and_preserves_existing_file(self):
        content = b"ID,SMILES\n1,CCO\n"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps({
                    "filename": "data.csv",
                    "download_url": "https://dataverse.harvard.edu/api/access/datafile/3407241",
                    "size_bytes": len(content),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }),
                encoding="utf-8",
            )
            dataset = root / "data.csv"
            with patch.object(fetch_data, "MANIFEST_PATH", manifest_path):
                with patch.object(fetch_data, "urlopen", return_value=io.BytesIO(b"incomplete")):
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        fetch_data.fetch()
                self.assertEqual(list(root.iterdir()), [manifest_path])
                with patch.object(fetch_data, "urlopen", return_value=io.BytesIO(content)):
                    self.assertEqual(fetch_data.fetch(), dataset)
                with patch.object(fetch_data, "urlopen") as network:
                    self.assertEqual(fetch_data.fetch(), dataset)
                    dataset.write_bytes(b"local edit")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        fetch_data.fetch()
                    self.assertEqual(dataset.read_bytes(), b"local edit")
                    network.assert_not_called()
