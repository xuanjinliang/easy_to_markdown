import unittest

from easy_to_markdown import pkg
from easy_to_markdown.generate.download_model import download_model


class TestDownloadModel(unittest.TestCase):
    def test_download(self):
        download_model(
            repo_id="PaddlePaddle/PP-DocLayoutV4",
            filename="paddle_test/PP-DocLayoutV4",
        )

    def test_pkg_dir(self):
        print(f"model_dir --> {pkg.ModelDir}")
        print(f"pdf_temp_dir --> {pkg.PdfTempDir}")
        print(f"prompt_dir --> {pkg.PromptDir}")
