import os
import unittest
from pathlib import Path

from easy_to_markdown import pkg
from easy_to_markdown.mode_interface.formula.recognition import (
    PPFormulaRecognition,
)


class TestFormulaRecognition(unittest.IsolatedAsyncioTestCase):
    def test_pp_formulae_recognition(self):
        dir_path = Path(
            os.path.join(
                pkg.PdfTempDir,
                "demo2_300bbcec-58b2-498f-a7fc-81328a49991c",
                "crops_img",
            )
        )

        image_path1 = os.path.join(dir_path, "page_2", "14_display_formula.webp")
        image_path2 = os.path.join(dir_path, "page_2", "17_display_formula.webp")

        formula_recognition = PPFormulaRecognition()
        results = formula_recognition.predict([image_path1, image_path2])
        for item in results:
            print(f"item={item}")
