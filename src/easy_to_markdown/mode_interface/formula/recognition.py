import os
import re
from typing import Literal

from paddleocr import FormulaRecognition
from paddlex.inference.models.formula_recognition.result import FormulaRecResult

from easy_to_markdown import pkg
from easy_to_markdown.pkg.common import (
    ensure_dir,
)


def fix_cdots(latex: str) -> str:
    latex = latex.replace(",", "")
    return re.sub(r"\\cdots(?=[a-zA-Z])", r"\\cdots ", latex)


class PPFormulaRecognition:
    def __init__(
        self,
        device: Literal["cpu", "cuda:0", "gpu:0"] = "cpu",
    ):
        model_path = os.path.join(pkg.ModelDir, pkg.Paddle, pkg.PPFormulaNetPlusL)

        ensure_dir([model_path])

        enable_hpi: bool = device != "cpu"

        self.model = FormulaRecognition(
            model_name=pkg.PPFormulaNetPlusL,
            model_dir=model_path,
            device=device,
            enable_hpi=enable_hpi,
        )

    @staticmethod
    def process_item(result: FormulaRecResult) -> str:
        rec_formula = result.get("rec_formula", "")
        return f"$$\n{fix_cdots(rec_formula)}\n$$" if rec_formula else ""

    def predict(self, image_list: list[str]) -> list[str]:
        results = self.model.predict(input=image_list, batch_size=1)
        parsing_info_list = [self.process_item(result=result) for result in results]
        return parsing_info_list
