import os
from typing import Literal

import numpy as np
from paddleocr import TextDetection
from paddlex.inference.models.text_detection.result import TextDetResult

from easy_to_markdown import pkg
from easy_to_markdown.pkg.common import ensure_dir


class PPOcrTextDetection:
    def __init__(
        self,
        device: Literal["cpu", "cuda:0", "gpu:0"] = "cpu",
        thresh: float = 0.3,
        box_thresh: float = 0.5,
    ):
        model_path = os.path.join(pkg.ModelDir, pkg.Paddle)
        ensure_dir(model_path)

        enable_hpi = None
        if device == "cuda:0":
            device = "gpu:0"
            enable_hpi = True

        self.model = TextDetection(
            model_name=pkg.PPOCRv6MediumDet,
            model_dir=os.path.join(model_path, pkg.PPOCRv6MediumDet),
            device=device,
            thresh=thresh,
            box_thresh=box_thresh,
            enable_hpi=enable_hpi,
        )

    @staticmethod
    def process_item(result: TextDetResult) -> list[list[float]]:
        dt_polys = result.get("dt_polys", [])

        if isinstance(dt_polys, np.ndarray) and dt_polys.size > 0:
            result_np = np.concatenate(
                [
                    dt_polys[:, :, 0].min(axis=1, keepdims=True),
                    dt_polys[:, :, 1].min(axis=1, keepdims=True),
                    dt_polys[:, :, 0].max(axis=1, keepdims=True),
                    dt_polys[:, :, 1].max(axis=1, keepdims=True),
                ],
                axis=1,
            )
            return result_np.tolist()

        if isinstance(dt_polys, list) and len(dt_polys) > 0:
            return dt_polys

        return []

    def advanced_recognition(self, image_list: list[str]) -> list[list[list[float]]]:
        if not image_list:
            return []

        results = self.model.predict(input=image_list)

        parsing_info_list = [self.process_item(result=result) for result in results]

        return parsing_info_list
