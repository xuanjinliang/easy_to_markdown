import asyncio
import os
from pathlib import Path
from typing import Literal

from paddleocr import TableClassification
from paddlex.inference.models.image_classification.result import TopkResult

from easy_to_markdown import pkg
from easy_to_markdown.llm_model import APIModelConfig
from easy_to_markdown.llm_model.service_api import LLMServiceApi
from easy_to_markdown.mode_interface.table import TableClassificationInterface
from easy_to_markdown.pkg.common import chunk_list


class PPTableClassification(TableClassificationInterface):
    def __init__(self, device: Literal["cpu", "cuda:0", "gpu:0"] = "cpu"):
        model_path = os.path.join(pkg.ModelDir, pkg.Paddle, pkg.PPLCNetTableCls)

        self.model = TableClassification(
            model_name=pkg.PPLCNetTableCls,
            model_dir=model_path,
            device=device,
        )

    @staticmethod
    def process_item(result: TopkResult) -> str | None:
        label_list = result.get("label_names", [])
        score_list = result.get("scores", 0)

        max_score = 0
        label = None
        for i, item in enumerate(label_list):
            if label is None or score_list[i] > max_score:
                max_score = score_list[i]
                label = item

        return label

    async def handle_item(self, image_list: list[str]) -> list[TopkResult]:
        return self.model.predict(input=image_list, batch_size=1)

    async def predict(self, image_list: list[str]) -> list[str | None]:
        tasks = []

        for batch in chunk_list(image_list, 4):
            task = asyncio.create_task(self.handle_item(batch))
            tasks.append(task)

        top_results = await asyncio.gather(*tasks)

        parsing_data = [x for r in top_results for x in r]

        results: list[str | None] = []
        for item in parsing_data:
            results.append(self.process_item(item))

        return results


class LLMTableClassification(TableClassificationInterface):
    def __init__(self, config: APIModelConfig):
        self.llm_model = LLMServiceApi(config=config)
        path_obj = os.path.join(pkg.PromptDir, "table_classification.md")
        self.system_info = Path(path_obj).read_text(encoding="utf-8")

    async def predict(self, image_list: list[str]) -> list[str | None]:
        if not image_list:
            return []

        input_prompt = []
        for image in image_list:
            prompt = self.llm_model.preprocess_image(
                prompt=self.system_info, images=[image]
            )
            input_prompt.append(prompt)

        llm_results = await self.llm_model.request_vllm(messages=input_prompt)

        list_results = []
        targets = ["wired_table", "wireless_table"]
        for item in llm_results:
            if item.success and isinstance(item.result.content, str):
                list_results.append(
                    next((x for x in targets if x in item.result.content), None)
                )
            else:
                list_results.append(None)

        return list_results
