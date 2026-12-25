import json
import os
import unittest
from pathlib import Path

from easy_to_markdown import pkg
from easy_to_markdown.generate import FileParsingResult
from easy_to_markdown.llm_model import APIModelConfig
from easy_to_markdown.mode_interface.llm.local_llm import LocalLLM


class TestPPOcr(unittest.IsolatedAsyncioTestCase):
    model_path = os.path.join(pkg.ModelDir, "qwen_mlx", "Qwen3-VL-8B-Instruct-8bit")

    async def test_table_classification(self):
        path_obj = os.path.join(pkg.PromptDir, "table_classification.md")
        system_info = Path(path_obj).read_text(encoding="utf-8")

        dir_path = Path(
            os.path.join(
                pkg.PdfTempDir,
                "aws_2023_ba386fee-02ce-4f61-85d4-5e85926ce159",
                "crops_img",
            )
        )
        image_path = os.path.join(dir_path, "page_3", "3_table.webp")

        local_llm = LocalLLM(
            config=APIModelConfig(
                model=self.model_path,
                temperature=0,
                base_url="http://localhost:8777/v1",
                api_key="not-needed",
            )
        )

        message = local_llm.set_message(prompt=system_info, image_list=[image_path])
        results = await local_llm.predict(messages=[message])
        print(results)

    async def test_local_llm(self):
        path_obj = os.path.join(pkg.PromptDir, "doc_assistant.md")
        system_info = Path(path_obj).read_text(encoding="utf-8")

        file_dir = os.path.join(
            pkg.PdfTempDir, "aws_2023_ba386fee-02ce-4f61-85d4-5e85926ce159"
        )
        with open(
            os.path.join(file_dir, "layout_result.json"), "r", encoding="utf-8"
        ) as f:
            data = json.load(f)

        file_parsing_result_list = [
            FileParsingResult.model_validate(item) for item in data
        ]

        file_parsing_result_list = file_parsing_result_list[:1]

        local_llm = LocalLLM(
            config=APIModelConfig(
                model=self.model_path,
                temperature=0,
                base_url="http://localhost:8777/v1",
                api_key="not-needed",
            )
        )

        messages = []
        for file_parsing in file_parsing_result_list:
            for block in file_parsing.blocks:
                if block.remove:
                    continue

                llm_crop_path = block.llm_crop_path
                if llm_crop_path is None:
                    continue

                ocr_content = block.ocr_content
                if ocr_content is None:
                    continue

                content = ocr_content.content
                bbox = ocr_content.bbox

                if (
                    not isinstance(content, list)
                    or not isinstance(bbox, list)
                    or len(content) <= 0
                    or len(bbox) <= 0
                ):
                    continue

                prompt = f"[Ocr Content]\n{content}\n\n[Ocr bbox]\n{bbox}\n"

                message = local_llm.set_message(
                    prompt=prompt, image_list=[llm_crop_path], system_info=system_info
                )
                messages.append(message)

        results = await local_llm.predict(messages=messages)
        print(results)
