import logging
import os
from logging import NullHandler
from pathlib import Path

from huggingface_hub import snapshot_download

from easy_to_markdown import pkg

logger = logging.getLogger(__name__)
logger.addHandler(NullHandler())


def download_model(repo_id: str, filename: str):
    output_dir = Path(os.path.join(pkg.ModelDir, pkg.Paddle, filename))
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    model_path = snapshot_download(
        repo_id=repo_id,
        local_dir=os.path.join(pkg.ModelDir, filename),
    )

    logger.info(f"{repo_id} --> {model_path!s}")


def request_model_config() -> list[dict[str, str]]:
    config = [
        {
            "repo_id": "PaddlePaddle/PP-DocLayoutV4",
            "filename": "PP-DocLayoutV4",
        },
        {
            "repo_id": "PaddlePaddle/PaddleOCR-VL-1.8",
            "filename": "PaddleOCR-VL-1.8",
        },
        {
            "repo_id": "PaddlePaddle/PP-LCNet_x1_0_table_cls",
            "filename": "PP-LCNet_x1_0_table_cls",
        },
        {
            "repo_id": "PaddlePaddle/PP-LCNet_x1_0_textline_ori",
            "filename": "PP-LCNet_x1_0_textline_ori",
        },
        {
            "repo_id": "PaddlePaddle/PP-OCRv6_medium_det",
            "filename": "PP-OCRv6_medium_det",
        },
        {
            "repo_id": "PaddlePaddle/PP-OCRv6_medium_rec",
            "filename": "PP-OCRv6_medium_rec",
        },
        {
            "repo_id": "PaddlePaddle/RT-DETR-L_wired_table_cell_det",
            "filename": "RT-DETR-L_wired_table_cell_det",
        },
        {
            "repo_id": "PaddlePaddle/RT-DETR-L_wireless_table_cell_det",
            "filename": "RT-DETR-L_wireless_table_cell_det",
        },
    ]

    return config


async def get_all_model():
    model_list = request_model_config()

    for item in model_list:
        repo_id = item.get("repo_id", None)
        filename = item.get("filename", None)

        if repo_id is None or filename is None:
            continue

        download_model(repo_id=repo_id, filename=filename)
