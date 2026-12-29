import logging
import os
from logging import NullHandler
from pathlib import Path

from huggingface_hub import snapshot_download

from easy_to_markdown import pkg

logger = logging.getLogger(__name__)
logger.addHandler(NullHandler())


def download_model(repo_id: str, filename: str):
    output_dir = Path(os.path.join(pkg.ModelDir, filename))
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    model_path = snapshot_download(
        repo_id=repo_id,
        local_dir=output_dir,
    )

    logger.info(f"{repo_id} --> {model_path!s}")


def request_model_config() -> list[dict[str, str]]:
    config = [
        {
            "repo_id": f"PaddlePaddle/{pkg.PPDocLayout}",
            "filename": f"{pkg.Paddle}/{pkg.PPDocLayout}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.PPPaddleOCRDir}",
            "filename": f"{pkg.Paddle}/{pkg.PPPaddleOCRDir}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.PPLCNetTableCls}",
            "filename": f"{pkg.Paddle}/{pkg.PPLCNetTableCls}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.PPLCNetTextlineOri}",
            "filename": f"{pkg.Paddle}/{pkg.PPLCNetTextlineOri}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.PPOCRv6MediumDet}",
            "filename": f"{pkg.Paddle}/{pkg.PPOCRv6MediumDet}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.PPOCRv6MediumRec}",
            "filename": f"{pkg.Paddle}/{pkg.PPOCRv6MediumRec}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.RTDETRLWiredTable}",
            "filename": f"{pkg.Paddle}/{pkg.RTDETRLWiredTable}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.RTDETRLWirelessTable}",
            "filename": f"{pkg.Paddle}/{pkg.RTDETRLWirelessTable}",
        },
        {
            "repo_id": f"PaddlePaddle/{pkg.PPFormulaNetPlusL}",
            "filename": f"{pkg.Paddle}/{pkg.PPFormulaNetPlusL}",
        },
    ]

    return config


async def get_all_model(args=None):
    model_list = request_model_config()

    for item in model_list:
        repo_id = item.get("repo_id", None)
        filename = item.get("filename", None)

        if repo_id is None or filename is None:
            continue

        download_model(repo_id=repo_id, filename=filename)
