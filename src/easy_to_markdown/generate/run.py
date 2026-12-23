import re
from pathlib import Path

from easy_to_markdown import pkg
from easy_to_markdown.generate.layout_parsing import LayoutParsing, ParsingInfo
from easy_to_markdown.llm_model import APIModelConfig
from easy_to_markdown.pkg.load_config import build_config
from easy_to_markdown.pkg.pdf_to_image import PdfInfo, PdfToImage


def get_page_number(path: Path) -> int:
    match = re.search(r"\d+", path.stem)

    if match is None:
        raise ValueError(f"Invalid page filename: {path.name}")

    return int(match.group())


async def cli_run_command(args):
    config = build_config(args)

    if config.io.temp_dir is not None:
        pkg.PdfTempDir = config.io.temp_dir

    if config.io.output is not None:
        pkg.MDDir = config.io.output

    print(config)

    pdfToImage = PdfToImage(
        PdfInfo(
            pdf_path=str(config.io.input),
            img_suffix=config.pdf.img_suffix,
            dpi=config.pdf.dpi,
        )
    )
    image_info = pdfToImage.save_image()

    api_model_config = (
        APIModelConfig(
            model=config.llm.model,
            temperature=config.llm.temperature,
            base_url=config.llm.base_url,
            api_key=config.llm.api_key,
        )
        if len(config.llm.base_url) > 0 and config.llm.model is not None
        else None
    )

    parsing_info = ParsingInfo(
        image_list=image_info.img_info,
        llm_conf=api_model_config,
    )

    layout = LayoutParsing(parsing_info=parsing_info)
