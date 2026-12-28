import json
import logging
import os
from logging import NullHandler

from easy_to_markdown import pkg
from easy_to_markdown.generate.layout_parsing import LayoutParsing, ParsingInfo
from easy_to_markdown.generate.to_md import MarkdownJsonWriter, MarkdownWriter
from easy_to_markdown.llm_model import APIModelConfig
from easy_to_markdown.pkg.load_config import build_config
from easy_to_markdown.pkg.pdf_to_image import PdfInfo, PdfToImage

logger = logging.getLogger(__name__)
logger.addHandler(NullHandler())


async def cli_run_command(args):
    config = build_config(args)

    if config.io.temp_dir is not None:
        pkg.PdfTempDir = config.io.temp_dir

    if config.io.output is not None:
        pkg.MDDir = config.io.output

    if args.test_config:
        logger.info(f"config --> {config}")
        return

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
            max_retry=config.llm.max_retry,
            workers=config.llm.workers,
        )
        if len(config.llm.base_url) > 0 and config.llm.model is not None
        else None
    )

    parsing_info = ParsingInfo(
        device=config.parse.device,
        llm_conf=api_model_config,
        conf=config.parse.conf,
        padding=config.parse.padding,
        max_retry=config.parse.max_retry,
        font_scale=config.parse.font_scale,
        font_space=config.parse.font_space,
        border_space=config.parse.border_space,
        border_line=config.parse.border_line,
        font_pos_step=config.parse.font_pos_step,
        thickness=config.parse.thickness,
    )

    layout = LayoutParsing(parsing_info=parsing_info)
    results = await layout.run(
        image_list=image_info.img_info, output_dir=image_info.output_dir
    )

    if config.debug:
        json_data = [r.model_dump() for r in results]
        json_str = json.dumps(json_data, ensure_ascii=False, indent=2)
        with open(
            os.path.join(image_info.output_dir, "layout_result.json"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(json_str)

    md_json_writer = MarkdownJsonWriter(
        output_dir=str(pkg.MDDir),
        tolerance=config.md.tolerance,
        ignore_labels=config.md.ignore_labels,
        ignore_header=config.md.ignore_header,
        ignore_footer=config.md.ignore_footer,
        is_merge=config.md.is_merge,
        llm_conf=api_model_config,
    )

    md_json_info = await md_json_writer.run(results)

    with MarkdownWriter(file_path=os.path.join(pkg.MDDir, "md_result.md")) as md_writer:
        for file_result in md_json_info.children:
            md_writer.write_list(file_result)
