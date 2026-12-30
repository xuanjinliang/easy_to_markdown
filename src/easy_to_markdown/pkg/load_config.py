import argparse
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class BaseConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )


class IOConfig(BaseConfig):
    input: Path
    temp_dir: Path | None = None
    output: Path | None = None


class PDFConfig(BaseConfig):
    dpi: int = Field(default=200, gt=0)
    img_suffix: str = "webp"


class LLMConfig(BaseConfig):
    model: str | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    base_url: str = ""
    api_key: str = ""
    max_retry: int = Field(default=3, ge=1)
    workers: int = Field(default=4, ge=1)


class ParseConfig(BaseConfig):
    device: Literal["cpu", "cuda:0", "gpu:0"] = "cpu"
    conf: float = Field(default=0.25, gt=0, le=1)
    padding: int = Field(default=5, ge=0)
    max_retry: int = Field(default=3, ge=1)
    font_scale: float = Field(default=0.6, gt=0.1)
    font_space: int = Field(default=4, ge=1)
    border_space: int = Field(default=4, ge=1)
    border_line: int = Field(default=2, ge=1)
    font_pos_step: int = Field(default=10, ge=1)
    thickness: int = Field(default=2, ge=1)


class MarkdownConfig(BaseConfig):
    tolerance: float = Field(default=5, gt=0, le=20)
    ignore_labels: list[str] | None = None
    ignore_header: bool = True
    ignore_footer: bool = True
    is_merge: bool = True


class ConvertConfig(BaseConfig):
    debug: bool = False
    io: IOConfig
    pdf: PDFConfig = Field(default_factory=PDFConfig)
    parse: ParseConfig = Field(default_factory=ParseConfig)
    md: MarkdownConfig = Field(default_factory=MarkdownConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)


def load_config(config_path: str | None) -> dict:
    if not config_path:
        return {}

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_config(args: argparse.Namespace) -> ConvertConfig:
    config = load_config(args.config)

    # PDF
    pdf_config = config.setdefault("pdf", {})
    pdf_config["dpi"] = (
        args.pdf_dpi if args.pdf_dpi is not None else pdf_config.get("dpi", 200)
    )
    pdf_config["img_suffix"] = (
        args.pdf_img_suffix
        if args.pdf_img_suffix is not None
        else pdf_config.get("img_suffix", "webp")
    )

    # LLM
    llm_config = config.setdefault("llm", {})

    for key in ("model", "temperature", "base_url", "api_key"):
        value = getattr(args, key, None)

        if value is not None:
            llm_config[key] = value

    api_key = args.api_key or os.getenv("LLM_API_KEY")

    if api_key is not None:
        llm_config.setdefault("api_key", api_key)

    return ConvertConfig(
        debug=args.debug,
        io=IOConfig(
            input=args.input,
            temp_dir=args.temp_dir,
            output=args.output,
        ),
        pdf=PDFConfig(
            dpi=pdf_config["dpi"],
            img_suffix=pdf_config["img_suffix"],
        ),
        parse=config.get("parse", {}),
        md=config.get("markdown", {}),
        llm=LLMConfig(
            model=llm_config["model"],
            temperature=llm_config["temperature"],
            base_url=llm_config["base_url"],
            api_key=llm_config["api_key"],
        ),
    )
