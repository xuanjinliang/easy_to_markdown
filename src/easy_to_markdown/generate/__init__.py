from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from easy_to_markdown.llm_model import ModelInfo
from easy_to_markdown.mode_interface.layout import LayoutResult
from easy_to_markdown.mode_interface.ocr import OCRContent
from easy_to_markdown.pkg.format_table import Table
from easy_to_markdown.pkg.pdf_to_image import ImageResponse


class ParsingResult(LayoutResult):
    block_label_type: str = ""
    level: int = 0
    block_content: ModelInfo | None = None
    remove: bool = False
    remove_reason: str = ""
    crop_path: str | None = Field(default=None)
    crop_bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    llm_crop_path: str | None = Field(default=None)
    llM_crop_bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)
    ocr_content: OCRContent | None = None
    formula_content: str = ""
    table_model: list[str] = []
    table_info: TableInfo | None = None


class CellInfo(BaseModel):
    uid: int = 0
    cls_id: int = 0
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    label: str = ""
    score: float = 0
    width: float = 0
    height: float = 0
    cx: float = 0
    cy: float = 0
    area: float = 0


class ContainerInfo(BaseModel):
    width: float = 0
    height: float = 0
    bbox: list[float] = Field(..., min_length=4, max_length=4)


class ContainerInfoPath(ContainerInfo):
    image_path: str


class ColumnsInfo(ContainerInfo):
    image_path: str
    crop_info: ContainerInfoPath | None = None
    columns_list: list[CellInfo]
    category_type: Literal["formula", "text", "unknown"] = "text"
    block_content: ModelInfo | None = None
    ocr_content: OCRContent | None = None
    columns_blocks: FileParsingResult | None = None
    remove: bool = False


class RowInfo(ContainerInfo):
    rows_list: list[ColumnsInfo] = []
    remove: bool = False


class TableInfo(ContainerInfo):
    draw_img_path: str
    image_path: str  # Image path
    img_output_dir: str  # Image dir
    table_list: list[RowInfo] = []


class FileParsingResult(BaseModel):
    img_info: ImageResponse
    vis_path: str | None = ""
    blocks: list[ParsingResult]


class TableCellCategory(BaseModel):
    category_type: Literal["formula", "text", "unknown"]
    parsing_result: FileParsingResult | None = None


class MarkdownInfo(BaseModel):
    block_id: int = Field(ge=0)
    block_label: str
    block_bbox: list[float] = Field(..., min_length=4, max_length=4)
    block_label_type: str = ""
    level: int = 0
    block_content: str = ""
    is_html: bool = False
    block_image_content: str | None = Field(default=None)
    table_info: Table | None = None
    merged_position: tuple[int, int] | None = None


class ImgMergeInfo(ImageResponse):
    merge_image_path: str = ""
    merge_position: list[int] = []
    merge_reason: str = ""


class MarkdownFileResult(BaseModel):
    ignore_block_label: list[str] = []
    img_info: list[ImgMergeInfo] = []
    children: list[list[MarkdownInfo]] = []
