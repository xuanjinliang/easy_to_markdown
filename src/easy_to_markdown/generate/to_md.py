import copy
import os
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import BaseModel

from easy_to_markdown.generate import (
    FileParsingResult,
    ImgMergeInfo,
    MarkdownFileResult,
    MarkdownInfo,
    ModelInfo,
    ParsingResult,
    TableInfo,
)
from easy_to_markdown.generate.set_block_content import SetBlockContent
from easy_to_markdown.llm_model import APIModelConfig
from easy_to_markdown.pkg.common import contains_html, ensure_dir
from easy_to_markdown.pkg.enum_class import BlockType
from easy_to_markdown.pkg.format_table import (
    Table,
    TableCell,
    build_row_mapping,
    compare_header,
    merge_rows,
    merge_table,
)


class Description(BaseModel):
    truncated: bool
    reason: str


class MarkdownWriter:
    def __init__(self, file_path: str):
        self.md_file = open(file_path, "w", encoding="utf-8")

    def write(self, markdown_info: MarkdownInfo):
        content = (
            markdown_info.block_image_content
            if (markdown_info.block_image_content is not None)
            else markdown_info.block_content
        )
        self.md_file.write(content + "\n\n")
        self.md_file.flush()

    def write_list(self, list_markdown_info: list[MarkdownInfo]):
        if len(list_markdown_info) == 0:
            return

        for markdown_info in list_markdown_info:
            if markdown_info.merged_position is None:
                self.write(markdown_info)

    def close(self):
        if not self.md_file.closed:
            self.md_file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class MarkdownJsonWriter:
    def __init__(
        self,
        output_dir: str,
        tolerance: float = 5.0,
        ignore_labels: list[str] | None = None,
        ignore_header: bool = True,
        ignore_footer: bool = True,
        is_merge: bool = True,
        llm_conf: APIModelConfig | None = None,
    ):
        self.output_dir = output_dir
        ensure_dir(output_dir)

        self.tolerance = tolerance

        if is_merge:
            ignore_header = True
            ignore_footer = True

        ignore_labels = [] if ignore_labels is None else ignore_labels
        if ignore_header:
            ignore_labels += [BlockType.HEADER, BlockType.HEADER_IMAGE]

        self.ignore_footer_label = (
            [BlockType.FOOTER, BlockType.FOOTER_IMAGE, BlockType.FOOTNOTE]
            if ignore_footer
            else []
        )

        self.ignore_labels = list(dict.fromkeys(ignore_labels))

        self.is_merge = is_merge
        self.llm_model = (
            SetBlockContent(llm_conf=llm_conf) if llm_conf is not None else None
        )

    def set_content(self, block: ParsingResult) -> MarkdownInfo | None:
        if len(self.ignore_labels) > 0 and block.block_label in self.ignore_labels:
            return None

        markdown_info = MarkdownInfo(
            block_id=block.block_id,
            block_label=block.block_label,
            block_bbox=block.block_bbox,
            block_label_type=block.block_label_type,
            level=block.level,
            block_content="",
            block_image_content=None,
        )

        label_type = block.block_label_type

        match label_type:
            case "title":
                if isinstance(block.block_content, ModelInfo):
                    markdown_info.block_content = (
                        f"{'#' * block.level} {block.block_content.content}"
                    )
            case "image":
                if block.crop_path is not None and os.path.exists(block.crop_path):
                    markdown_info.block_image_content = self.set_image_content(
                        block.crop_path
                    )
            case "table":
                if isinstance(block.table_info, TableInfo):
                    table_struct = self.set_table_content(block.table_info)
                    if table_struct is not None:
                        markdown_info.table_info = table_struct
                        markdown_info.block_content = table_struct.to_html()
                        markdown_info.is_html = True
            case _:
                if isinstance(block.block_content, ModelInfo):
                    markdown_info.block_content = f"{block.block_content.content}"

        return markdown_info

    def set_only_table_cell(self, table_info: TableInfo) -> list[list[TableCell]]:
        if len(table_info.table_list) == 0:
            return []

        rows_list: list[list[TableCell]] = []
        for rows in table_info.table_list:
            table_cell: list[TableCell] = []
            table_rows_extra: list[list[TableCell]] = []
            rows_bbox = rows.bbox

            for cell in rows.rows_list:
                if cell.columns_blocks is not None:
                    blocks = cell.columns_blocks.blocks
                    content = ""
                    cell_box = cell.bbox
                    cell_crop_info = (
                        cell.crop_info.bbox
                        if cell.crop_info is not None
                        else [0, 0, 0, 0]
                    )

                    if len(blocks) == 1 and blocks[0].block_label_type == "table":
                        cell_table_info = blocks[0].table_info
                        if cell_table_info is not None:
                            row_cell_list = self.set_only_table_cell(
                                table_info=cell_table_info
                            )

                            for j, rows_i in enumerate(row_cell_list):
                                is_first_row = j == 0
                                is_last_row = j == len(row_cell_list) - 1

                                for i, cell in enumerate(rows_i):
                                    is_first = i == 0
                                    is_last = i == len(rows_i) - 1
                                    bbox: list[float] = (
                                        cell.bbox
                                        if cell.bbox is not None
                                        else [0, 0, 0, 0]
                                    )

                                    x_offset = cell_box[0] - cell_crop_info[0]
                                    y_offset = cell_box[1] + cell_crop_info[1]

                                    bbox[0] = (
                                        cell_box[0] if is_first else bbox[0] + x_offset
                                    )
                                    bbox[2] = (
                                        cell_box[2] if is_last else bbox[2] + x_offset
                                    )

                                    bbox[1] = (
                                        cell_box[1]
                                        if is_first_row
                                        else bbox[1] + y_offset
                                    )
                                    bbox[3] = (
                                        cell_box[3]
                                        if is_last_row
                                        else bbox[3] + y_offset
                                    )

                                    cell.bbox = bbox

                            if len(row_cell_list) > 0:
                                new_list = copy.deepcopy(table_cell)
                                for item in new_list:
                                    item.is_original_rowspan = False

                                for extra_item in row_cell_list[1:]:
                                    new_extra_row = copy.deepcopy(new_list) + extra_item
                                    table_rows_extra.append(new_extra_row)

                                table_cell += row_cell_list[0]

                            continue

                    is_html = False
                    for block in blocks:
                        markdown_info = self.set_content(block)
                        if markdown_info is None:
                            continue

                        content += markdown_info.block_content
                        is_html = markdown_info.is_html

                    table_cell.append(
                        TableCell(text=content, bbox=cell.bbox, is_html=is_html)
                    )
                    continue

                content = (
                    cell.block_content.content if cell.block_content is not None else ""
                )
                table_cell.append(
                    TableCell(
                        text=content, bbox=cell.bbox, is_html=contains_html(content)
                    )
                )

            if len(table_cell) > 0:
                rows_list.append(table_cell)

            if len(table_rows_extra) > 0:
                for row in table_rows_extra:
                    rows_list.append(row)

            if len(rows_list) > 0:
                last_row = rows_list[-1]
                for cell in last_row:
                    bbox = cell.bbox if cell.bbox is not None else [0, 0, 0, 0]
                    if bbox is not None and bbox[3] < rows_bbox[3]:
                        bbox[3] = rows_bbox[3]

        return rows_list

    def set_table_content(self, table_info: TableInfo) -> Table | None:
        if len(table_info.table_list) == 0:
            return None

        table_bbox = table_info.bbox
        table = Table(
            width=table_info.width,
            height=table_info.height,
            origin_x=table_bbox[0],
            origin_y=table_bbox[1],
        )

        rows_list = self.set_only_table_cell(table_info)
        for table_cell in rows_list:
            filtered_list = [item for item in table_cell if item.is_original_rowspan]
            table.add_row(cells=filtered_list)

        table.calculate_spans(tolerance=self.tolerance)
        return table

    def set_image_content(self, image_path: str) -> str:
        original = Path(image_path)
        dst_dir = os.path.join(self.output_dir, "images")
        ensure_dir(dst_dir)

        dst = Path(dst_dir) / f"{uuid4()}{original.suffix}"

        shutil.copy2(original, dst)

        image_path = str(dst.relative_to(self.output_dir))

        return f'<img src="{image_path}" alt="Image" />'

    def generate_blocks(self, blocks: list[ParsingResult]) -> list[MarkdownInfo]:
        blocks_info_list: list[MarkdownInfo] = []
        for block in blocks:
            if (
                len(self.ignore_footer_label) > 0
                and block.block_label in self.ignore_footer_label
            ):
                break

            if block.remove:
                continue

            md_info = self.set_content(block)
            if md_info is None or (
                len(md_info.block_content) == 0 and md_info.block_image_content is None
            ):
                continue

            blocks_info_list.append(md_info)

        return blocks_info_list

    async def marge_paper(
        self, markdown_file_result: MarkdownFileResult
    ) -> MarkdownFileResult:
        if self.llm_model is None:
            return markdown_file_result

        img_info = markdown_file_result.img_info
        if len(img_info) <= 1:
            return markdown_file_result

        # release
        marge_split_list = list(zip(img_info, img_info[1:]))
        massages = []
        for item in marge_split_list:
            image1, image2 = item

            message = self.llm_model.set_diff_prompt_image_message(
                prompt_image_list=[
                    ("Image 1", [image1.merge_image_path]),
                    ("Image 2", [image2.merge_image_path]),
                ],
                system_info_type=2,
            )
            massages.append(message)

        results = await self.llm_model.predict(messages=massages, schema=Description)
        if len(results) == 0:
            return markdown_file_result

        # debug
        # results: list[llm_model.ModelInfo] = [
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"0"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"1"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"2"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"3"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"4"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"5"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"6"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"7"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"8"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"9"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"10"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"11"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"12"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"13"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"14"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"15"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"16"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"17"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"18"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"19"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"20"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": true, "reason":"21"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"22"}''',
        #     ),
        #     llm_model.ModelInfo(
        #         content='''{"truncated": false, "reason":"23"}''',
        #     ),
        # ]

        for index, item in enumerate(results):
            if not isinstance(item, ModelInfo):
                continue

            content = item.content
            result = Description.model_validate_json(content)

            if result.truncated:
                img_info[index].merge_position = [index, index + 1]

            if result.reason:
                img_info[index].merge_reason = result.reason

        return markdown_file_result

    def generate_merge_image(
        self, markdown_file_result: MarkdownFileResult
    ) -> MarkdownFileResult:
        img_info = markdown_file_result.img_info
        if len(img_info) <= 1:
            return markdown_file_result

        dst_dir = os.path.join(self.output_dir, "merge_images")
        ensure_dir(dst_dir)

        for index, item in enumerate(img_info):
            content = markdown_file_result.children[index]
            bboxes = np.asarray([obj.block_bbox for obj in content])
            w = item.width
            h = item.height

            min_y1 = max(0, bboxes[:, 1].min() - 4)
            max_y2 = min(bboxes[:, 3].max() + 4, h)
            image_src = item.image_path
            filename = Path(image_src).name
            image = Image.open(image_src)
            crop_img = image.crop((0, min_y1, w, max_y2))
            crop_path = os.path.join(dst_dir, filename)
            crop_img.save(crop_path)
            item.merge_image_path = crop_path

        return markdown_file_result

    async def run(
        self, file_parsing_data: list[FileParsingResult]
    ) -> MarkdownFileResult:
        img_info: list[ImgMergeInfo] = []
        children = []
        for i, file_parsing_result in enumerate(file_parsing_data):
            # debug
            # if i == 12:
            #     break
            page_info = file_parsing_result.img_info
            img_merge_info = ImgMergeInfo(
                page_index=page_info.page_index,
                image_path=page_info.image_path,
                width=page_info.width,
                height=page_info.height,
            )
            img_info.append(img_merge_info)
            children.append(self.generate_blocks(file_parsing_result.blocks))

        markdown_file_result = MarkdownFileResult(
            ignore_block_label=list(
                dict.fromkeys(self.ignore_labels + self.ignore_footer_label)
            ),
            img_info=img_info,
            children=children,
        )

        if self.is_merge:
            markdown_file_result = self.generate_merge_image(markdown_file_result)
            markdown_file_result = await self.marge_paper(markdown_file_result)
            recover_truncated_content(markdown_file_result)

        return markdown_file_result


def recover_truncated_content(markdown_file_result: MarkdownFileResult):
    img_info = markdown_file_result.img_info
    children = markdown_file_result.children

    for index, item in enumerate(img_info):
        if len(item.merge_position) <= 1:
            continue

        page_index = item.merge_position
        first_index = page_index[0]
        last_index = page_index[-1]

        first_page = children[first_index]
        last_page = children[last_index]

        first_page_last_item = first_page[-1]

        first_page_index = first_index
        first_page_last_item_index = len(first_page) - 1

        while True:
            if first_page_last_item.merged_position is not None:
                first_page_index, first_page_last_item_index = (
                    first_page_last_item.merged_position
                )
                first_page_last_item = children[first_page_index][
                    first_page_last_item_index
                ]
            else:
                break

        last_page_first_item = last_page[0]
        # while True:
        #     if last_page_first_item.merged_position is not None:
        #         merged_page_index, merged_child_index = last_page_first_item.merged_position
        #         last_page_first_item = children[merged_page_index][merged_child_index]
        #     else:
        #         break

        if (
            first_page_last_item.block_label_type
            != last_page_first_item.block_label_type
        ):
            continue

        match first_page_last_item.block_label_type:
            case "image":
                if (
                    first_page_last_item.block_image_content is None
                    or last_page_first_item.block_image_content is None
                ):
                    continue

                first_page_last_item.block_image_content += (
                    last_page_first_item.block_image_content
                )
            case "table":
                if (
                    first_page_last_item.table_info is None
                    or last_page_first_item.table_info is None
                ):
                    continue

                a_table = first_page_last_item.table_info
                b_table = last_page_first_item.table_info

                compare_header_result = compare_header(a_table, b_table)
                if compare_header_result is not None:
                    merge_rows_result = merge_rows(
                        b_table.rows, compare_header_result, True
                    )
                    b_table.rows = merge_rows_result
                else:
                    first_row = a_table.rows[0]
                    last_row = a_table.rows[-1]
                    row_mapping = build_row_mapping(first_row.cells, last_row.cells)
                    if row_mapping is None:
                        continue

                    merge_rows_result = merge_rows(b_table.rows, row_mapping, False)
                    b_table.rows = merge_rows_result

                result_table = merge_table([a_table, b_table])
                first_page_last_item.table_info = result_table
                first_page_last_item.block_content = result_table.to_html()
            case _:
                if (
                    len(first_page_last_item.block_content) == 0
                    or len(last_page_first_item.block_content) == 0
                ):
                    continue
                first_page_last_item.block_content += last_page_first_item.block_content

        last_page_first_item.merged_position = (
            first_page_index,
            first_page_last_item_index,
        )
