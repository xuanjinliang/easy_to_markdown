import os
from pathlib import Path

BasePkgPath = Path(__file__).resolve().parent
ModelDir = os.path.join(BasePkgPath.parent, "model")
PdfTempDir = os.path.join(BasePkgPath.parent, "pdf_temp")
PromptDir = os.path.join(BasePkgPath.parent, "prompt")
MDDir = os.path.join(BasePkgPath.parent, "md_dir")

DISABLE_AUTO_LOGGING_CONFIG = (
    os.getenv("EASY_2_MD_DISABLE_AUTO_LOGGING_CONFIG", "0") == "1"
)

AllowedFileExt = ("pdf", "png", "jpg", "jpeg", "webp")
Unknown = "unknown"
PageName = "page_"

PDF_IMAGE = "pdf_image"


Paddle = "paddle"
PPDocLayout = "PP-DocLayoutV4"
PPPaddleOCRName = "PaddleOCR-VL-1.8-0.9B"
PPPaddleOCRDir = "PaddleOCR-VL-1.8"
PPOCRv6MediumDet = "PP-OCRv6_medium_det"
PPOCRv6MediumRec = "PP-OCRv6_medium_rec"
PPLCNetTextlineOri = "PP-LCNet_x1_0_textline_ori"
PPLCNetTableCls = "PP-LCNet_x1_0_table_cls"
RTDETRLWiredTable = "RT-DETR-L_wired_table_cell_det"
RTDETRLWirelessTable = "RT-DETR-L_wireless_table_cell_det"
PPFormulaNetPlusL = "PP-FormulaNet_plus-L"
