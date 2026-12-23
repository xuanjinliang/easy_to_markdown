from easy_to_markdown import pkg
from easy_to_markdown.pkg.load_config import build_config
from easy_to_markdown.pkg.pdf_to_image import PdfInfo


def cli_run_command(args):
    config = build_config(args)

    if config.io.temp_dir is not None:
        pkg.PdfTempDir = config.io.temp_dir

    if config.io.output is not None:
        pkg.MDDir = config.io.output

    print(config)

    # pdf_dpi = args.pdf_dpi
    # pdf_img_suffix = args.pdf_img_suffix
    #
    # pdfToImage = PdfToImage(PdfInfo(
    #     pdf_path=input_dir,
    #     img_suffix=pdf_img_suffix,
    #     dpi=pdf_dpi,
    # ))
    # image_info = pdfToImage.save_image()
