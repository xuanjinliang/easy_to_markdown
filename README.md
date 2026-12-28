# easy_to_markdown

[![PyPI](https://img.shields.io/badge/PyPI-v0.1.0-blue)](https://pypi.org/project/easy-to-markdown/)

## Overview

EasyToMarkdown is designed to simplify the process of converting PDF documents into clean, editable Markdown text. It uses PaddleX to perform layout analysis and text extraction on PDFs, then leverages an LLM to merge and refine the extracted content, aiming to reduce hallucinated readings of image-based documents and preserve content recognition accuracy as much as possible.

## Features

- **PDF-to-Markdown conversion**: Convert any PDF document into well-formatted Markdown

## Prerequisites

EasyToMarkdown requires Python 3.11 to 3.14. A virtual environment is recommended to avoid dependency conflicts.

With a standard Python installation, you can create and activate a virtual environment using the following commands:

```bash
python3 -m venv python3_env
source python3_env/bin/activate

```

If you use `uv`, you can create a virtual environment like this:

```bash
uv venv --python=3.11 python3_env
source python3_env/bin/activate

```

## Installation

To install EasyToMarkdown, use `pip`:

```bash
pip install easy-to-markdown

```

Alternatively, you can install it from source:

```bash
git clone git@github.com:xuanjinliang/easy_to_markdown.git
cd easy_to_markdown
pip install .

```

## Usage

**CLI:**

First, download the required models:

```bash
easy_to_markdown download

```

Configure the LLM parameters yourself; for details, see `./src/easy_to_markdown/config.yaml`.

Run the command:

```bash
easy_to_markdown convert -i ./pdf_demo/demo2.pdf --config ./src/easy_to_markdown/config.yaml

```

For more available commands, run:

```bash
poetry run easy_to_markdown --help

```

## License

This project is licensed under the Apache License 2.0. See the LICENSE file for details.