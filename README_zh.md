# easy_to_markdown

[![PyPI](https://img.shields.io/badge/PyPI-v0.1.2-blue)](https://pypi.org/project/easy-to-markdown/)

## 概述

EasyToMarkdown 旨在简化将PDF文档转换为干净、可编辑的Markdown文本的过程。利用PaddleX对PDF进行版本分析与文本提取，再利用LLM模型对文档进行合并操作，目的是减少LLM对图片文档产生的幻读，尽可能保证内容识别准确。

## 功能特性：

- **PDF转Markdown转换**：将任何PDF文档转换为格式良好的Markdown

## 前提条件:

EasyToMarkdown需要Python 3.11到3.14。建议使用虚拟环境来避免依赖冲突。

使用标准的Python安装，您可以使用以下命令创建和激活虚拟环境

```bash
python3 -m venv python3_env
source python3_env/bin/activate
```

如果使用`uv`，你可以创建一个虚拟环境：

```bash
uv venv --python=3.11 python3_env
source python3_env/bin/activate
```

## 安装

要安装EasyToMarkdown，请使用`pip: pip install easy-to-markdown`。或者，你可以从源代码安装它

```
git clone git@github.com:xuanjinliang/easy_to_markdown.git
cd easy_to_markdown
pip install .
```

## 使用 **CLI:**

先下载所需的模型：

```base
easy_to_markdown download
```

自行配置LLM的参数，本地模型参考:`./src/easy_to_markdown/config.yaml`

LLM模型配置：

```yaml
llm:
  model: deepseek-flash
  temperature: 0
  base_url: https://api.deepseek.com
  api_key: sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
  workers: 3 # default 4, llm 并发数量
  max_retry: 3 # LLM最大尝试3次
```

执行命令：

```base
easy_to_markdown convert -i ./pdf_demo/demo2.pdf --config ./src/easy_to_markdown/config.yaml
```

以`pdf_demo/demo2.pdf`为例，生成结果可以参考`pdf_demo/md_dir/md_result.md`

如果想获取更多的命令可以执行：

```bash
easy_to_markdown --help
```

## 许可证

此项目根据Apache License 2.0许可。详情请参阅LICENSE文件。
