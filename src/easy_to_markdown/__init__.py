from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("easy-to-markdown")
except PackageNotFoundError:
    __version__ = "0.0.0"

version = __version__
