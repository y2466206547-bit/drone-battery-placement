from importlib.metadata import PackageNotFoundError, version

from .pyorbbecsdk import *

try:
    __version__ = version("pyorbbecsdk2")
except PackageNotFoundError:
    __version__ = "local"
