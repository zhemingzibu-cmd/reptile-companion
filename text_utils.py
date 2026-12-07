"""Use one Chinese script for generated text without changing recorded facts."""
from functools import lru_cache

from opencc import OpenCC


@lru_cache(maxsize=1)
def _converter() -> OpenCC:
    return OpenCC("t2s")


def simplified(text: str) -> str:
    return _converter().convert(text)
