"""Runtime patches for third-party deps, applied on import (before any `mlx_lm` use).

`mlx_lm.tokenizer_utils` runs, at module import time:

    AutoTokenizer.register("NewlineTokenizer", fast_tokenizer_class=NewlineTokenizer)

i.e. it registers a tokenizer keyed by the *string* `"NewlineTokenizer"`. Older
`transformers` tolerated a non-class key (it just landed in `_extra_content`).
As of `transformers` 5.13, `_LazyAutoMapping.register` unconditionally does
`key.__module__.startswith("transformers.")` which raises
`AttributeError: 'str' object has no attribute '__module__'` — and because the
offending call is at `mlx_lm.tokenizer_utils` module scope, *any* `import mlx_lm`
(directly or transitively) blows up.

This module monkeypatches `_LazyAutoMapping.register` to restore the pre-5.13 tolerant
behavior for non-class keys. It must be applied before `mlx_lm` is imported, so the patch
runs as an import side effect of this module and this module is imported first by the
package (see `mlx_dspark/__init__.py`).
"""
from __future__ import annotations

_PATCH_FLAG = "_mlx_dspark_tolerant_register"


def _patch_broken_tokenizer_register() -> None:
    """Make `_LazyAutoMapping.register` tolerate string / non-class keys.

    Idempotent: safe to call multiple times.
    """
    try:
        from transformers.models.auto.auto_factory import _LazyAutoMapping
    except ImportError:
        return

    orig_register = _LazyAutoMapping.register
    if getattr(orig_register, _PATCH_FLAG, False):
        return

    def register(self, key, value, exist_ok=False):  # type: ignore[no-untyped-def]
        try:
            return orig_register(self, key, value, exist_ok=exist_ok)
        except AttributeError:
            # transformers>=5.13 assumes `key` is a config *class* and reads
            # `key.__module__`; mlx_lm registers a tokenizer by its string name.
            # Fall back to the pre-5.13 behavior: store the extra mapping directly.
            self._extra_content[key] = value
            return None

    setattr(register, _PATCH_FLAG, True)
    _LazyAutoMapping.register = register  # type: ignore[method-assign]


_patch_broken_tokenizer_register()
