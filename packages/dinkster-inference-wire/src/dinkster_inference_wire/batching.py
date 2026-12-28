"""Fixed-size execution for operations that treat pictures independently."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

from dinkster_values import MEDIA_MAX_WINDOW_BYTES, is_edited_image, open_media_window

from .media_wire import materialize_image
from .process import inference_mode


@dataclass(frozen=True)
class IndependentImageOperation:
    """Declare a picture-independent inference operation's canonical part size.

    The operation must preserve the leading picture count and must not mix
    pictures or depend on batch statistics. Its output is one tensor. The final
    output remains resident, but input materialization and operation scratch
    cover only one part. Undeclared operations keep their existing execution.

    merge_tail keeps only real pictures, joining a short final part to its
    predecessor. Such parts contain at most 2 * part_size - 1 pictures; a sole
    undersized part stays undersized, so padding cannot satisfy a work minimum.
    """

    part_size: int
    merge_tail: bool = False

    def __post_init__(self) -> None:
        if type(self.part_size) is not int or self.part_size < 1:
            raise ValueError("part_size must be a positive integer")

    def run(self, images: Any, operation: Callable[[Any], Any]) -> Any:
        with inference_mode(), ExitStack() as resources:
            reader = None
            if is_edited_image(images):
                reader = resources.enter_context(
                    open_media_window(images, max_window_bytes=MEDIA_MAX_WINDOW_BYTES)
                )
                count = reader.batch_size
                if count is None:
                    raise ValueError("independent image operation requires a known picture count")
            else:
                if not hasattr(images, "shape"):
                    images = materialize_image(images)
                count = int(images.shape[0])
            if count == 0:
                return operation(materialize_image(images))

            result = None
            start = 0
            while start < count:
                remaining = count - start
                size = (
                    remaining
                    if self.merge_tail and remaining < 2 * self.part_size
                    else min(self.part_size, remaining)
                )
                part = materialize_image(
                    reader.read(start, size) if reader is not None else images[start : start + size]
                )
                if size != self.part_size and not self.merge_tail:
                    # Keep the kernel's batch dimension fixed even at the tail.
                    padded = part.new_empty((self.part_size, *part.shape[1:]))
                    padded[:size] = part
                    padded[size:] = part[-1:]
                    part = padded
                output = operation(part)
                if output.shape[0] != part.shape[0]:
                    raise ValueError("independent image operation must preserve picture count")
                if result is None:
                    result = output.new_empty((count, *output.shape[1:]))
                result[start : start + size] = output[:size]
                del part, output
                start += size
            return result
