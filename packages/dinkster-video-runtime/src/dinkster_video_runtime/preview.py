"""Bounded still renditions selected on the edited video's presentation timeline."""

from __future__ import annotations

import io
from collections.abc import Mapping
from contextlib import closing
from fractions import Fraction

from dinkster_values.image_codec import render_image_png
from dinkster_values.registry import InvalidRenditionRequest, Rendition, RenditionUnavailable

from .runtime import iter_video_pixels

FRAME_EDGE = 1024


def normalize_frame(
    parameters: Mapping[str, str], _metadata: Mapping[str, object]
) -> Mapping[str, str]:
    selector = parameters.get("frame", "0")
    try:
        if len(selector) > 64:
            raise ValueError
        if selector.endswith("s"):
            time = Fraction(selector[:-1])
            if not 0 <= time <= 2**53 - 1:
                raise ValueError
            return {"frame": f"{float(time)}s"}
        index = int(selector)
        if str(index) != selector or not 0 <= index <= 2**53 - 1:
            raise ValueError
        return {"frame": str(index)}
    except (ValueError, ZeroDivisionError, OverflowError) as error:
        raise InvalidRenditionRequest(
            "frame must be a non-negative index or time in seconds"
        ) from error


def render_frame(obj: object, parameters: Mapping[str, str]) -> Rendition:
    from PIL import Image

    selector = parameters["frame"]
    time = Fraction(selector[:-1]) if selector.endswith("s") else None
    target = int(selector) if time is None else None
    selected = None
    try:
        with closing(iter_video_pixels(obj)) as frames:
            for index, (timestamp, pixels) in enumerate(frames):
                # A picture stays on screen until the next presentation timestamp.
                if time is not None and float(timestamp) > float(time) and selected is not None:
                    break
                selected = (index, timestamp, pixels.copy())
                if target is not None and index >= target:
                    break
    except (ImportError, OSError, ValueError) as error:
        raise RenditionUnavailable(f"video frame could not be decoded: {error}") from error
    if selected is None:
        raise RenditionUnavailable("video has no frames")
    index, timestamp, pixels = selected
    with Image.open(io.BytesIO(render_image_png(pixels))) as image:
        image.thumbnail((FRAME_EDGE, FRAME_EDGE), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, "PNG")
    return Rendition(
        kind="frame",
        mime="image/png",
        data=output.getvalue(),
        frame_index=index,
        frame_time=float(timestamp),
    )


def render_poster(obj: object) -> bytes:
    return render_frame(obj, {"frame": "0"}).data
