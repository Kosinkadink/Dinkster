"""Bounded-memory streaming runtime for temporal VIDEO edits."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Generator, Mapping
from contextlib import closing
from fractions import Fraction
from typing import Any, cast

import numpy as np
from dinkster_values import (
    MEDIA_MAX_BATCH,
    VIDEO_DECODE_WORKING_SET_LIMIT_BYTES,
    coerce_video,
    copy_media_semantics,
    effective_video_facts,
    media_semantics,
    open_video_source,
    video_source,
)
from dinkster_values.limits import VIDEO_AUDIO_COMPONENT_LIMIT_BYTES
from dinkster_values.media_edits import (
    apply_flip_array,
    apply_rotate_90_array,
    validate_flip,
    validate_rotate_90,
)
from dinkster_values.video_edits import (
    VIDEO_TEMPORAL_OPS,
    crop_rectangle,
    mapping,
    scale_geometry,
    seconds,
    trim_window,
    validate_video_reinterpret_fps,
    validate_video_repeat,
    validate_video_resample_fps,
    validate_video_reverse,
    validate_video_select_range,
)


def _edits_list(value: Mapping[str, object]) -> list[Mapping[str, object]]:
    if "timeline" in value:
        from dinkster_values.timeline_video import timeline_plan

        return [mapping(e, "edit") for e in cast("list[object]", timeline_plan(value)["edits"])]
    return [mapping(e, "edit") for e in cast("list[object]", value.get("edits", []))]


def has_temporal_edits(value: Mapping[str, object]) -> bool:
    """Return True if value or any nested concat clip contains a temporal edit."""
    for edit in _edits_list(value):
        if any(op in edit for op in VIDEO_TEMPORAL_OPS):
            return True
        if "concat" in edit:
            for child in cast("list[object]", edit["concat"]):
                if has_temporal_edits(mapping(child, "concat clip")):
                    return True
    return False


def temporal_audio_dropped(value: Mapping[str, object]) -> bool:
    """Return True if any temporal edit in value drops audio."""
    for edit in _edits_list(value):
        if "reinterpret_fps" in edit:
            return True
        for op in ("select_range", "reverse", "repeat", "resample_fps"):
            if op in edit:
                params = mapping(edit[op], op)
                if op == "select_range":
                    validated = validate_video_select_range(params)
                elif op == "reverse":
                    validated = validate_video_reverse(params)
                elif op == "repeat":
                    validated = validate_video_repeat(params)
                else:
                    validated = validate_video_resample_fps(params)
                if validated["audio"] == "drop":
                    return True
    return False


def _slice_value(
    value: Mapping[str, object], edits: list[Mapping[str, object]]
) -> dict[str, object]:
    if "timeline" in value:
        from dinkster_values.timeline_video import TimelineVideo
        from dinkster_values.video_document import document, set_extension

        doc = document(value["timeline"])
        set_extension(doc["timeline"], presentation_edits=[dict(e) for e in edits])
        factory = value.factory if isinstance(value, TimelineVideo) else None
        return TimelineVideo(doc, factory)
    return {**value, "edits": [dict(e) for e in edits]}


def _last_temporal_index(edits: list[Mapping[str, object]]) -> int:
    for idx in range(len(edits) - 1, -1, -1):
        if any(op in edits[idx] for op in VIDEO_TEMPORAL_OPS):
            return idx
    return -1


def _positive_last_duration(
    last_t: Fraction,
    last_recorded_d: Fraction | None,
    prev_t: Fraction | None,
    known_duration: Fraction | None,
    known_rate: Fraction | None,
) -> Fraction:
    """Compute a strictly positive duration for the final frame of a clip."""
    if last_recorded_d is not None and last_recorded_d > 0:
        return last_recorded_d
    if known_duration is not None and known_duration > last_t:
        return known_duration - last_t
    if prev_t is not None and last_t > prev_t:
        return last_t - prev_t
    if known_rate is not None and known_rate > 0:
        return Fraction(1) / known_rate
    return Fraction(1, 30)


def _apply_single_spatial(array: np.ndarray, edit: Mapping[str, object], depth: int) -> np.ndarray:
    from .runtime import _frame, _pixels

    height, width = array.shape[:2]
    premultiplied = media_semantics(array).get("alpha") == "premultiplied"
    if "crop" in edit:
        x, y, w, h = crop_rectangle(width, height, mapping(edit["crop"], "crop"))
        return np.ascontiguousarray(array[y : y + h, x : x + w])
    if "flip" in edit:
        flip_params = validate_flip(mapping(edit["flip"], "flip"))
        return np.ascontiguousarray(
            apply_flip_array(
                array,
                horizontal=flip_params["horizontal"],
                vertical=flip_params["vertical"],
                batched=False,
            )
        )
    if "rotate_90" in edit:
        rot_params = validate_rotate_90(mapping(edit["rotate_90"], "rotate_90"))
        return np.ascontiguousarray(
            apply_rotate_90_array(array, rot_params["clockwise"], batched=False)
        )
    params = mapping(edit["scale"], "scale")
    w, h, x, y, out_w, out_h = scale_geometry(width, height, params)
    interpolation = {
        "nearest": "POINT",
        "bilinear": "BILINEAR",
        "area": "AREA",
        "bicubic": "BICUBIC",
        "lanczos": "LANCZOS",
    }[str(params.get("interpolation", "bilinear"))]
    resized = _frame(array, depth).reformat(width=w, height=h, interpolation=interpolation)
    out = _pixels(resized, depth, array.shape[-1] == 4)
    if params.get("fit") == "crop":
        out = out[y : y + out_h, x : x + out_w]
    elif params.get("fit") == "pad":
        color = list(cast("list[float]", params.get("pad_color", [0, 0, 0, 1])))
        if len(color) == 3:
            color.append(1)
        if premultiplied and out.shape[-1] == 4:
            color[:3] = [sample * color[3] for sample in color[:3]]
        padded = np.empty((out_h, out_w, out.shape[-1]), dtype=out.dtype)
        if np.issubdtype(out.dtype, np.integer):
            padded[:] = np.rint(np.asarray(color[: out.shape[-1]]) * np.iinfo(out.dtype).max)
        else:
            padded[:] = color[: out.shape[-1]]
        padded[y : y + h, x : x + w] = out
        out = padded
    return np.ascontiguousarray(out)


def _base_timed_frames(
    value: Mapping[str, object],
) -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
    """Yield (timestamp, packet_duration_or_none, pixels_ndarray) for a non-temporal value."""
    import av

    from .runtime import _decoded_video, _pixels, _plan, _transform, _video_frames

    plan = _plan(value)
    offset = Fraction(0)
    for segment in plan:
        seg_val = segment.value
        probe = mapping(seg_val["probe"], "probe")
        depth = int(cast(int, probe["bit_depth"]) or 8)
        if (
            segment.samples is None
            and "timeline_value" not in seg_val
            and "components" not in seg_val
        ):
            end = segment.start + segment.duration if segment.duration is not None else None
            with open_video_source(video_source(seg_val)) as handle, av.open(handle) as opened:
                container = cast(Any, opened)
                stream = container.streams.video[0]
                origin = cast(Fraction, probe["start_time"])
                start_pts = int((origin + segment.start) / stream.time_base)
                end_pts = int((origin + end) / stream.time_base) if end is not None else None
                if segment.start:
                    container.seek(start_pts, stream=stream)
                for frame in _decoded_video(container, stream):
                    if stream.codec_context.codec.canonical_name == "vp8" and probe[
                        "matrix"
                    ] not in (None, 2):
                        frame.colorspace = probe["matrix"]
                    elif frame.colorspace in (0, 2) and probe["matrix"] not in (None, 2):
                        frame.colorspace = probe["matrix"]
                    if frame.color_range == 0 and probe["range"]:
                        frame.color_range = probe["range"]
                    if frame.pts is None:
                        raise ValueError("video frame has no timestamp")
                    if frame.pts < start_pts:
                        continue
                    if end_pts is not None and frame.pts >= end_pts:
                        break
                    t = Fraction(frame.pts) * frame.time_base - origin
                    pkt_dur = (
                        Fraction(frame.duration) * frame.time_base
                        if frame.duration and frame.time_base
                        else None
                    )
                    pixels = _pixels(frame, depth, bool(probe["alpha"]))
                    if segment.spatial or probe["rotation"]:
                        pixels = _transform(pixels, segment, depth)
                    yield offset + t - segment.start, pkt_dur, pixels
            if segment.duration is not None:
                offset += segment.duration
        else:
            rate = cast("Fraction | None", probe.get("fps"))
            default_d = Fraction(1) / rate if rate is not None and rate > 0 else None
            with closing(_video_frames([segment])) as frames:
                for t, item in frames:
                    if isinstance(item, np.ndarray):
                        pixels = item
                        pkt_dur = default_d
                    else:
                        pkt_dur = (
                            Fraction(item.duration) * item.time_base
                            if item.duration and item.time_base
                            else default_d
                        )
                        pixels = _pixels(item, depth, bool(probe["alpha"]))
                    yield offset + t, pkt_dur, pixels
            if segment.duration is not None:
                offset += segment.duration


def _iter_timed_frames(
    value: Mapping[str, object],
) -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
    value = coerce_video(value)
    edits = _edits_list(value)
    idx = _last_temporal_index(edits)
    if idx < 0:
        yield from _base_timed_frames(value)
        return

    prefix = _slice_value(value, edits[:idx])
    op_edit = edits[idx]
    trailing = edits[idx + 1 :]
    prefix_facts = effective_video_facts(prefix)
    prefix_rate = cast("Fraction | None", prefix_facts["fps"])
    prefix_duration = cast("Fraction | None", prefix_facts["duration"])
    probe = mapping(
        prefix["probe"] if "probe" in prefix else value.get("probe", {"bit_depth": 8}), "probe"
    )
    depth = int(cast(int, probe.get("bit_depth") or 8))

    def apply_trailing(
        stream: Generator[tuple[Fraction, Fraction | None, np.ndarray]],
    ) -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
        if not trailing:
            yield from stream
            return
        cur_duration = effective_video_facts(_slice_value(value, edits[: idx + 1]))["duration"]
        trim_windows: list[tuple[Fraction, Fraction | None]] = []
        spatial_ops: list[Mapping[str, object]] = []
        for tr in trailing:
            if "trim" in tr:
                params = mapping(tr["trim"], "trim")
                start, length = trim_window(
                    cast("Fraction | None", cur_duration),
                    params.get("start_time", 0),
                    params.get("duration", 0),
                    tr.get("strict_duration", False),
                )
                req = seconds(params.get("duration", 0), "duration")
                end = start + length if length is not None else (start + req if req else None)
                trim_windows.append((start, end))
                cur_duration = length
            elif any(k in tr for k in ("crop", "scale", "flip", "rotate_90")):
                spatial_ops.append(tr)
            else:
                raise ValueError(f"unsupported trailing edit after temporal op: {list(tr)}")
        with closing(stream) as items:
            for t, d, pixels in items:
                out_t = t
                keep = True
                for w_start, w_end in trim_windows:
                    if out_t < w_start or (w_end is not None and out_t >= w_end):
                        keep = False
                        break
                    out_t = out_t - w_start
                if not keep:
                    continue
                out_pixels = pixels
                for sp in spatial_ops:
                    out_pixels = copy_media_semantics(
                        out_pixels, _apply_single_spatial(out_pixels, sp, depth)
                    )
                yield out_t, d, out_pixels

    if "select_range" in op_edit:
        params = validate_video_select_range(mapping(op_edit["select_range"], "select_range"))
        start = cast(int, params["start"])
        stop = cast("int | None", params["stop"])
        step = cast(int, params["step"])
        timing = cast(str, params["timing"])

        def _run_select() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            if timing == "pack" and prefix_rate is None:
                raise ValueError("select_range with timing='pack' requires a known frame rate")
            total = 0
            emitted = 0
            first_pts: Fraction | None = None
            with closing(_iter_timed_frames(prefix)) as src:
                for t, d, pixels in src:
                    if (
                        total >= start
                        and (stop is None or total < stop)
                        and (total - start) % step == 0
                    ):
                        if emitted >= MEDIA_MAX_BATCH:
                            raise ValueError(
                                f"select_range output frame count exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                            )
                        if timing == "preserve":
                            if first_pts is None:
                                first_pts = t
                            yield t - first_pts, d, pixels
                        else:
                            assert prefix_rate is not None
                            yield Fraction(emitted) / prefix_rate, Fraction(1) / prefix_rate, pixels
                        emitted += 1
                    total += 1
            if start > total:
                raise ValueError(
                    f"select_range start={start} is outside allowed range [0, {total}]"
                )
            if stop is not None and stop > total:
                raise ValueError(f"select_range stop={stop} is outside allowed range [0, {total}]")
            if emitted == 0:
                eff_stop = total if stop is None else stop
                raise ValueError(
                    f"select_range [{start}, {eff_stop}) step {step} produces an empty selection"
                )

        yield from apply_trailing(_run_select())
        return

    if "reverse" in op_edit:
        validate_video_reverse(mapping(op_edit["reverse"], "reverse"))

        def _run_reverse() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            records: list[tuple[int, Fraction, Fraction | None]] = []
            with tempfile.TemporaryFile(mode="w+b") as spool:
                with closing(_iter_timed_frames(prefix)) as src:
                    for t, d, pixels in src:
                        records.append((spool.tell(), t, d))
                        np.save(spool, pixels, allow_pickle=False)
                if not records:
                    raise ValueError("video selection contains no frames")
                n = len(records)
                durations: list[Fraction] = []
                for k in range(n):
                    if k < n - 1:
                        delta = records[k + 1][1] - records[k][1]
                        if delta > 0:
                            durations.append(delta)
                        else:
                            durations.append(
                                _positive_last_duration(
                                    records[k][1], records[k][2], None, prefix_duration, prefix_rate
                                )
                            )
                    else:
                        prev_t = records[k - 1][1] if n >= 2 else None
                        durations.append(
                            _positive_last_duration(
                                records[k][1], records[k][2], prev_t, prefix_duration, prefix_rate
                            )
                        )
                out_t = Fraction(0)
                for k in range(n - 1, -1, -1):
                    spool.seek(records[k][0])
                    pixels = np.load(spool, allow_pickle=False)
                    d_k = durations[k]
                    yield out_t, d_k, pixels
                    out_t += d_k

        yield from apply_trailing(_run_reverse())
        return

    if "repeat" in op_edit:
        params = validate_video_repeat(mapping(op_edit["repeat"], "repeat"))
        times = cast(int, params["times"])
        order = cast(str, params["order"])

        def _run_repeat() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            if order == "whole_clip":
                count = 0
                prev_t: Fraction | None = None
                last_t: Fraction | None = None
                last_d: Fraction | None = None
                with closing(_iter_timed_frames(prefix)) as src:
                    for t, d, pixels in src:
                        count += 1
                        if count * times > MEDIA_MAX_BATCH:
                            raise ValueError(
                                f"repeat times={times} exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                            )
                        yield t, d, pixels
                        prev_t = last_t
                        last_t = t
                        last_d = d
                if last_t is None:
                    raise ValueError("video selection contains no frames")
                clip_duration = last_t + _positive_last_duration(
                    last_t, last_d, prev_t, prefix_duration, prefix_rate
                )
                for cycle in range(1, times):
                    shift = cycle * clip_duration
                    with closing(_iter_timed_frames(prefix)) as src:
                        for t, d, pixels in src:
                            yield t + shift, d, pixels
            else:
                out_t = Fraction(0)
                emitted = 0
                prev_item: tuple[Fraction, Fraction | None, np.ndarray] | None = None
                prev_prev_t: Fraction | None = None
                with closing(_iter_timed_frames(prefix)) as src:
                    for t, d, pixels in src:
                        if prev_item is not None:
                            p_t, p_d, p_px = prev_item
                            step_d = (
                                t - p_t
                                if t > p_t
                                else _positive_last_duration(
                                    p_t, p_d, prev_prev_t, prefix_duration, prefix_rate
                                )
                            )
                            for _ in range(times):
                                if emitted >= MEDIA_MAX_BATCH:
                                    raise ValueError(
                                        f"repeat output exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                                    )
                                yield out_t, step_d, p_px
                                out_t += step_d
                                emitted += 1
                            prev_prev_t = p_t
                        prev_item = (t, d, pixels)
                if prev_item is None:
                    raise ValueError("video selection contains no frames")
                p_t, p_d, p_px = prev_item
                step_d = _positive_last_duration(
                    p_t, p_d, prev_prev_t, prefix_duration, prefix_rate
                )
                for _ in range(times):
                    if emitted >= MEDIA_MAX_BATCH:
                        raise ValueError(
                            f"repeat output exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                        )
                    yield out_t, step_d, p_px
                    out_t += step_d
                    emitted += 1

        yield from apply_trailing(_run_repeat())
        return

    if "resample_fps" in op_edit:
        params = validate_video_resample_fps(mapping(op_edit["resample_fps"], "resample_fps"))
        target_fps = cast(Fraction, params["fps"])

        def _run_resample() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            frame_d = Fraction(1) / target_fps
            k = 0
            cur_t: Fraction | None = None
            cur_d: Fraction | None = None
            cur_px: np.ndarray | None = None
            prev_t: Fraction | None = None
            with closing(_iter_timed_frames(prefix)) as src:
                for nxt_t, nxt_d, nxt_px in src:
                    if cur_px is None:
                        cur_t, cur_d, cur_px = nxt_t, nxt_d, nxt_px
                        continue
                    assert cur_t is not None
                    while Fraction(k) / target_fps < nxt_t:
                        if k >= MEDIA_MAX_BATCH:
                            raise ValueError(
                                f"resample_fps output exceeds MEDIA_MAX_BATCH ({MEDIA_MAX_BATCH})"
                            )
                        yield Fraction(k) / target_fps, frame_d, cur_px
                        k += 1
                    prev_t = cur_t
                    cur_t, cur_d, cur_px = nxt_t, nxt_d, nxt_px
            if cur_px is None or cur_t is None:
                raise ValueError("video selection contains no frames")
            measured_end = cur_t + _positive_last_duration(
                cur_t, cur_d, prev_t, prefix_duration, prefix_rate
            )
            total_duration = (
                prefix_duration
                if prefix_duration is not None and prefix_duration > cur_t
                else measured_end
            )
            total_out = math.ceil(total_duration * target_fps)
            if total_out > MEDIA_MAX_BATCH:
                raise ValueError(
                    f"resample_fps output frame count {total_out} exceeds MEDIA_MAX_BATCH "
                    f"({MEDIA_MAX_BATCH})"
                )
            while k < total_out:
                yield Fraction(k) / target_fps, frame_d, cur_px
                k += 1

        yield from apply_trailing(_run_resample())
        return

    if "reinterpret_fps" in op_edit:
        params = validate_video_reinterpret_fps(
            mapping(op_edit["reinterpret_fps"], "reinterpret_fps")
        )
        target_fps = cast(Fraction, params["fps"])

        def _run_reinterpret() -> Generator[tuple[Fraction, Fraction | None, np.ndarray]]:
            frame_d = Fraction(1) / target_fps
            k = 0
            with closing(_iter_timed_frames(prefix)) as src:
                for _, _, pixels in src:
                    yield Fraction(k) / target_fps, frame_d, pixels
                    k += 1
            if k == 0:
                raise ValueError("video selection contains no frames")

        yield from apply_trailing(_run_reinterpret())
        return

    raise ValueError(f"unsupported temporal video edit: {list(op_edit)}")


def temporal_video_frames(value: Mapping[str, object]) -> Generator[tuple[Fraction, np.ndarray]]:
    """Yield (timestamp, pixels_ndarray) for a VIDEO with temporal edits."""
    with closing(_iter_timed_frames(value)) as stream:
        for t, _, pixels in stream:
            yield t, pixels


def _measure_clip_span(value: Mapping[str, object]) -> tuple[Fraction, Fraction]:
    """Return (first_pts, end_time) for a clip without retaining pixels in memory."""
    facts = effective_video_facts(value)
    known_duration = cast("Fraction | None", facts["duration"])
    known_rate = cast("Fraction | None", facts["fps"])
    first_t: Fraction | None = None
    prev_t: Fraction | None = None
    last_t: Fraction | None = None
    last_d: Fraction | None = None
    with closing(_iter_timed_frames(value)) as stream:
        for t, d, _ in stream:
            if first_t is None:
                first_t = t
            prev_t = last_t
            last_t = t
            last_d = d
    if first_t is None or last_t is None:
        raise ValueError("video selection contains no frames")
    end_t = last_t + _positive_last_duration(last_t, last_d, prev_t, known_duration, known_rate)
    return first_t, end_t


def _measure_select_range_span(
    prefix: Mapping[str, object], start: int, stop: int | None, step: int
) -> tuple[Fraction, Fraction]:
    """Return (t_start, t_end) of the selected range in prefix's timeline."""
    facts = effective_video_facts(prefix)
    known_duration = cast("Fraction | None", facts["duration"])
    known_rate = cast("Fraction | None", facts["fps"])
    idx = 0
    first_kept: Fraction | None = None
    last_kept: Fraction | None = None
    last_kept_d: Fraction | None = None
    next_after_last: Fraction | None = None
    prev_kept: Fraction | None = None
    with closing(_iter_timed_frames(prefix)) as stream:
        for t, d, _ in stream:
            if idx >= start and (stop is None or idx < stop) and (idx - start) % step == 0:
                if first_kept is None:
                    first_kept = t
                prev_kept = last_kept
                last_kept = t
                last_kept_d = d
                next_after_last = None
            elif (
                last_kept is not None and next_after_last is None and (stop is None or idx >= stop)
            ):
                next_after_last = t
            idx += 1
    if first_kept is None or last_kept is None:
        raise ValueError("select_range produces an empty selection")
    if next_after_last is not None and next_after_last > last_kept:
        end_t = next_after_last
    else:
        end_t = last_kept + _positive_last_duration(
            last_kept, last_kept_d, prev_kept, known_duration, known_rate
        )
    return first_kept, end_t


def _trim_audio_stream(
    frames: Generator[tuple[Fraction, Any]], start: Fraction, end: Fraction
) -> Generator[tuple[Fraction, Any]]:
    import av

    with closing(frames) as src:
        for t, frame in src:
            rate = frame.sample_rate
            frame_end = t + Fraction(frame.samples, rate)
            if frame_end <= start:
                continue
            if t >= end:
                break
            first = max(0, math.ceil((start - t) * rate))
            last = min(frame.samples, math.ceil((end - t) * rate))
            if first >= last:
                continue
            arr = frame.to_ndarray()[:, first:last]
            clipped = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(arr, dtype=np.float32),
                format="fltp",
                layout=frame.layout.name,
            )
            clipped.sample_rate = rate
            yield t + Fraction(first, rate) - start, clipped


def temporal_audio_frames(
    value: Mapping[str, object], index: int = 0
) -> Generator[tuple[Fraction, Any]]:
    """Yield edited audio frames for a VIDEO with temporal edits."""
    import av

    from .runtime import _audio_frames, _fit_audio, _plan

    value = coerce_video(value)
    if temporal_audio_dropped(value):
        return
    edits = _edits_list(value)
    idx = _last_temporal_index(edits)
    if idx < 0:
        with closing(_audio_frames(_plan(value, audio=True), index)) as src:
            yield from src
        return

    prefix = _slice_value(value, edits[:idx])
    op_edit = edits[idx]
    trailing = edits[idx + 1 :]

    def _apply_trailing_audio(
        stream: Generator[tuple[Fraction, Any]],
    ) -> Generator[tuple[Fraction, Any]]:
        cur = stream
        cur_dur = cast(
            "Fraction | None",
            effective_video_facts(_slice_value(value, edits[: idx + 1]))["duration"],
        )
        for tr in trailing:
            if "trim" in tr:
                params = mapping(tr["trim"], "trim")
                start, length = trim_window(
                    cur_dur,
                    params.get("start_time", 0),
                    params.get("duration", 0),
                    tr.get("strict_duration", False),
                )
                req = seconds(params.get("duration", 0), "duration")
                end = start + length if length is not None else (start + req if req else None)
                if end is not None:
                    cur = _trim_audio_stream(cur, start, end)
                cur_dur = length
        yield from cur

    if "resample_fps" in op_edit:
        yield from _apply_trailing_audio(temporal_audio_frames(prefix, index))
        return

    if "select_range" in op_edit:
        sel = validate_video_select_range(mapping(op_edit["select_range"], "select_range"))
        if sel["audio"] == "drop":
            return
        t_start, t_end = _measure_select_range_span(
            prefix, cast(int, sel["start"]), cast("int | None", sel["stop"]), cast(int, sel["step"])
        )
        yield from _apply_trailing_audio(
            _trim_audio_stream(temporal_audio_frames(prefix, index), t_start, t_end)
        )
        return

    if "reverse" in op_edit:
        rev = validate_video_reverse(mapping(op_edit["reverse"], "reverse"))
        if rev["audio"] == "drop":
            return
        prefix_facts = effective_video_facts(prefix)
        if prefix_facts["duration"] is None:
            raise ValueError("reverse with audio='follow' requires a known duration")

        def _run_reverse_audio() -> Generator[tuple[Fraction, Any]]:
            chunks: list[np.ndarray] = []
            sample_rate: int | None = None
            layout_name: str | None = None
            total_bytes = 0
            with closing(temporal_audio_frames(prefix, index)) as src:
                for _, frame in src:
                    arr = np.asarray(frame.to_ndarray(), dtype=np.float32)
                    total_bytes += arr.nbytes
                    if total_bytes > VIDEO_AUDIO_COMPONENT_LIMIT_BYTES:
                        raise ValueError("reversed video audio exceeds the 256 MiB component limit")
                    chunks.append(arr)
                    sample_rate = frame.sample_rate
                    layout_name = frame.layout.name
            if not chunks or sample_rate is None or layout_name is None:
                return
            reversed_all = np.ascontiguousarray(np.concatenate(chunks, axis=1)[:, ::-1])
            pos = 0
            total_samples = reversed_all.shape[1]
            while pos < total_samples:
                chunk = np.ascontiguousarray(reversed_all[:, pos : pos + 1024])
                out = av.AudioFrame.from_ndarray(chunk, format="fltp", layout=layout_name)
                out.sample_rate = sample_rate
                yield Fraction(pos, sample_rate), out
                pos += chunk.shape[1]

        yield from _apply_trailing_audio(_run_reverse_audio())
        return

    if "repeat" in op_edit:
        rep = validate_video_repeat(mapping(op_edit["repeat"], "repeat"))
        if rep["audio"] == "drop":
            return
        times = cast(int, rep["times"])
        _, clip_end = _measure_clip_span(prefix)

        def _run_repeat_audio() -> Generator[tuple[Fraction, Any]]:
            for cycle in range(times):
                shift = cycle * clip_end
                with closing(
                    _fit_audio(temporal_audio_frames(prefix, index), clip_end, pad=True)
                ) as src:
                    for t, frame in src:
                        yield t + shift, frame

        yield from _apply_trailing_audio(_run_repeat_audio())
        return


def temporal_extract_audio(value: Mapping[str, object], measured_end: Fraction) -> object:
    """Extract edited AUDIO dict for disassemble_video on temporal VIDEO."""
    from .runtime import _audio_count

    if temporal_audio_dropped(value):
        return None
    if value.get("complete_audio") is not None:
        from dinkster_values import append_audio_edit, effective_audio_facts

        audio = value["complete_audio"]
        facts = effective_audio_facts(audio)
        count = round(measured_end * facts["sample_rate"])
        if facts["frames"] is not None:
            count = min(count, facts["frames"])
        return append_audio_edit(audio, {"trim": {"start_sample": 0, "sample_count": count}})
    if not _audio_count(value):
        return None
    chunks: list[np.ndarray] = []
    sample_rate: int | None = None
    total_bytes = 0
    with closing(temporal_audio_frames(value, 0)) as src:
        for _, frame in src:
            arr = np.asarray(frame.to_ndarray(), dtype=np.float32)
            total_bytes += arr.nbytes
            if total_bytes > VIDEO_AUDIO_COMPONENT_LIMIT_BYTES:
                raise ValueError("temporal video audio exceeds the 256 MiB component limit")
            chunks.append(arr)
            sample_rate = frame.sample_rate
    if not chunks or sample_rate is None:
        return None
    return {"waveform": np.concatenate(chunks, axis=1)[None], "sample_rate": sample_rate}


__all__ = [
    "VIDEO_DECODE_WORKING_SET_LIMIT_BYTES",
    "has_temporal_edits",
    "temporal_audio_dropped",
    "temporal_audio_frames",
    "temporal_extract_audio",
    "temporal_video_frames",
]
