"""Independent picture groups preserve real work without changing fixed parts."""

from typing import Any

import pytest
from dinkster_inference_wire.batching import IndependentImageOperation


def test_independent_picture_tail_is_opt_in_and_bounded() -> None:
    torch = pytest.importorskip("torch")
    from dinkster_values import edited_image_from_array

    pixels = torch.arange(5 * 2 * 3 * 3).reshape(5, 2, 3, 3).float() / 100
    stored = (pixels * 255).round().to(torch.uint8).numpy()
    for source in (pixels, edited_image_from_array(stored)):
        for merge, sizes in ((False, [2, 2, 2]), (True, [2, 3])):
            parts: list[int] = []

            def encode(part: Any, parts: list[int] = parts) -> Any:
                parts.append(part.shape[0])
                return part.square()

            result = IndependentImageOperation(part_size=2, merge_tail=merge).run(source, encode)
            expected = pixels if source is pixels else torch.from_numpy(stored).float() / 255
            torch.testing.assert_close(result, expected.square(), rtol=0, atol=0)
            assert parts == sizes
    sizes = []

    def count(part: Any) -> Any:
        sizes.append(part.shape[0])
        return part

    IndependentImageOperation(part_size=2, merge_tail=True).run(pixels[:1], count)
    assert sizes == [1]
