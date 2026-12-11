import pytest

from cv_template.boxes import Box, box_area, iou


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        # Identical boxes
        ((0, 0, 100, 100), (0, 0, 100, 100), 1.0),
        # No overlap
        ((0, 0, 50, 50), (100, 100, 150, 150), 0.0),
        # Partial overlap
        ((10, 10, 110, 110), (60, 60, 160, 160), 1 / 7),
        # One box completely inside another
        ((0, 0, 100, 100), (25, 25, 75, 75), 0.25),
        # Boxes touching at an edge
        ((0, 0, 50, 50), (50, 0, 100, 50), 0.0),
    ],
)
def test_iou(a: Box, b: Box, expected: float) -> None:
    assert iou(a, b) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((0, 0, 10, 10), 100.0),
        ((2, 3, 6, 8), 20.0),
        ((5, 0, 5, 10), 0.0),  # zero width: valid, but has no area
    ],
)
def test_box_area(box: Box, expected: float) -> None:
    assert box_area(box) == pytest.approx(expected)


def test_iou_is_symmetric() -> None:
    a: Box = (0, 0, 10, 10)
    b: Box = (5, 5, 15, 15)
    assert iou(a, b) == pytest.approx(iou(b, a))


def test_box_area_rejects_inverted_box() -> None:
    with pytest.raises(ValueError, match="invalid box"):
        box_area((10, 0, 0, 10))  # x2 < x1


def test_iou_rejects_inverted_box() -> None:
    with pytest.raises(ValueError, match="invalid box"):
        iou((0, 0, 10, 10), (0, 10, 10, 0))  # y2 < y1 in the second box


def test_iou_of_two_empty_boxes_is_zero() -> None:
    # Union is 0, so overlap/union would be 0/0. We define it as 0.0:
    # empty boxes share no area, and 0.0 keeps metric averages finite.
    assert iou((5, 5, 5, 5), (5, 5, 5, 5)) == 0.0
