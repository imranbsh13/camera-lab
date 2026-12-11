"""Bounding-box utilities. A box is (x1, y1, x2, y2) with x1 <= x2 and y1 <= y2."""

Box = tuple[float, float, float, float]


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    if x2 < x1 or y2 < y1:
        raise ValueError(f"invalid box {box}: need x1 <= x2 and y1 <= y2")

    return (x2 - x1) * (y2 - y1)


def iou(a: Box, b: Box) -> float:
    area_a = box_area(a)
    area_b = box_area(b)

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    # Calculate intersection dimensions
    inter_width = max(0.0, x2 - x1)
    inter_height = max(0.0, y2 - y1)

    inter_area = inter_width * inter_height
    union_area = area_a + area_b - inter_area
    if union_area == 0.0:
        return 0.0
    return inter_area / union_area
