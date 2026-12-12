import pytest

from camera_lab.timing import frame_stats


def test_perfect_30_fps() -> None:
    timestamps = [i / 30 for i in range(0, 31)]
    stats = frame_stats(timestamps=timestamps)

    assert stats.n_frames == 31
    assert stats.fps == pytest.approx(30.0)
    assert stats.mean_interval_ms == pytest.approx(1000 / 30)
    assert stats.jitter_ms == pytest.approx(0.0, abs=1e-9)
    assert stats.max_interval_ms == pytest.approx(1000 / 30)


def test_dropped_frame() -> None:
    timestamps = [i / 30 for i in range(31)]

    # Simulate a dropped frame by removing a timestamp.
    del timestamps[15]

    stats = frame_stats(timestamps)

    assert stats.n_frames == 30
    assert stats.fps == pytest.approx(29.0)
    assert stats.max_interval_ms == pytest.approx(2000 / 30)


def test_insufficient_timestamps() -> None:
    with pytest.raises(ValueError, match="at least two"):
        frame_stats([0.0])


def test_non_increasing_timestamps() -> None:
    timestamps = [0.0, 0.1, 0.05, 0.2]

    with pytest.raises(ValueError, match="strictly increasing"):
        frame_stats(timestamps)
