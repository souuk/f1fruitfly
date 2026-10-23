import pytest

from flydriver import resources


@pytest.mark.parametrize("percent,expected", [(75, 12), (50, 8), (100, 16), (1, 1), (74, 11)])
def test_cpu_share_selects_a_bounded_thread_pool(monkeypatch, percent, expected):
    monkeypatch.setattr(resources, "available_cpu_count", lambda: 16)
    assert resources.training_thread_count(cpu_percent=percent) == expected


@pytest.mark.parametrize("percent", [0, -1, 101, float("nan"), float("inf")])
def test_invalid_cpu_share_is_rejected(percent):
    with pytest.raises(ValueError, match="CPU percent"):
        resources.training_thread_count(cpu_percent=percent)


@pytest.mark.parametrize("threads", [0, -1, 17, 1.5, True])
def test_invalid_explicit_threads_are_rejected(monkeypatch, threads):
    monkeypatch.setattr(resources, "available_cpu_count", lambda: 16)
    with pytest.raises(ValueError, match="threads"):
        resources.training_thread_count(threads=threads)


def test_available_cpu_count_is_positive():
    assert resources.available_cpu_count() >= 1
