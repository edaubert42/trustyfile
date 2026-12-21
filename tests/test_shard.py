"""The split of the suite over several CI runners (tests/conftest.py) drops no test."""

import pytest

from tests.conftest import shard


@pytest.mark.parametrize("total", [0, 2, 3, 100])
def test_parts_together_are_the_whole_suite(total):
    tests = list(range(total))
    parts = [shard(tests, f"{index}/3") for index in range(3)]
    assert sorted(sum(parts, [])) == tests


def test_part_that_does_not_exist_is_refused():
    """"3/3" would run almost nothing and still read as green."""
    with pytest.raises(pytest.UsageError):
        shard([1, 2, 3], "3/3")
