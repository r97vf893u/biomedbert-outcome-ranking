import pytest

from src.transfer import complete_write


def test_interrupted_write_keeps_the_old_file(tmp_path):
    path = tmp_path / "state"
    path.write_text("old")
    with pytest.raises(InterruptedError):
        with complete_write(path) as partial:
            partial.write_text("new")
            raise InterruptedError
    assert path.read_text() == "old"
