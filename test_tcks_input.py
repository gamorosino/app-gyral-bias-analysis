from tcks_input import resolve_tcks_dir


def test_standard_layout(tmp_path):
    (tmp_path / "tcks").mkdir()
    assert resolve_tcks_dir(tmp_path / "tcks") == tmp_path / "tcks"


def test_loose_bundles_use_the_parent(tmp_path):
    (tmp_path / "track1.tck").write_bytes(b"")
    assert resolve_tcks_dir(tmp_path / "tcks") == tmp_path


def test_prefers_nested_tcks(tmp_path):
    (tmp_path / "tcks" / "tcks").mkdir(parents=True)
    assert resolve_tcks_dir(tmp_path / "tcks") == tmp_path / "tcks" / "tcks"
