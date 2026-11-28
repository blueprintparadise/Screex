import numpy as np

from screex.core import mapper


def test_gray_to_ascii_endpoints():
    ramp = " .:-=+*#%@"  # 10 chars; index = v*9//255
    arr = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    out = mapper.gray_to_ascii(arr, ramp=ramp)
    assert out == " @\n@ "


def test_auto_rows_halves_for_char_aspect():
    # square image, char cells ~2x tall -> rows ~ cols/2
    assert mapper.auto_rows(width=100, height=100, cols=120, char_aspect=2.0) == 60


def test_frame_to_ascii_shape():
    gray = np.tile(np.arange(256, dtype=np.uint8), (64, 1))  # 64x256 gradient
    out = mapper.frame_to_ascii(gray, cols=40)
    lines = out.split("\n")
    assert all(len(line) == 40 for line in lines)
    assert len(lines) == mapper.auto_rows(256, 64, 40)


def test_edge_magnitude_uniform_is_zero():
    flat = np.full((8, 8), 128, dtype=np.uint8)
    assert int(mapper.edge_magnitude(flat).max()) == 0


def test_edge_magnitude_preserves_changes_along_a_single_axis():
    row = np.array([[0, 0, 20]], dtype=np.uint8)
    expected = np.array([[0, 127, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(mapper.edge_magnitude(row), expected)
    np.testing.assert_array_equal(mapper.edge_magnitude(row.T), expected.T)
    np.testing.assert_array_equal(mapper.edge_magnitude(row[:, :1]), [[0]])


def test_frame_to_ascii_renders_edges_after_resizing_to_one_row_or_column():
    gray = np.tile(np.repeat([0, 0, 240], 20).astype(np.uint8), (2, 1))
    assert mapper.frame_to_ascii(gray, cols=3, edge=True, ramp=" .+*") == " .*"
    lines = mapper.frame_to_ascii(gray.T, cols=1, edge=True).splitlines()
    assert len(lines) == mapper.auto_rows(2, 60, 1)
    assert all(len(line) == 1 for line in lines)
    assert any(line != " " for line in lines)
