import numpy as np

from mwm.data.grid import tile, zero_first_frame_cells


def _cell(value, t=3, h=4, w=5):
    return np.full((t, h, w, 3), value, dtype=np.float32)


def test_tile_places_cells_row_major():
    video = tile([[_cell(0), _cell(1), _cell(2)], [_cell(3), _cell(4), _cell(5)]])
    assert video.shape == (3, 8, 15, 3)
    for r in range(2):
        for c in range(3):
            assert (video[:, r * 4:(r + 1) * 4, c * 5:(c + 1) * 5] == r * 3 + c).all()


def test_tile_matches_per_frame_concatenation():
    rng = np.random.default_rng(0)
    cells = [[rng.random((2, 4, 4, 3)) for _ in range(2)] for _ in range(2)]
    ref = np.stack([np.concatenate([np.concatenate([cells[r][0][t], cells[r][1][t]], axis=1) for r in range(2)], axis=0)
                    for t in range(2)])
    np.testing.assert_array_equal(tile(cells), ref)


def test_zero_first_frame_cells_only_touches_frame_zero():
    video = np.ones((3, 8, 15, 3), np.float32)
    zero_first_frame_cells(video, np.array([[False, True, True], [False, False, True]]))
    assert (video[1:] == 1).all()
    assert (video[0, :4, :5] == 1).all() and (video[0, :4, 5:] == 0).all()
    assert (video[0, 4:, :10] == 1).all() and (video[0, 4:, 10:] == 0).all()
