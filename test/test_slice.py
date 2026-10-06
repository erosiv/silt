"""Tests for slicing (silt.tensor.__getitem__), backed by silt::slice.

silt.slice itself only exposes read-only introspection (dim, shape,
offset, stride, extent, transform); the construction logic lives in
silt::slice::index(), which is only reachable from Python through
tensor slicing -- so that is what these tests exercise.

Note: a bare `t[a:b:c]` passes a single slice object to __getitem__,
not a tuple, and the C++ binding expects a tuple. Use a trailing comma
(`t[a:b:c,]`) to index a 1D tensor here.
"""
import numpy as np
import pytest

import silt
from conftest import run_python


def test_full_slice_default_matches_original_extent():
    t = silt.tensor(silt.float32, silt.shape(10))
    v = t[0:10:1,]
    assert v.slice.extent[0] == 10


def test_offset_slice_respects_bound():
    t = silt.tensor(silt.float32, silt.shape(10))
    v = t[2:10:1,]
    assert v.slice.offset[0] == 2
    assert v.slice.extent[0] == 8


def test_offset_beyond_bound_raises():
    t = silt.tensor(silt.float32, silt.shape(10))
    with pytest.raises(Exception):
        _ = t[15:20:1,]


def test_strided_slice_includes_the_last_valid_element():
    """silt::slice::index() clamps the requested extent with
    `(bound - offset) / stride`, which truncates rather than rounds up.
    For bound=10, offset=0, stride=3 the valid indices are 0, 3, 6, 9 --
    four elements -- but the clamp currently yields 3, silently
    dropping the last one.
    """
    t = silt.tensor(silt.float32, silt.shape(10))
    v = t[0:10:3,]
    assert v.slice.extent[0] == 4, (
        "strided slice dropped its last valid element: "
        f"got extent {v.slice.extent[0]}, expected 4"
    )


def test_strided_slice_writes_reach_every_selected_element():
    """The same bug, observed through data rather than metadata: with
    the extent under-counted, a `silt.set` on the slice currently
    leaves the last valid stride position untouched, which is the
    user-visible symptom."""
    t = silt.tensor(silt.float32, silt.shape(10))
    silt.set_(t, 0.0)
    v = t[0:10:3,]
    silt.set_(v, 1.0)
    data = t.numpy()
    expected = np.zeros(10, dtype=np.float32)
    expected[0:10:3] = 1.0
    np.testing.assert_array_equal(data, expected)


def test_single_index_selects_one_element():
    t = silt.tensor(silt.float32, silt.shape(10))
    silt.set_(t, 0.0)
    v = t[3,]
    assert v.slice.extent[0] == 1
    silt.set_(v, 9.0)
    data = t.numpy()
    assert data[3] == pytest.approx(9.0)
    assert data[2] == pytest.approx(0.0)
    assert data[4] == pytest.approx(0.0)


def test_view_survives_source_tensor_being_dropped():
    """A view held a raw pointer into its source tensor_t<T> with no
    ownership tie, so once the last Python reference to the source
    tensor was dropped, the view's buffer was freed out from under it
    -- a use-after-free on the very next operation. Run in a subprocess
    since that is undefined behaviour, not just a wrong-answer bug.
    """
    result = run_python(
        """
        import silt
        t = silt.tensor(silt.float32, silt.shape(10))
        silt.set_(t, 0.0)
        v = t[0:10:1,]
        del t
        silt.set_(v, 5.0)
        assert v.elem == 10
        assert v.type == silt.float32
        print("OK")
        """
    )
    assert not result.crashed, (
        f"using a view after its source tensor was dropped crashed.\n"
        f"stdout={result.stdout}\nstderr={result.stderr}"
    )
    assert "OK" in result.stdout, (
        f"stdout={result.stdout}\nstderr={result.stderr}"
    )


def test_open_slice_spans_the_whole_dimension():
    """A bare `:` has no stop; it must resolve against the dimension
    rather than being taken as an (overflowing) extent."""
    t = silt.tensor(silt.float32, silt.shape(4, 4, 3))
    v = t[:, :, 1]
    assert [v.slice.extent[i] for i in range(3)] == [4, 4, 1]
    assert [v.slice.offset[i] for i in range(3)] == [0, 0, 1]
    assert v.elem == 16


def test_stop_bounds_the_extent_not_just_the_start():
    t = silt.tensor(silt.float32, silt.shape(10))
    v = t[2:6,]
    assert v.slice.offset[0] == 2
    assert v.slice.extent[0] == 4


def test_partial_slice_writes_touch_exactly_the_selected_elements():
    t = silt.tensor(silt.float32, silt.shape(10))
    silt.set_(t, 0.0)
    silt.set_(t[2:6,], 1.0)
    expected = np.zeros(10, dtype=np.float32)
    expected[2:6] = 1.0
    np.testing.assert_array_equal(t.numpy(), expected)


def test_negative_bounds_count_from_the_end():
    t = silt.tensor(silt.float32, silt.shape(10))
    v = t[-3:,]
    assert v.slice.offset[0] == 7
    assert v.slice.extent[0] == 3
    assert t[-1,].slice.offset[0] == 9


def test_integer_index_out_of_range_raises():
    t = silt.tensor(silt.float32, silt.shape(10))
    with pytest.raises(IndexError):
        _ = t[10,]
    with pytest.raises(IndexError):
        _ = t[-11,]


#
# The cached affine map
#
#  slice caches (base, step) whenever its index transform is linear in the
#  flat index, which is what decides the kernel tier an operation on a view
#  of it takes (see source/silt/core/operation.hpp). The exhaustive check
#  that the cache never disagrees with the general transform lives in
#  test/cpp/test_slice.cpp -- it sweeps ~100k slices, too many to drive
#  through the bindings. These cover the behaviour a caller can see.


def test_an_unsliced_view_is_dense():
    t = silt.tensor(silt.float32, silt.shape(8, 8))
    sl = t[:, :].slice
    assert sl.is_affine
    assert sl.is_dense
    assert (sl.base, sl.step) == (0, 1)


def test_a_contiguous_subrange_is_affine_but_not_dense():
    """Offset alone keeps the map linear; it just no longer starts at 0."""
    t = silt.tensor(silt.float32, silt.shape(10))
    sl = t[2:6,].slice
    assert sl.is_affine
    assert not sl.is_dense
    assert (sl.base, sl.step) == (2, 1)


def test_a_strided_1d_slice_is_affine_with_that_stride():
    t = silt.tensor(silt.float32, silt.shape(10))
    sl = t[1:10:3,].slice
    assert sl.is_affine
    assert (sl.base, sl.step) == (1, 3)


def test_a_trailing_index_is_affine_with_the_dimension_as_step():
    """The stacking case: the last dimension indexed to one element, every
    earlier dimension taken whole."""
    t = silt.tensor(silt.float32, silt.shape(4, 4, 3))
    sl = t[:, :, 1].slice
    assert sl.is_affine
    assert (sl.base, sl.step) == (1, 3)


def test_a_leading_index_is_affine_with_step_one():
    """The other way round: a contiguous plane, so only the base moves."""
    t = silt.tensor(silt.float32, silt.shape(3, 4, 4))
    sl = t[2, :, :].slice
    assert sl.is_affine
    assert (sl.base, sl.step) == (32, 1)


def test_a_single_element_slice_is_affine():
    t = silt.tensor(silt.float32, silt.shape(8, 8))
    sl = t[3, 4].slice
    assert sl.is_affine
    assert sl.elem == 1
    assert sl.base == 3 * 8 + 4


@pytest.mark.parametrize(
    "spec",
    [
        (slice(None), slice(1, 3), 0),  # partial interior extent
        (slice(None, None, 2), slice(None), 2),  # strided outer dimension
        (slice(None), slice(None), slice(1, 3)),  # multi-channel sub-block
        (slice(None), slice(None), slice(1, 5, 2)),  # strided sub-block
    ],
)
def test_slices_that_are_not_affine_say_so(spec):
    """A false positive would silently misaddress memory rather than
    fault, so the predicate has to be conservative."""
    t = silt.tensor(silt.float32, silt.shape(6, 4, 5))
    assert not t[spec].slice.is_affine


def test_the_affine_map_reproduces_the_general_transform():
    t = silt.tensor(silt.float32, silt.shape(6, 4, 5))
    for k in range(5):
        sl = t[:, :, k].slice
        assert sl.is_affine
        assert all(sl.transform(n) == sl.base + n * sl.step for n in range(sl.elem))


def test_transform_stays_in_bounds_on_the_general_path():
    t = silt.tensor(silt.float32, silt.shape(6, 4, 5))
    sl = t[slice(None), slice(1, 3), 0].slice
    assert not sl.is_affine
    seen = {sl.transform(n) for n in range(sl.elem)}
    assert len(seen) == sl.elem
    assert all(0 <= p < sl.maxelem for p in seen)


def test_slicing_a_dimension_clears_dense_and_reslicing_restores_nothing_stale():
    """A slice object is reused across index() calls, so a stale cached
    pair would survive into the next lookup."""
    sl = silt.slice(6, 4, 5)
    assert sl.is_dense

    sl.index(2, 2, 1, 1)
    assert sl.is_affine
    assert (sl.base, sl.step) == (2, 5)

    sl.index(1, 1, 1, 2)  # now non-affine
    assert not sl.is_affine

    sl.reset()
    assert sl.is_dense
    assert (sl.base, sl.step) == (0, 1)
