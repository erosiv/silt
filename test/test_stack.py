"""Tests for channel stacking: silt.channel / silt.stack / silt.unstack,
view.copy_to, and the mixed tensor/view operand forms underneath them.

A stack is an ordinary tensor with a trailing channel dimension. Because
silt's shape is row-major, that makes the channels of one cell adjacent in
memory, and a channel is then a strided view with an affine index map --
which is what these tests pin down, at three levels:

  * the slice metadata (is_affine / base / step), i.e. which kernel tier an
    operation on the view will take,
  * the actual bytes, i.e. that the interleaving is what it claims to be,
  * the round-trip, i.e. that unstack(stack(x)) == x exactly.

The last one matters beyond "it works": the transport application these
exist for requires packing to be bit-identical to running the channels
separately, so an approximate round-trip would be a silent correctness bug
rather than a performance detail.
"""
import numpy as np
import pytest

import silt


def arange_tensor(*dims, start=0.0, host=silt.cpu):
    """A tensor of consecutive values, so every element is distinguishable
    and a misaddressed copy cannot pass by coincidence."""
    n = 1
    for d in dims:
        n *= d
    data = np.arange(start, start + n, dtype=np.float32).reshape(dims)
    return silt.tensor.from_numpy(data).to(host)


#
# Slice metadata: which kernel tier a channel lands on
#


def test_whole_tensor_view_is_dense():
    t = silt.zeros((8, 8))
    assert t.all().slice.is_dense
    assert t.all().slice.is_affine
    assert (t.all().slice.base, t.all().slice.step) == (0, 1)


def test_channel_slice_is_affine_with_step_equal_to_channel_count():
    """The whole reason stacking is cheap: channel k of a (W, H, C) stack
    addresses memory as k + n*C, so the copy is a strided memcpy rather
    than a per-element coordinate transform."""
    s = silt.zeros((6, 4, 5))
    for k in range(5):
        sl = silt.channel(s, k).slice
        assert sl.is_affine, f"channel {k} should be affine"
        assert (sl.base, sl.step) == (k, 5), f"channel {k}: got ({sl.base}, {sl.step})"
        assert not sl.is_dense, "a channel of a multi-channel stack is not dense"


def test_affine_base_and_step_agree_with_transform():
    """base + n*step must reproduce the general transform exactly, for
    every element -- the cached pair is an optimization, not a redefinition."""
    s = silt.zeros((6, 4, 5))
    for k in range(5):
        sl = silt.channel(s, k).slice
        assert all(sl.transform(n) == sl.base + n * sl.step for n in range(sl.elem))


def test_planar_slice_is_affine_with_step_one():
    """The other stacking layout: with the channel outermost, a channel is
    a contiguous plane, so step is 1 and only the base moves."""
    s = silt.zeros((3, 6, 4))
    for k in range(3):
        sl = s[k, 0:6:1, 0:4:1].slice
        assert sl.is_affine
        assert (sl.base, sl.step) == (k * 24, 1)


@pytest.mark.parametrize(
    "spec",
    [
        (slice(None), slice(1, 3), 0),  # partial interior extent
        (slice(None, None, 2), slice(None), 2),  # strided outer dimension
        (slice(None), slice(None), slice(1, 5, 2)),  # multi-channel, strided
        (slice(None), slice(None), slice(1, 3)),  # multi-channel sub-block
    ],
)
def test_non_affine_slices_fall_back_to_the_general_transform(spec):
    """Not every slice is affine, and the ones that are not must say so --
    a false positive here would silently misaddress memory."""
    s = silt.zeros((6, 4, 5))
    sl = s[spec].slice
    assert not sl.is_affine
    # the general path still has to be in bounds and injective
    seen = {sl.transform(n) for n in range(sl.elem)}
    assert len(seen) == sl.elem
    assert all(0 <= p < sl.maxelem for p in seen)


#
# Memory layout
#


def test_stack_interleaves_channels():
    """Channel k of cell i must sit at flat offset i*C + k. This is the
    layout claim the Lagrangian transport case depends on: one scattered
    write touches all of a cell's channels in one access."""
    a = arange_tensor(4, 3, start=0.0)
    b = arange_tensor(4, 3, start=100.0)
    c = arange_tensor(4, 3, start=200.0)

    s = silt.stack([a, b, c])
    flat = s.numpy().reshape(-1)
    sources = [t.numpy().reshape(-1) for t in (a, b, c)]

    for i in range(12):
        for k in range(3):
            assert flat[i * 3 + k] == sources[k][i], f"cell {i}, channel {k}"


def test_stack_shape_appends_the_channel_dimension():
    s = silt.stack([silt.zeros((16, 16))] * 4)
    assert s.shape == silt.shape(16, 16, 4)
    assert s.ndim == 3


def test_stack_of_1d_tensors_gives_2d():
    s = silt.stack([silt.zeros((9,))] * 3)
    assert s.shape == silt.shape(9, 3)


def test_channel_view_reports_the_unstacked_shape():
    """A channel's shape is its slice extent with the trailing singleton
    dropped, so it pairs with an unstacked tensor without reshaping."""
    s = silt.zeros((6, 4, 5))
    v = silt.channel(s, 2)
    assert v.shape == silt.shape(6, 4)
    assert v.ndim == 2
    assert v.elem == 24


#
# Round-trip
#


def test_unstack_round_trips_exactly():
    sources = [arange_tensor(5, 4, start=100.0 * k) for k in range(5)]
    out = silt.unstack(silt.stack(sources))
    assert len(out) == 5
    for k, (got, want) in enumerate(zip(out, sources)):
        assert np.array_equal(got.numpy(), want.numpy()), f"channel {k} differs"


def test_unstack_preserves_shape_and_dtype():
    sources = [arange_tensor(5, 4) for _ in range(3)]
    for got in silt.unstack(silt.stack(sources)):
        assert got.shape == silt.shape(5, 4)
        assert got.dtype == silt.float32


def test_unstack_into_existing_tensors_allocates_nothing_and_matches():
    """The hot-loop form: refill buffers that already exist. It must agree
    with the allocating form element for element."""
    sources = [arange_tensor(5, 4, start=100.0 * k) for k in range(4)]
    s = silt.stack(sources)

    dst = [silt.zeros((5, 4)) for _ in range(4)]
    returned = silt.unstack(s, out=dst)

    assert [id(t) for t in returned] == [id(t) for t in dst]
    for k, (got, want) in enumerate(zip(dst, sources)):
        assert np.array_equal(got.numpy(), want.numpy()), f"channel {k} differs"


def test_stack_into_an_existing_buffer_matches_a_fresh_one():
    sources = [arange_tensor(5, 4, start=100.0 * k) for k in range(3)]
    fresh = silt.stack(sources)

    reused = silt.zeros((5, 4, 3))
    again = silt.stack(sources, out=reused)

    assert again is reused
    assert np.array_equal(reused.numpy(), fresh.numpy())


def test_repeated_restacking_is_idempotent():
    """Packing the same data into the same buffer twice must not drift --
    the transport case repacks every step for thousands of steps."""
    sources = [arange_tensor(6, 6, start=10.0 * k) for k in range(5)]
    s = silt.stack(sources)
    first = s.numpy()
    for _ in range(5):
        silt.stack(sources, out=s)
    assert np.array_equal(s.numpy(), first)


#
# view.copy_to
#


def test_copy_to_materializes_a_channel():
    sources = [arange_tensor(4, 3, start=100.0 * k) for k in range(3)]
    s = silt.stack(sources)
    for k, want in enumerate(sources):
        got = silt.channel(s, k).copy_to()
        assert got.shape == silt.shape(4, 3)
        assert np.array_equal(got.numpy(), want.numpy())


def test_copy_to_is_independent_of_the_source():
    """copy_to owns its buffer -- writing the stack afterwards must not
    disturb what was already copied out."""
    s = silt.stack([silt.full((4, 4), 1.0), silt.full((4, 4), 2.0)])
    taken = silt.channel(s, 0).copy_to()
    silt.set_(silt.channel(s, 0), 99.0)
    assert np.array_equal(taken.numpy(), np.ones((4, 4), dtype=np.float32))


def test_copy_to_of_a_dense_view_equals_the_tensor():
    """The dense path through copy_to is a plain memcpy; it must agree with
    the strided path's result for the same data."""
    t = arange_tensor(8, 8)
    assert np.array_equal(t.all().copy_to().numpy(), t.numpy())


def test_copy_to_of_a_non_affine_view():
    """The generic tier has to materialize correctly too, not just the
    affine one."""
    t = arange_tensor(6, 4, 5)
    v = t[slice(None), slice(1, 3), 0]
    assert not v.slice.is_affine
    got = v.copy_to()
    want = t.numpy()[:, 1:3, 0]
    assert np.array_equal(got.numpy().reshape(-1), want.reshape(-1))


def test_copy_to_feeds_the_operations_that_cannot_read_a_view():
    """sort hands raw pointers to std::sort, so a channel has to be
    materialized first -- this is the documented escape hatch."""
    s = silt.stack([arange_tensor(4, 4, start=100.0), arange_tensor(4, 4)])
    dense = silt.channel(s, 1).copy_to()
    assert np.array_equal(silt.sort(dense).numpy().reshape(-1), np.arange(16, dtype=np.float32))


#
# Mixed tensor/view operands
#


def test_set_accepts_a_tensor_and_a_view_in_either_order():
    """The gap this work closed: before, only tensor/tensor and view/view
    were bound, and a mixed call silently bound to the scalar overload and
    failed inside nb::cast."""
    s = silt.zeros((4, 4, 2))
    src = silt.full((4, 4), 3.0)

    silt.set_(silt.channel(s, 0), src)  # view <- tensor
    assert np.array_equal(silt.channel(s, 0).copy_to().numpy(), src.numpy())

    dst = silt.zeros((4, 4))
    silt.set_(dst, silt.channel(s, 0))  # tensor <- view
    assert np.array_equal(dst.numpy(), src.numpy())


@pytest.mark.parametrize("op", ["add_", "multiply_", "minimum_", "maximum_"])
def test_arithmetic_ops_accept_mixed_operands(op):
    """Not just set_: every binary op takes either kind on either side."""
    s = silt.stack([silt.full((4, 4), 2.0), silt.full((4, 4), 5.0)])
    other = silt.full((4, 4), 4.0)

    getattr(silt, op)(silt.channel(s, 0), other)
    expected = {"add_": 6.0, "multiply_": 8.0, "minimum_": 2.0, "maximum_": 4.0}[op]
    assert np.array_equal(
        silt.channel(s, 0).copy_to().numpy(), np.full((4, 4), expected, dtype=np.float32)
    )
    # the untouched channel must be exactly as it was
    assert np.array_equal(
        silt.channel(s, 1).copy_to().numpy(), np.full((4, 4), 5.0, dtype=np.float32)
    )


def test_mix_accepts_mixed_operands():
    s = silt.stack([silt.full((4, 4), 0.0), silt.zeros((4, 4))])
    silt.mix_(silt.channel(s, 0), silt.full((4, 4), 10.0), 0.25)
    assert np.allclose(silt.channel(s, 0).copy_to().numpy(), 2.5)


def test_scalar_ops_still_resolve_with_a_view_lhs():
    """The scalar form takes nb::object, which accepts a view too -- the
    two-operand form must be registered first so this does not shadow it."""
    s = silt.zeros((4, 4, 3))
    silt.set_(silt.channel(s, 1), 6.0)
    assert np.array_equal(
        silt.channel(s, 1).copy_to().numpy(), np.full((4, 4), 6.0, dtype=np.float32)
    )
    assert np.array_equal(silt.channel(s, 0).copy_to().numpy(), np.zeros((4, 4), dtype=np.float32))


def test_mismatched_element_count_is_rejected():
    s = silt.zeros((4, 4, 2))
    with pytest.raises(Exception):
        silt.set_(silt.channel(s, 0), silt.zeros((8, 8)))


def test_mismatched_dtype_is_rejected():
    s = silt.zeros((4, 4, 2), dtype=silt.float32)
    with pytest.raises(Exception):
        silt.set_(silt.channel(s, 0), silt.zeros((4, 4), dtype=silt.float64))


#
# Independence: an operation on one channel must not touch its neighbours
#


def test_writing_one_channel_leaves_the_others_byte_identical():
    """With an interleaved layout, a channel's elements are interspersed
    with every other channel's, so an off-by-one in the stride corrupts a
    neighbour rather than going out of bounds -- which makes this the test
    most likely to catch an addressing mistake."""
    sources = [arange_tensor(5, 4, start=100.0 * k) for k in range(5)]
    s = silt.stack(sources)

    for target in range(5):
        silt.stack(sources, out=s)
        silt.set_(silt.channel(s, target), -1.0)
        for k in range(5):
            got = silt.channel(s, k).copy_to().numpy()
            if k == target:
                assert np.array_equal(got, np.full((5, 4), -1.0, dtype=np.float32))
            else:
                assert np.array_equal(got, sources[k].numpy()), f"channel {k} corrupted by {target}"


#
# Error handling
#


def test_stack_rejects_fewer_than_two_tensors():
    """silt.shape drops trailing singleton dimensions, so a 1-channel stack
    is not representable -- it has to be refused rather than silently
    producing a tensor whose last dimension collapsed."""
    with pytest.raises(ValueError):
        silt.stack([silt.zeros((4, 4))])
    with pytest.raises(ValueError):
        silt.stack([])


def test_stack_rejects_mismatched_inputs():
    base = silt.zeros((4, 4))
    with pytest.raises(ValueError):
        silt.stack([base, silt.zeros((8, 8))])
    with pytest.raises(ValueError):
        silt.stack([base, silt.zeros((4, 4), dtype=silt.float64)])


def test_stack_rejects_exceeding_four_dimensions():
    with pytest.raises(ValueError):
        silt.stack([silt.zeros((2, 2, 2, 2)), silt.zeros((2, 2, 2, 2))])


def test_stack_rejects_a_mismatched_out_buffer():
    sources = [silt.zeros((4, 4)), silt.zeros((4, 4))]
    with pytest.raises(ValueError):
        silt.stack(sources, out=silt.zeros((4, 4, 3)))


def test_channel_requires_at_least_two_dimensions():
    with pytest.raises(ValueError):
        silt.channel(silt.zeros((10,)), 0)


def test_channel_rejects_an_out_of_range_index():
    s = silt.zeros((4, 4, 3))
    with pytest.raises(IndexError):
        silt.channel(s, 3)
    with pytest.raises(IndexError):
        silt.channel(s, -4)


def test_negative_channel_index_counts_from_the_end():
    sources = [arange_tensor(4, 4, start=100.0 * k) for k in range(3)]
    s = silt.stack(sources)
    assert np.array_equal(silt.channel(s, -1).copy_to().numpy(), sources[2].numpy())


def test_unstack_rejects_a_mismatched_out_sequence():
    s = silt.zeros((4, 4, 3))
    with pytest.raises(ValueError):
        silt.unstack(s, out=[silt.zeros((4, 4))])


#
# A view keeps its source alive
#


def test_a_channel_view_survives_its_stack_going_out_of_scope():
    """Same lifetime guarantee as any other view (see test_slice.py), but
    reached through silt.channel rather than a raw subscript."""
    s = silt.full((4, 4, 2), 5.0)
    v = silt.channel(s, 1)
    del s
    assert np.array_equal(v.copy_to().numpy(), np.full((4, 4), 5.0, dtype=np.float32))


#
# GPU
#


@pytest.mark.gpu
def test_stack_unstack_round_trips_on_the_gpu():
    sources = [arange_tensor(32, 32, start=1000.0 * k, host=silt.gpu) for k in range(5)]
    s = silt.stack(sources)
    assert s.host == silt.gpu
    silt.synchronize()

    out = silt.unstack(s)
    silt.synchronize()
    for k, (got, want) in enumerate(zip(out, sources)):
        assert np.array_equal(got.to_cpu().numpy(), want.copy_to(silt.cpu).numpy()), f"channel {k}"


@pytest.mark.gpu
def test_gpu_stacking_matches_cpu_stacking_bit_for_bit():
    """The determinism requirement: packing must not change a value, so the
    same inputs stacked on either host have to produce identical bytes."""
    cpu_sources = [arange_tensor(32, 32, start=1000.0 * k) for k in range(5)]
    gpu_sources = [t.copy_to(silt.gpu) for t in cpu_sources]

    on_cpu = silt.stack(cpu_sources).numpy()
    on_gpu = silt.stack(gpu_sources)
    silt.synchronize()

    assert np.array_equal(on_cpu, on_gpu.to_cpu().numpy())


@pytest.mark.gpu
def test_mixed_operands_on_the_gpu():
    s = silt.zeros((32, 32, 4), host=silt.gpu)
    src = silt.full((32, 32), 3.0, host=silt.gpu)
    silt.set_(silt.channel(s, 2), src)
    silt.synchronize()
    assert np.array_equal(
        silt.channel(s, 2).copy_to(silt.cpu).numpy(), np.full((32, 32), 3.0, dtype=np.float32)
    )


@pytest.mark.gpu
def test_copy_to_crosses_hosts():
    s = silt.full((16, 16, 3), 7.0, host=silt.gpu)
    got = silt.channel(s, 1).copy_to(silt.cpu)
    assert got.host == silt.cpu
    assert np.array_equal(got.numpy(), np.full((16, 16), 7.0, dtype=np.float32))


@pytest.mark.gpu
def test_mismatched_host_is_rejected():
    s = silt.zeros((4, 4, 2), host=silt.gpu)
    with pytest.raises(Exception):
        silt.set_(silt.channel(s, 0), silt.zeros((4, 4), host=silt.cpu))
