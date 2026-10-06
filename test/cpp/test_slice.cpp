// Tests for slice's cached affine map and the kernel tiers it selects.
//
// slice::_affine() claims that `base + n * step` reproduces the general
// unflatten/flatten transform for a large family of slices. That claim is a
// correctness precondition for the dense and affine kernel tiers in
// op/operation.hpp, and a false positive from is_affine() would silently
// misaddress memory rather than fault -- so the sweep below is exhaustive
// over every (offset, stride, extent) triple slice::index accepts, for a set
// of small shapes, rather than sampled. That is ~100k slices, which is far
// too slow to drive through the Python bindings.
//
// Per slice it checks that:
//
//   1. if is_affine, base + n*step equals the general transform for every n,
//   2. transform() stays in bounds and is injective either way,
//   3. is_dense implies the identity map.
//
// See test/cpp/CMakeLists.txt for why this target does not define HAS_CUDA.

#include <doctest/doctest.h>

#include <silt/core/slice.hpp>
#include <silt/core/tensor.hpp>
#include <silt/op/common.hpp>

#include <algorithm>
#include <set>
#include <vector>

using silt::slice;

namespace {

//! True when two shapes agree. silt::shape has no operator== in C++ (only
//! the Python binding defines __eq__), so compare what it does: the active
//! dimension count and the extent vector.
bool same_shape(const silt::shape& a, const silt::shape& b) {
  return a.dim() == b.dim() && a.ext() == b.ext();
}

//! The general transform, written independently of the cached pair -- a
//! second implementation on purpose, so a bug in _affine() cannot hide by
//! also being present in the reference.
int64_t reference_transform(const slice& sl, const int64_t index) {

  const silt::shape shape = sl.shape();
  const slice::vec_t offset = sl.offset();
  const slice::vec_t stride = sl.stride();
  const slice::vec_t extent = sl.extent();

  // position in slice space, innermost dimension varying fastest
  int64_t position[4] = {0, 0, 0, 0};
  int64_t scale = 1;
  for (int d = shape.dim() - 1; d >= 0; --d) {
    position[d] = (index / scale) % extent[d];
    scale *= extent[d];
  }

  // flatten through the underlying shape
  int64_t flat = 0;
  for (int d = 0; d < shape.dim(); ++d) {
    flat *= shape.ext()[d];
    flat += offset[d] + stride[d] * position[d];
  }
  return flat;
}

struct report {
  int64_t checked = 0;
  int64_t affine = 0;
  int64_t dense = 0;
  int64_t generic = 0;
  int64_t affine_mispredictions = 0;
  int64_t out_of_bounds = 0;
  int64_t not_injective = 0;
  int64_t dense_not_identity = 0;
};

//! Accumulates findings rather than asserting, so the sweep records one
//! doctest assertion at the end instead of millions.
//!
//! `stamp` is a scratch buffer of at least maxelem entries, reused across
//! calls; `generation` distinguishes this call's marks from earlier ones, so
//! injectivity costs no clearing pass.
void audit(const slice& sl, report& out, std::vector<int64_t>& stamp, const int64_t generation) {

  ++out.checked;
  const int64_t elem = sl.elem();

  if (sl.is_affine()) {
    ++out.affine;
    if (sl.is_dense())
      ++out.dense;
    for (int64_t n = 0; n < elem; ++n) {
      if (sl.base() + n * sl.step() != reference_transform(sl, n)) {
        ++out.affine_mispredictions;
        break;
      }
    }
  } else {
    ++out.generic;
  }

  for (int64_t n = 0; n < elem; ++n) {
    const int64_t p = sl.transform(n);
    if (p < 0 || p >= sl.maxelem()) {
      ++out.out_of_bounds;
      break;
    }
    if (stamp[p] == generation) {
      ++out.not_injective;
      break;
    }
    stamp[p] = generation;
  }

  if (sl.is_dense()) {
    for (int64_t n = 0; n < elem; ++n) {
      if (sl.transform(n) != n) {
        ++out.dense_not_identity;
        break;
      }
    }
  }
}

//! Every (offset, stride, extent) triple slice::index accepts for `bound`,
//! packed into a vec_t as {offset, stride, extent, unused}.
std::vector<slice::vec_t> triples(const int bound) {
  std::vector<slice::vec_t> out;
  for (int offset = 0; offset < bound; ++offset)
    for (int stride = 1; stride <= bound; ++stride)
      for (int extent = 1; extent <= bound; ++extent)
        out.push_back({offset, stride, extent, 0});
  return out;
}

} // namespace

TEST_SUITE("slice affine map") {

  TEST_CASE("a fresh slice over a whole shape is dense") {
    const slice sl(512, 512);
    CHECK(sl.is_affine());
    CHECK(sl.is_dense());
    CHECK(sl.base() == 0);
    CHECK(sl.step() == 1);
  }

  TEST_CASE("a channel of an interleaved stack is affine with step C") {
    // The layout silt.stack produces: (W, H, C) with C innermost, so
    // channel k lives at k, k + C, k + 2C, ...
    constexpr int W = 6, H = 4, C = 5;
    for (int k = 0; k < C; ++k) {
      slice sl(W, H, C);
      sl.index(0, 0, 1, W);
      sl.index(1, 0, 1, H);
      sl.index(2, k, 1, 1);

      CHECK(sl.is_affine());
      CHECK_FALSE(sl.is_dense());
      CHECK(sl.base() == k);
      CHECK(sl.step() == C);
      CHECK(sl.elem() == W * H);

      // The per-channel element order matches a standalone (W, H) tensor's
      // flat order, which is what makes set(tensor, view) a straight
      // elementwise copy with no reindexing on the tensor side.
      for (int x = 0; x < W; ++x)
        for (int y = 0; y < H; ++y)
          CHECK(sl.transform(x * H + y) == (x * H + y) * C + k);
    }
  }

  TEST_CASE("channels of a stack partition the buffer exactly") {
    constexpr int W = 5, H = 3, C = 4;
    std::set<int64_t> covered;
    for (int k = 0; k < C; ++k) {
      slice sl(W, H, C);
      sl.index(2, k, 1, 1);
      for (int64_t n = 0; n < sl.elem(); ++n)
        covered.insert(sl.transform(n));
    }
    CHECK((int64_t)covered.size() == (int64_t)W * H * C);
    CHECK(*covered.begin() == 0);
    CHECK(*covered.rbegin() == (int64_t)W * H * C - 1);
  }

  TEST_CASE("a plane of a planar stack is affine with step 1") {
    constexpr int C = 3, W = 6, H = 4;
    for (int k = 0; k < C; ++k) {
      slice sl(C, W, H);
      sl.index(0, k, 1, 1);
      CHECK(sl.is_affine());
      CHECK(sl.step() == 1);
      CHECK(sl.base() == (int64_t)k * W * H);
      // dense only for the first plane, whose base is 0
      CHECK(sl.is_dense() == (k == 0));
    }
  }

  TEST_CASE("a single element is trivially affine") {
    slice sl(8, 8);
    sl.index(0, 3, 1, 1);
    sl.index(1, 4, 1, 1);
    CHECK(sl.is_affine());
    CHECK(sl.elem() == 1);
    CHECK(sl.base() == 3 * 8 + 4);
    CHECK(sl.transform(0) == 3 * 8 + 4);
  }

  TEST_CASE("slices that are not affine report so") {
    // A partial interior extent breaks the carry between dimensions.
    {
      slice sl(6, 4, 5);
      sl.index(1, 1, 1, 2);
      sl.index(2, 0, 1, 1);
      CHECK_FALSE(sl.is_affine());
    }
    // So does a strided outer dimension over a full interior one.
    {
      slice sl(6, 4, 5);
      sl.index(0, 0, 2, 6);
      sl.index(2, 2, 1, 1);
      CHECK_FALSE(sl.is_affine());
    }
    // And a multi-channel sub-block, strided or not.
    {
      slice sl(6, 4, 5);
      sl.index(2, 1, 2, 2);
      CHECK_FALSE(sl.is_affine());
    }
    {
      slice sl(6, 4, 5);
      sl.index(2, 1, 1, 2);
      CHECK_FALSE(sl.is_affine());
    }
  }

  TEST_CASE("the cache is refreshed by every mutation") {
    slice sl(6, 4, 5);
    CHECK(sl.is_dense());

    sl.index(2, 2, 1, 1);
    CHECK(sl.base() == 2);
    CHECK(sl.step() == 5);

    sl.reset();
    CHECK(sl.is_dense());
    CHECK(sl.base() == 0);
    CHECK(sl.step() == 1);

    // Non-affine, then back to dense -- the sentinel has to clear.
    sl.index(1, 1, 1, 2);
    CHECK_FALSE(sl.is_affine());
    sl.reset();
    CHECK(sl.is_affine());
    CHECK(sl.is_dense());

    // reshape resets too
    sl.index(2, 3, 1, 1);
    CHECK_FALSE(sl.is_dense());
    sl.reshape(120);
    CHECK(sl.is_dense());
  }

  TEST_CASE("exhaustive sweep: the cached pair never disagrees with the transform") {
    // Small extents on purpose: the sweep is the cartesian product of every
    // accepted triple per dimension, so extents grow it cubically. These
    // shapes cover ~100k slices in well under a second.
    const std::vector<slice> shapes = {
        slice(4, 3, 3),    // interleaved stack
        slice(3, 4, 3),    // planar stack
        slice(5, 3),       // 2D
        slice(6),          // 1D
        slice(2, 2, 2, 2), // 4D
        slice(4, 3, 1),    // trailing singleton: dim collapses to 2
        slice(5, 1, 2),    // interior singleton
    };

    report total;
    int64_t generation = 0;

    // one scratch buffer, sized for the largest shape in the set
    int64_t capacity = 0;
    for (const slice& s : shapes)
      capacity = std::max(capacity, s.maxelem());
    std::vector<int64_t> stamp((size_t)capacity, -1);

    for (const slice& base : shapes) {

      const int dim = base.dim();
      std::vector<std::vector<slice::vec_t>> options;
      for (int d = 0; d < (dim > 0 ? dim : 1); ++d)
        options.push_back(triples(base.shape().ext()[d]));

      // odometer over the per-dimension option lists
      std::vector<size_t> at(options.size(), 0);
      for (;;) {

        slice sl = base;
        for (size_t d = 0; d < options.size(); ++d) {
          const slice::vec_t triple = options[d][at[d]];
          sl.index((int)d, triple[0], triple[1], triple[2]);
        }
        audit(sl, total, stamp, ++generation);

        size_t d = 0;
        for (; d < at.size(); ++d) {
          if (++at[d] < options[d].size())
            break;
          at[d] = 0;
        }
        if (d == at.size())
          break;
      }
    }

    // The sweep is only meaningful if it actually exercised both paths.
    CHECK(total.checked > 50000);
    CHECK(total.affine > 0);
    CHECK(total.dense > 0);
    CHECK(total.generic > 0);

    CHECK(total.affine_mispredictions == 0);
    CHECK(total.out_of_bounds == 0);
    CHECK(total.not_injective == 0);
    CHECK(total.dense_not_identity == 0);
  }
}

TEST_SUITE("mixed tensor/view operations") {

  TEST_CASE("packing and unpacking a stack round-trips on the CPU") {
    // The C++ equivalent of silt.stack / silt.unstack, and the place the
    // mixed set(tensor_t, view_t) / set(view_t, tensor_t) forms are used.
    constexpr int W = 5, H = 4, C = 3;

    std::vector<silt::tensor_t<float>> sources;
    for (int k = 0; k < C; ++k) {
      silt::tensor_t<float> t(silt::shape(W, H), silt::CPU);
      for (int64_t n = 0; n < (int64_t)t.elem(); ++n)
        t[n] = (float)(100 * k + n);
      sources.push_back(t);
    }

    silt::tensor_t<float> stack(silt::shape(W, H, C), silt::CPU);

    // pack: view <- tensor
    for (int k = 0; k < C; ++k) {
      silt::view_t<float> channel = stack.all();
      channel.index(2, k, 1, 1);
      silt::set<float>(channel, sources[k]);
    }

    // the result is interleaved
    for (int64_t cell = 0; cell < (int64_t)W * H; ++cell)
      for (int k = 0; k < C; ++k)
        CHECK(stack[cell * C + k] == sources[k][cell]);

    // unpack: tensor <- view
    for (int k = 0; k < C; ++k) {
      silt::view_t<float> channel = stack.all();
      channel.index(2, k, 1, 1);

      silt::tensor_t<float> out(silt::shape(W, H), silt::CPU);
      silt::set<float>(out, channel);

      for (int64_t n = 0; n < (int64_t)out.elem(); ++n)
        CHECK(out[n] == sources[k][n]);
    }
  }

  TEST_CASE("tensor_t::all() yields a dense, shape-preserving view") {
    silt::tensor_t<float> t(silt::shape(8, 4), silt::CPU);
    const silt::view_t<float> v = t.all();
    CHECK(v.slice().is_dense());
    CHECK(same_shape(v.slice().shape(), t.shape()));
    CHECK(v.elem() == t.elem());
    CHECK(v.data() == t.data());
  }

  TEST_CASE("contiguous() materializes a channel at the extent's shape") {
    constexpr int W = 4, H = 3, C = 2;
    silt::tensor_t<float> stack(silt::shape(W, H, C), silt::CPU);
    for (int64_t n = 0; n < (int64_t)stack.elem(); ++n)
      stack[n] = (float)n;

    silt::view_t<float> channel = stack.all();
    channel.index(2, 1, 1, 1);

    const silt::tensor_t<float> packed = silt::contiguous<float>(channel, silt::CPU);

    // trailing singleton dropped: a (W, H, 1) extent becomes a 2D (W, H)
    CHECK(packed.shape().dim() == 2);
    CHECK(packed.shape()[0] == W);
    CHECK(packed.shape()[1] == H);
    CHECK(packed.elem() == (size_t)W * H);
    CHECK(packed.data() != stack.data());

    for (int64_t n = 0; n < (int64_t)packed.elem(); ++n)
      CHECK(packed[n] == (float)(n * C + 1));
  }

  TEST_CASE("contiguous() of a dense view copies the whole tensor") {
    silt::tensor_t<float> t(silt::shape(6, 5), silt::CPU);
    for (int64_t n = 0; n < (int64_t)t.elem(); ++n)
      t[n] = (float)(n * 3);

    const silt::tensor_t<float> copy = silt::contiguous<float>(t.all(), silt::CPU);
    CHECK(same_shape(copy.shape(), t.shape()));
    CHECK(copy.data() != t.data());
    for (int64_t n = 0; n < (int64_t)t.elem(); ++n)
      CHECK(copy[n] == t[n]);
  }

  TEST_CASE("contiguous() of a non-affine view still packs correctly") {
    // The generic tier: a partial interior extent.
    constexpr int W = 4, H = 4, C = 3;
    silt::tensor_t<float> stack(silt::shape(W, H, C), silt::CPU);
    for (int64_t n = 0; n < (int64_t)stack.elem(); ++n)
      stack[n] = (float)n;

    silt::view_t<float> v = stack.all();
    v.index(1, 1, 1, 2); // rows 1..2 of the second dimension
    v.index(2, 0, 1, 1); // channel 0
    REQUIRE_FALSE(v.slice().is_affine());

    const silt::tensor_t<float> packed = silt::contiguous<float>(v, silt::CPU);
    CHECK(packed.elem() == (size_t)W * 2);

    // element order is row-major over the extent (W, 2, 1)
    int64_t n = 0;
    for (int x = 0; x < W; ++x)
      for (int y = 1; y < 3; ++y)
        CHECK(packed[n++] == (float)((x * H + y) * C));
  }

  TEST_CASE("writing one channel leaves its neighbours untouched") {
    // With an interleaved layout a stride error corrupts a neighbouring
    // channel rather than running off the end, so this is the check most
    // likely to catch one.
    constexpr int W = 4, H = 4, C = 4;
    silt::tensor_t<float> stack(silt::shape(W, H, C), silt::CPU);
    silt::set(stack, 0.0f);

    silt::view_t<float> channel = stack.all();
    channel.index(2, 2, 1, 1);
    silt::set(channel, 1.0f);

    for (int64_t cell = 0; cell < (int64_t)W * H; ++cell)
      for (int k = 0; k < C; ++k)
        CHECK(stack[cell * C + k] == (k == 2 ? 1.0f : 0.0f));
  }
}
