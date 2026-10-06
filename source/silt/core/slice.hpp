#pragma once

#include <silt/silt.hpp>
#include <silt/core/error.hpp>
#include <silt/core/shape.hpp>
#include <silt/core/types.hpp>

namespace silt {

//! slice is a type for index conversions that supports multi-dimensional slicing.
//!
//! This type exists primarily so that tensor operations can be executed on subspaces.
//! This is distinct from a shape because it performs additional computations to transform
//! coordinates, whereas the regular shape assumes densely packed regular data.
//!
//! \todo Consider copy-free transpositions and other ordering implementations.
//!
struct slice {

  using vec_t = glm::vec<4, int>;

  // Constructors

  GPU_ENABLE slice(int d0, int d1, int d2, int d3): _shape{d0, d1, d2, d3} {
    this->reset();
  }

  GPU_ENABLE slice(int d0, int d1, int d2): _shape{d0, d1, d2, 1} {
    this->reset();
  }

  GPU_ENABLE slice(int d0, int d1): _shape{d0, d1, 1, 1} {
    this->reset();
  }

  GPU_ENABLE slice(int d0): _shape{d0, 1, 1, 1} {
    this->reset();
  }

  GPU_ENABLE slice(): _shape{1, 1, 1, 1} {
    this->reset();
  }

  GPU_ENABLE slice(const silt::shape shape): slice(shape[0], shape[1], shape[2], shape[3]) {}

  // Member Data Lookup

  GPU_ENABLE inline silt::shape shape() const { return this->_shape; }
  GPU_ENABLE inline int dim() const { return this->_shape.dim(); }
  GPU_ENABLE inline int64_t maxelem() const { return this->_shape.elem(); }

  GPU_ENABLE inline vec_t offset() const { return this->_offset; }
  GPU_ENABLE inline vec_t stride() const { return this->_stride; }
  GPU_ENABLE inline vec_t extent() const { return this->_extent; }
  GPU_ENABLE inline int64_t elem() const {
    return silt::shape::count_elem(this->_extent);
  }

  // Cached Affine Map

  GPU_ENABLE inline bool is_affine() const { return this->_step >= 0; } //!< True if transform() is base() + n * step()
  GPU_ENABLE inline int64_t base() const { return this->_base; }        //!< Affine origin, i.e. transform(0)
  GPU_ENABLE inline int64_t step() const { return this->_step; }        //!< Affine step, or -1 if not affine

  //! True if transform() is the identity.
  GPU_ENABLE inline bool is_dense() const {
    return this->_base == 0 && this->_step == 1;
  }

  //
  // Slice Manipulation
  //

  void reshape(int d0, int d1 = 1, int d2 = 1, int d3 = 1) {
    this->_shape.reshape(d0, d1, d2, d3);
    this->reset();
  }

  void flatten() {
    this->reshape(this->_shape.elem());
    this->reset();
  }

  //! Slice Index along individual Dimension.
  //! This is the single place slicing is validated and clamped -- callers
  //! (e.g. the Python __getitem__ binding) should unpack raw offset/stride/
  //! extent and forward here rather than re-implementing this logic.
  void index(const int dim, int offset, int stride, int extent) {

    if (dim < 0 || dim >= 4)
      throw silt::error::out_of_bounds(dim, 4);

    if (stride <= 0)
      throw std::invalid_argument("slice stride must be positive");

    // Offset must be within shape bound
    const int bound = this->_shape.ext()[dim];
    if (offset >= bound)
      throw silt::error::out_of_bounds(offset, bound);

    if (extent <= 0)
      throw std::invalid_argument("slice extent must be positive");

    // Extent is clamped to maximum extent.
    // Ceiling division: a partial final stride step still counts as
    // an element (e.g. bound=5, offset=0, stride=2 has 3 elements: 0,2,4).
    extent = std::min(extent, (bound - offset + stride - 1) / stride);

    this->_offset[dim] = offset;
    this->_stride[dim] = stride;
    this->_extent[dim] = extent;
    this->_affine();
  }

  GPU_ENABLE void reset() {
    this->_offset = {0, 0, 0, 0};
    this->_stride = {1, 1, 1, 1};
    this->_extent = this->_shape.ext();
    this->_affine();
  }

  //
  // Coordinate Transform Methods
  //

  GPU_ENABLE int64_t transform(const int64_t index) const {
    if (this->_step >= 0)
      return this->_base + index * this->_step;
    vec_t value = this->_unflatten(index);
    return this->_shape.flatten(this->offset() + this->stride() * value);
  }

private:
  //! Compute the Position in Slice-Space
  GPU_ENABLE vec_t _unflatten(const int64_t index) const {
    vec_t value{0};
    int64_t scale = 1;
    for (int d = this->dim() - 1; d >= 0; --d) {
      value[d] = (int)((index / scale) % this->_extent[d]);
      scale *= this->_extent[d];
    }
    return value;
  }

  //! Recompute the cached (base, step) pair, or set step = -1 if not affine.
  GPU_ENABLE void _affine() {

    this->_base = this->_shape.flatten(this->_offset);

    int64_t phys = 1;
    int64_t logi = 1;
    int64_t step = 1;
    bool found = false;

    for (int d = this->dim() - 1; d >= 0; --d) {

      if (this->_extent[d] > 1) {
        const int64_t scaled = (int64_t)this->_stride[d] * phys;
        if (scaled % logi != 0) {
          this->_step = -1;
          return;
        }
        const int64_t candidate = scaled / logi;
        if (!found) {
          step = candidate;
          found = true;
        } else if (candidate != step) {
          this->_step = -1;
          return;
        }
      }

      phys *= this->_shape.ext()[d];
      logi *= this->_extent[d];
    }

    this->_step = step;
  }

  silt::shape _shape; //!< Underlying Shape
  vec_t _offset;      //!< Per-Dimension Offset
  vec_t _stride;      //!< Per-Dimension Stride
  vec_t _extent;      //!< Per-Dimension Extent
  int64_t _base = 0;  //!< Cached Affine Origin
  int64_t _step = -1; //!< Cached Affine Step, -1 if Not Affine
};

} // end of namespace silt
