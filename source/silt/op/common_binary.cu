#include <iostream>
#include <silt/core/error.hpp>
#include <silt/core/operation.hpp>
#include <silt/op/common.hpp>

namespace silt {

//
// Binary Operations
//

// Set

template<typename T>
void set(tensor_t<T> lhs, const tensor_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return b;
  });
}

template EXPORT_SHARED void silt::set<int>(silt::tensor_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::set<float>(silt::tensor_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::set<double>(silt::tensor_t<double> lhs, const silt::tensor_t<double> rhs);
// int64_t: needed by make_numpy/make_torch (interop.hpp) for index_t, not
// part of the primitive-gated elementwise ops above.
template EXPORT_SHARED void silt::set<int64_t>(silt::tensor_t<int64_t> lhs, const silt::tensor_t<int64_t> rhs);

template<typename T>
void set(view_t<T> lhs, const view_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return b;
  });
}

template EXPORT_SHARED void silt::set<int>(silt::view_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::set<float>(silt::view_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::set<double>(silt::view_t<double> lhs, const silt::view_t<double> rhs);

// Add

template<typename T>
void add(tensor_t<T> lhs, const tensor_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return a + b;
  });
}

template EXPORT_SHARED void silt::add<int>(silt::tensor_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::add<float>(silt::tensor_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::add<double>(silt::tensor_t<double> lhs, const silt::tensor_t<double> rhs);

template<typename T>
void add(view_t<T> lhs, const view_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return a + b;
  });
}

template EXPORT_SHARED void silt::add<int>(silt::view_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::add<float>(silt::view_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::add<double>(silt::view_t<double> lhs, const silt::view_t<double> rhs);

// Multiply

template<typename T>
void multiply(tensor_t<T> lhs, const tensor_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return a * b;
  });
}

template EXPORT_SHARED void silt::multiply<int>(silt::tensor_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::multiply<float>(silt::tensor_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::multiply<double>(silt::tensor_t<double> lhs, const silt::tensor_t<double> rhs);

template<typename T>
void multiply(view_t<T> lhs, const view_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return a * b;
  });
}

template EXPORT_SHARED void silt::multiply<int>(silt::view_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::multiply<float>(silt::view_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::multiply<double>(silt::view_t<double> lhs, const silt::view_t<double> rhs);

// Divide

template<typename T>
void divide(tensor_t<T> lhs, const tensor_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return a / b;
  });
}

template EXPORT_SHARED void silt::divide<int>(silt::tensor_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::divide<float>(silt::tensor_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::divide<double>(silt::tensor_t<double> lhs, const silt::tensor_t<double> rhs);

template<typename T>
void divide(view_t<T> lhs, const view_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return a / b;
  });
}

template EXPORT_SHARED void silt::divide<int>(silt::view_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::divide<float>(silt::view_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::divide<double>(silt::view_t<double> lhs, const silt::view_t<double> rhs);

// Mix

template<typename T>
void mix(tensor_t<T> lhs, const tensor_t<T> rhs, const float w) {
  op::binop_inplace(lhs, rhs, [w] GPU_ENABLE(const T a, const T b) {
    return (1.0f - w) * a + w * b;
  });
}

template EXPORT_SHARED void silt::mix<int>(silt::tensor_t<int> buffer, const silt::tensor_t<int> rhs, const float w);
template EXPORT_SHARED void silt::mix<float>(silt::tensor_t<float> buffer, const silt::tensor_t<float> rhs, const float w);
template EXPORT_SHARED void silt::mix<double>(silt::tensor_t<double> buffer, const silt::tensor_t<double> rhs, const float w);

template<typename T>
void mix(view_t<T> lhs, const view_t<T> rhs, const float w) {
  op::binop_inplace(lhs, rhs, [w] GPU_ENABLE(const T a, const T b) {
    return (1.0f - w) * a + w * b;
  });
}

template EXPORT_SHARED void silt::mix<int>(silt::view_t<int> buffer, const silt::view_t<int> rhs, const float w);
template EXPORT_SHARED void silt::mix<float>(silt::view_t<float> buffer, const silt::view_t<float> rhs, const float w);
template EXPORT_SHARED void silt::mix<double>(silt::view_t<double> buffer, const silt::view_t<double> rhs, const float w);

// Minimum

template<typename T>
void minimum(tensor_t<T> lhs, const tensor_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return glm::min(a, b);
  });
}

template EXPORT_SHARED void silt::minimum<int>(silt::tensor_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::minimum<float>(silt::tensor_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::minimum<double>(silt::tensor_t<double> lhs, const silt::tensor_t<double> rhs);

template<typename T>
void minimum(view_t<T> lhs, const view_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return glm::min(a, b);
  });
}

template EXPORT_SHARED void silt::minimum<int>(silt::view_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::minimum<float>(silt::view_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::minimum<double>(silt::view_t<double> lhs, const silt::view_t<double> rhs);

// Maximum

template<typename T>
void maximum(tensor_t<T> lhs, const tensor_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return glm::max(a, b);
  });
}

template EXPORT_SHARED void silt::maximum<int>(silt::tensor_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::maximum<float>(silt::tensor_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::maximum<double>(silt::tensor_t<double> lhs, const silt::tensor_t<double> rhs);

template<typename T>
void maximum(view_t<T> lhs, const view_t<T> rhs) {
  op::binop_inplace(lhs, rhs, [] GPU_ENABLE(const T a, const T b) {
    return glm::max(a, b);
  });
}

template EXPORT_SHARED void silt::maximum<int>(silt::view_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::maximum<float>(silt::view_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::maximum<double>(silt::view_t<double> lhs, const silt::view_t<double> rhs);

//
// Mixed Tensor / View Forms:
//  Forwarders through all() into the view_t/view_t definitions above.
//

// Set

template<typename T>
void set(tensor_t<T> lhs, const view_t<T> rhs) {
  silt::set<T>(lhs.all(), rhs);
}

template<typename T>
void set(view_t<T> lhs, const tensor_t<T> rhs) {
  silt::set<T>(lhs, rhs.all());
}

template EXPORT_SHARED void silt::set<int>(silt::tensor_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::set<float>(silt::tensor_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::set<double>(silt::tensor_t<double> lhs, const silt::view_t<double> rhs);
template EXPORT_SHARED void silt::set<int>(silt::view_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::set<float>(silt::view_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::set<double>(silt::view_t<double> lhs, const silt::tensor_t<double> rhs);

// Add

template<typename T>
void add(tensor_t<T> lhs, const view_t<T> rhs) {
  silt::add<T>(lhs.all(), rhs);
}

template<typename T>
void add(view_t<T> lhs, const tensor_t<T> rhs) {
  silt::add<T>(lhs, rhs.all());
}

template EXPORT_SHARED void silt::add<int>(silt::tensor_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::add<float>(silt::tensor_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::add<double>(silt::tensor_t<double> lhs, const silt::view_t<double> rhs);
template EXPORT_SHARED void silt::add<int>(silt::view_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::add<float>(silt::view_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::add<double>(silt::view_t<double> lhs, const silt::tensor_t<double> rhs);

// Multiply

template<typename T>
void multiply(tensor_t<T> lhs, const view_t<T> rhs) {
  silt::multiply<T>(lhs.all(), rhs);
}

template<typename T>
void multiply(view_t<T> lhs, const tensor_t<T> rhs) {
  silt::multiply<T>(lhs, rhs.all());
}

template EXPORT_SHARED void silt::multiply<int>(silt::tensor_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::multiply<float>(silt::tensor_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::multiply<double>(silt::tensor_t<double> lhs, const silt::view_t<double> rhs);
template EXPORT_SHARED void silt::multiply<int>(silt::view_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::multiply<float>(silt::view_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::multiply<double>(silt::view_t<double> lhs, const silt::tensor_t<double> rhs);

// Divide

template<typename T>
void divide(tensor_t<T> lhs, const view_t<T> rhs) {
  silt::divide<T>(lhs.all(), rhs);
}

template<typename T>
void divide(view_t<T> lhs, const tensor_t<T> rhs) {
  silt::divide<T>(lhs, rhs.all());
}

template EXPORT_SHARED void silt::divide<int>(silt::tensor_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::divide<float>(silt::tensor_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::divide<double>(silt::tensor_t<double> lhs, const silt::view_t<double> rhs);
template EXPORT_SHARED void silt::divide<int>(silt::view_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::divide<float>(silt::view_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::divide<double>(silt::view_t<double> lhs, const silt::tensor_t<double> rhs);

// Mix

template<typename T>
void mix(tensor_t<T> lhs, const view_t<T> rhs, const float w) {
  silt::mix<T>(lhs.all(), rhs, w);
}

template<typename T>
void mix(view_t<T> lhs, const tensor_t<T> rhs, const float w) {
  silt::mix<T>(lhs, rhs.all(), w);
}

template EXPORT_SHARED void silt::mix<int>(silt::tensor_t<int> lhs, const silt::view_t<int> rhs, const float w);
template EXPORT_SHARED void silt::mix<float>(silt::tensor_t<float> lhs, const silt::view_t<float> rhs, const float w);
template EXPORT_SHARED void silt::mix<double>(silt::tensor_t<double> lhs, const silt::view_t<double> rhs, const float w);
template EXPORT_SHARED void silt::mix<int>(silt::view_t<int> lhs, const silt::tensor_t<int> rhs, const float w);
template EXPORT_SHARED void silt::mix<float>(silt::view_t<float> lhs, const silt::tensor_t<float> rhs, const float w);
template EXPORT_SHARED void silt::mix<double>(silt::view_t<double> lhs, const silt::tensor_t<double> rhs, const float w);

// Minimum

template<typename T>
void minimum(tensor_t<T> lhs, const view_t<T> rhs) {
  silt::minimum<T>(lhs.all(), rhs);
}

template<typename T>
void minimum(view_t<T> lhs, const tensor_t<T> rhs) {
  silt::minimum<T>(lhs, rhs.all());
}

template EXPORT_SHARED void silt::minimum<int>(silt::tensor_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::minimum<float>(silt::tensor_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::minimum<double>(silt::tensor_t<double> lhs, const silt::view_t<double> rhs);
template EXPORT_SHARED void silt::minimum<int>(silt::view_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::minimum<float>(silt::view_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::minimum<double>(silt::view_t<double> lhs, const silt::tensor_t<double> rhs);

// Maximum

template<typename T>
void maximum(tensor_t<T> lhs, const view_t<T> rhs) {
  silt::maximum<T>(lhs.all(), rhs);
}

template<typename T>
void maximum(view_t<T> lhs, const tensor_t<T> rhs) {
  silt::maximum<T>(lhs, rhs.all());
}

template EXPORT_SHARED void silt::maximum<int>(silt::tensor_t<int> lhs, const silt::view_t<int> rhs);
template EXPORT_SHARED void silt::maximum<float>(silt::tensor_t<float> lhs, const silt::view_t<float> rhs);
template EXPORT_SHARED void silt::maximum<double>(silt::tensor_t<double> lhs, const silt::view_t<double> rhs);
template EXPORT_SHARED void silt::maximum<int>(silt::view_t<int> lhs, const silt::tensor_t<int> rhs);
template EXPORT_SHARED void silt::maximum<float>(silt::view_t<float> lhs, const silt::tensor_t<float> rhs);
template EXPORT_SHARED void silt::maximum<double>(silt::view_t<double> lhs, const silt::tensor_t<double> rhs);

//
// Materialization
//

template<typename T>
tensor_t<T> contiguous(const view_t<T> view, const host_t target) {

  // Shaped from the slice extent, so trailing singleton dimensions drop.
  const silt::slice::vec_t extent = view.slice().extent();
  tensor_t<T> out(silt::shape(extent[0], extent[1], extent[2], extent[3]), view.host());

  if (out.elem() > 0) {
    if (view.slice().is_dense()) {
      const copy_t kind = view.host() == silt::host_t::CPU ? copy_t::HOST_TO_HOST : copy_t::DEVICE_TO_DEVICE;
      silt::device_copy(out.data(), view.data(), out.size(), kind);
    } else {
      silt::set<T>(out, view);
    }
  }

  out.to(target);
  return out;
}

template EXPORT_SHARED silt::tensor_t<int> silt::contiguous<int>(const silt::view_t<int> view, const silt::host_t target);
template EXPORT_SHARED silt::tensor_t<float> silt::contiguous<float>(const silt::view_t<float> view, const silt::host_t target);
template EXPORT_SHARED silt::tensor_t<double> silt::contiguous<double>(const silt::view_t<double> view, const silt::host_t target);

} // end of namespace silt
