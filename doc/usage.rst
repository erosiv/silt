Using silt
==========

Fundamentally, the goal of silt is to enable the building of modular tensor accelerated libraries without heavy infrastructure or modifications of your build system. Therefore, silt has been designed to be *trivially includable* in your CMake + CUDA project.

Building a CUDA Library
-----------------------

1. Import git submodule:

silt is most easily imported into your project as a git submodule:

.. code::
  bash

  git submodule add git@github.com:erosiv/silt.git ext/silt
  git submodule update --init --recursive

2. Add to CMake:

silt can then be built by adding it as a subdirectory to your ``CMakeLists.txt``.

.. code::
  CMake

  add_subdirectory(${CMAKE_SOURCE_DIR}/ext/silt silt)

This exposes the shared C++/CUDA library as ``silt_lib``, aliased as
``silt::silt``. The ``silt`` python module is *not* built here: ``python/`` is
added only when silt is the top-level project, so a submodule consumer gets the
C++ library alone.

3. Link to your C++ Library:

Finally, you can make the headers available and link silt to your own C++ library in CMake:

.. code::
  CMake

  target_link_libraries(${TARGET_NAME} PUBLIC silt::silt)

Full CMake Example
^^^^^^^^^^^^^^^^^^

.. code::
  CMake

  # my_lib CMakeLists.txt Example

  set(TARGET_NAME my_lib)
  add_library(${TARGET_NAME} STATIC)
  set_target_properties(${TARGET_NAME} PROPERTIES 
    LINKER_LANGUAGE CUDA
  )

  target_include_directories(${TARGET_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/source>
    .
  )

  target_sources(${TARGET_NAME} PUBLIC
    # ... .cpp source files ...
  )

  # ... other dependencies ...

  add_subdirectory(${CMAKE_SOURCE_DIR}/ext/silt silt)
  target_link_libraries(${TARGET_NAME} PUBLIC silt::silt)

Choosing CUDA Architectures
---------------------------

silt defaults to ``native``, the architecture of the GPU in the build machine.
A consuming project normally wants that too, and need do nothing.

The decision is a cache entry set without ``FORCE``, before ``project()``. It
therefore reaches every nested ``add_subdirectory`` at any depth, and the
**outermost** project to configure is the one that decides. As the consumer, that
is you: silt will not override a value you have already set, and neither will any
other library in the chain that follows the same pattern.

To build for machines other than your own, set ``CUDAARCHS`` before configuring:

.. code::
  bash

  CUDAARCHS="86-real;89-real;120-real;120-virtual" cmake -S . -B build

or equivalently pass ``-DCMAKE_CUDA_ARCHITECTURES=...``. A plain number (``86``)
embeds both SASS and PTX; ``-real`` embeds SASS only and ``-virtual`` PTX only.
One ``-real`` per target architecture gives each of those GPUs native code with no
JIT at load, and a single trailing ``-virtual`` from the newest architecture covers
cards released later.

If you prefer to fix the set inside your own project rather than pass it in each
time, set it before your ``project()`` call and silt will inherit it:

.. code::
  CMake

  set(CMAKE_CUDA_ARCHITECTURES "86-real;89-real;120-real;120-virtual"
      CACHE STRING "CUDA architectures to build for")

  project(my_lib LANGUAGES CXX CUDA)

The ordering matters. Enabling the CUDA language initialises that cache entry from
nvcc's own default (``sm_75`` under CUDA 13), so anything placed after ``project()``
is too late, and an ``if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)`` test there can
never fire.

Note that ``native`` requires a GPU to be present at configure time: CMake fails
with *"CUDA_ARCHITECTURES is set to native, but no GPU was detected"* on a machine
without one, so build machines and CI runners need an explicit list.

Building Python Bindings
------------------------

When building python bindings that expose functions which accept silt types, you can either link silt explicitly in CMake, or you can link your C++ library.

The silt repository itself generates the python bindings for silt, you can inspect ``CMakeLists.txt`` to see an example linking structure.

Note that when you use `silt` as a dependency in a separate project's python bindings, it is interoperable with other libraries that use `silt`. This is possible because of ``dllexport`` directives on the primary exposed type: the tensor.

Running Tests
-------------

Python tests (the primary test suite) use ``pytest``:

.. code::
  bash

  pip install --no-build-isolation -ve ".[test]"
  pytest test

Tests that need a GPU are marked and auto-skip when none is detected.

A small C++ test target covers ownership/lifetime behaviour that is not reachable
from Python (see :doc:`extending`). It is off by default; build it explicitly:

.. code::
  bash

  cmake -S . -B build -DSILT_BUILD_TESTS=ON
  cmake --build build
  ctest --test-dir build --output-on-failure
