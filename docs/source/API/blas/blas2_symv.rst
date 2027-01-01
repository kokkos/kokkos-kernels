KokkosBlas::symv
################

Defined in header: :code:`KokkosBlas2_symv.hpp`

.. code:: c++

  template <class ExecutionSpace, class AViewType, class XViewType, class YViewType, bool Hermitian = false>
  void symv(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
            const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y);

  template <class AViewType, class XViewType, class YViewType, bool Hermitian = false>
  void symv(const char uplo[], typename AViewType::const_value_type& alpha, const AViewType& A, const XViewType& x,
            typename YViewType::const_value_type& beta, const YViewType& y);

Perform a dense symmetric matrix-vector multiplication

.. math::

   y = \beta * y + \alpha * A * x

where only one triangle of ``A`` is referenced, the other one being deduced from ``A = A^T``.

1. Compute the product using resources from the ``space`` instance, or
2. Compute the product using resources from the default instance of ``typename AViewType::execution_space``.

The function will throw a runtime exception if any of the following conditions are not met:

- ``uplo`` stores a valid control value, see below
- ``A.extent(0) == A.extent(1) && A.extent(0) == x.extent(0) && A.extent(0) == y.extent(0)``

.. note::

   For complex scalars, ``A`` is symmetric and not Hermitian: no entry is conjugated. Use :doc:`hemv <blas2_hemv>`, or set ``Hermitian`` to ``true``, if ``A`` is Hermitian. The corresponding host routines, ``csymv`` and ``zsymv``, are part of LAPACK and not of the reference BLAS. They are called when the LAPACK or MKL TPL is enabled, otherwise (and with Accelerate) the native implementation is used.

Parameters
==========

:space: execution space instance.

:uplo: "U" or "u" if the upper triangle of ``A`` is stored, "L" or "l" if the lower triangle of ``A`` is stored, all characters after the first one are ignored. This refers to the entries ``A(i, j)`` with ``i <= j`` and ``i >= j`` respectively, regardless of the layout of ``A``.

:alpha, beta: scaling parameters for ``A*x`` and ``y``, respectively. If ``beta`` is zero, ``y`` does not need to be initialized.

:A: symmetric matrix being multiplied with ``x``.

:x, y: input and output vectors for the matrix-vector multiplication, respectively.


Type Requirements
-----------------

- `execution_space` must be a Kokkos `execution space <https://kokkos.org/kokkos-core-wiki/API/core/execution_spaces.html>`_

- `AViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 2 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename AViewType::memory_space>::accessible``

- `XViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 1 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename XViewType::memory_space>::accessible``

- `YViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 1 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename YViewType::memory_space>::accessible``
  - ``std::is_same_v<typename YViewType::value_type, typename YViewType::non_const_value_type>``

Example
=======

.. literalinclude:: ../../../../example/docs/blas/KokkosBlas2_docs_symv.cpp
  :language: c++
