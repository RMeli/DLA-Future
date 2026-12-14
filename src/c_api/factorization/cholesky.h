//
// Distributed Linear Algebra with Future (DLAF)
//
// Copyright (c) ETH Zurich
// All rights reserved.
//
// Please, refer to the LICENSE file in the root directory.
// SPDX-License-Identifier: BSD-3-Clause
//

#pragma once

#include <utility>

#include <blas.hh>
#include <blas/util.hh>
#include <mpi.h>

#include <pika/init.hpp>

#include <dlaf/blas/enum_parse.h>
#include <dlaf/factorization/cholesky.h>
#include <dlaf/matrix/copy.h>
#include <dlaf/matrix/matrix.h>
#include <dlaf/matrix/matrix_mirror.h>
#include <dlaf_c/desc.h>
#include <dlaf_c/grid.h>
#include <dlaf_c/utils.h>

#include "../blacs.h"
#include "../utils.h"

template <typename T>
int cholesky_factorization(const int dlaf_context, const char uplo, T* a,
                           const DLAF_descriptor dlaf_desca) {
  using MatrixHost = dlaf::matrix::Matrix<T, dlaf::Device::CPU>;
  using MatrixDevice = dlaf::matrix::Matrix<T, dlaf::Device::Default>;
  using MatrixMirror = dlaf::matrix::MatrixMirror<T, dlaf::Device::Default, dlaf::Device::CPU>;

  DLAF_ASSERT(dlaf_desca.i == 0, dlaf_desca.i);
  DLAF_ASSERT(dlaf_desca.j == 0, dlaf_desca.j);

  PikaRunningScope pika_scope;

  auto& communicator_grid = grid_from_context(dlaf_context);

  auto layout = make_layout(dlaf_desca, communicator_grid);

  MatrixHost matrix_host(layout, a);

  const auto opt_dist_device = get_device_distribution(matrix_host.distribution());

  if (opt_dist_device) {
    DLAF_ASSERT(block_sizes_commensurate(matrix_host.distribution(), *opt_dist_device),
                "DLAF_INTERNAL_BLOCK_SIZE must be commensurate with the matrix block size",
                matrix_host.distribution().block_size(), opt_dist_device->block_size());

    MatrixDevice matrix_device(*opt_dist_device);

    dlaf::matrix::copy(matrix_host, matrix_device, communicator_grid);

    dlaf::cholesky_factorization<dlaf::Backend::Default, dlaf::Device::Default, T>(
        communicator_grid, dlaf::internal::char2uplo(uplo), matrix_device);

    dlaf::matrix::copy(matrix_device, matrix_host, communicator_grid);
  }
  else {  // No redistribution needed, use MatrixMirror to avoid extra copy
    MatrixMirror matrix(matrix_host);

    dlaf::cholesky_factorization<dlaf::Backend::Default, dlaf::Device::Default, T>(
        communicator_grid, dlaf::internal::char2uplo(uplo), matrix.get());
  }

  matrix_host.waitLocalTiles();

  return 0;
}

#ifdef DLAF_WITH_SCALAPACK

template <typename T>
void pxpotrf(const char uplo, const int n, T* a, const int ia, const int ja, const int desca[9],
             int& info) {
  DLAF_ASSERT(desca[0] == 1, desca[0]);
  DLAF_ASSERT(ia == 1, ia);
  DLAF_ASSERT(ja == 1, ja);

  auto dlaf_desca = make_dlaf_descriptor(n, n, ia, ja, desca);

  auto _info = cholesky_factorization(desca[1], uplo, a, dlaf_desca);
  info = _info;
}

#endif
