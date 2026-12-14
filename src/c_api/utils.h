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

#include <optional>
#include <tuple>

#include <dlaf/communication/communicator_grid.h>
#include <dlaf/matrix/col_major_layout.h>
#include <dlaf/matrix/distribution.h>

dlaf::matrix::ColMajorLayout make_layout(const struct DLAF_descriptor dlaf_desc,
                                         dlaf::comm::CommunicatorGrid& grid);

dlaf::common::Ordering char2order(const char order);

dlaf::comm::CommunicatorGrid& grid_from_context(int dlaf_context);

/// Returns the block size to use for device matrices in DLA-Future C API solvers.
/// Reads from DLAF_INTERNAL_BLOCK_SIZE environment variable, returns std::nullopt if not set.
std::optional<SizeType> get_internal_block_size();

/// Returns the device matrix distribution if redistribution is needed, std::nullopt otherwise.
///
/// Redistribution is needed when DLAF_INTERNAL_BLOCK_SIZE is set and differs from the host
/// block size. The returned distribution uses the same process grid and source rank as @p dist_host,
/// but with the block size from DLAF_INTERNAL_BLOCK_SIZE.
std::optional<dlaf::matrix::Distribution> get_device_distribution(
    const dlaf::matrix::Distribution& dist_host);

/// Returns true if two block sizes are commensurate (one is a multiple of the other) in each
/// dimension, as required by a copy with redistribution.
inline bool block_sizes_commensurate(const dlaf::matrix::Distribution& dist_a,
                                     const dlaf::matrix::Distribution& dist_b) {
  const auto a = dist_a.block_size();
  const auto b = dist_b.block_size();
  return (a.rows() % b.rows() == 0 || b.rows() % a.rows() == 0) &&
         (a.cols() % b.cols() == 0 || b.cols() % a.cols() == 0);
}

struct [[nodiscard]] PikaRunningScope {
  PikaRunningScope() {
    pika::resume();
  }

  ~PikaRunningScope() {
    pika::suspend();
  }

  PikaRunningScope(const PikaRunningScope&) = delete;
  PikaRunningScope& operator=(const PikaRunningScope&) = delete;
  PikaRunningScope(PikaRunningScope&&) = delete;
  PikaRunningScope& operator=(PikaRunningScope&&) = delete;
};
