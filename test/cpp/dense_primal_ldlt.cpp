// Copyright (c) 2026 Li Tang

#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <Eigen/LU>
#include <proxsuite/proxqp/dense/dense.hpp>

TEST_CASE("PrimalLDLT solves the full KKT equations")
{
  using namespace proxsuite::proxqp;
  using Matrix = Eigen::MatrixXd;
  using Vector = Eigen::VectorXd;
  constexpr isize dim = 3;

  // Unconstrained, equality-only, inequality-only, box-only, and mixed systems.
  for (const auto& shape : { std::array<isize, 3>{ 0, 0, 0 },
                             { 2, 0, 0 },
                             { 0, 2, 0 },
                             { 0, 0, 1 },
                             { 2, 2, 0 },
                             { 2, 2, 1 } }) {
    const isize n_eq = shape[0];
    const isize n_in = shape[1];
    const bool box = shape[2] != 0;
    const isize n_constraints = n_in + (box ? dim : 0);
    for (const double mu_eq : { 0.3, 1.0, 2.0 }) {
      for (const double mu_in : { 0.7, 1.0, 3.0 }) {
        // All active, a permuted subset, and no active inequalities.
        for (const int active_mode : { 0, 1, 2 }) {
          CAPTURE(n_eq, n_in, box, mu_eq, mu_in, active_mode);
          dense::QP<double> qp(dim, n_eq, n_in, box, DenseBackend::PrimalLDLT);
          qp.results.info.rho = 0.01;
          qp.results.info.mu_eq = mu_eq;
          qp.results.info.mu_eq_inv = 1.0 / mu_eq;
          qp.results.info.mu_in = mu_in;
          qp.results.info.mu_in_inv = 1.0 / mu_in;
          qp.work.H_scaled << 2.0, 0.2, -0.1, 0.2, 3.0, 0.3, -0.1, 0.3, 4.0;
          if (n_eq != 0) {
            qp.work.A_scaled << 1.0, 2.0, -0.5, -0.3, 0.7, 1.2;
          }
          if (n_in != 0) {
            qp.work.C_scaled << -1.0, 0.5, 0.2, 0.3, -0.8, 1.1;
          }
          if (box) {
            qp.work.i_scaled << 0.25, 2.0, 1.5;
          }

          std::vector<isize> order(static_cast<size_t>(n_constraints));
          std::iota(order.begin(), order.end(), isize(0));
          if (active_mode == 1 && !order.empty()) {
            std::rotate(order.begin(), order.end() - 1, order.end());
          }
          qp.work.n_c = active_mode == 0   ? n_constraints
                        : active_mode == 1 ? (n_constraints + 1) / 2
                                           : 0;
          Matrix active = Matrix::Zero(qp.work.n_c, dim);
          for (isize j = 0; j < n_constraints; ++j) {
            const isize i = order[static_cast<size_t>(j)];
            qp.work.current_bijection_map(i) = j;
            qp.work.active_inequalities[i] = j < qp.work.n_c;
            if (j < qp.work.n_c) {
              if (i < n_in) {
                active.row(j) = qp.work.C_scaled.row(i);
              } else {
                active(j, i - n_in) = qp.work.i_scaled(i - n_in);
              }
            }
          }

          const isize size = dim + n_eq + qp.work.n_c;
          Matrix kkt = Matrix::Zero(size, size);
          kkt.topLeftCorner(dim, dim) = qp.work.H_scaled;
          kkt.topLeftCorner(dim, dim).diagonal().array() += qp.results.info.rho;
          kkt.block(0, dim, dim, n_eq) = qp.work.A_scaled.transpose();
          kkt.block(dim, 0, n_eq, dim) = qp.work.A_scaled;
          kkt.block(dim, dim, n_eq, n_eq).diagonal().setConstant(-mu_eq);
          kkt.block(0, dim + n_eq, dim, qp.work.n_c) = active.transpose();
          kkt.block(dim + n_eq, 0, qp.work.n_c, dim) = active;
          kkt.bottomRightCorner(qp.work.n_c, qp.work.n_c)
            .diagonal()
            .setConstant(-mu_in);

          Vector rhs(size);
          for (isize i = 0; i < size; ++i) {
            rhs(i) = (i % 2 == 0 ? 1.0 : -1.0) * (0.4 + 0.3 * double(i));
          }
          // An independent factorization of the full system is the oracle.
          const Eigen::FullPivLU<Matrix> reference_solver(kkt);
          REQUIRE(reference_solver.isInvertible());
          const Vector reference = reference_solver.solve(rhs);

          qp.work.kkt =
            kkt.topLeftCorner(dim, dim) +
            qp.work.A_scaled.transpose() * qp.work.A_scaled / mu_eq +
            active.transpose() * active / mu_in;
          proxsuite::linalg::veg::dynstack::DynStackMut stack{
            proxsuite::linalg::veg::from_slice_mut, qp.work.ldl_stack.as_mut()
          };
          qp.work.ldl.factorize(qp.work.kkt.transpose(), stack);
          Vector result = rhs;
          dense::solve_linear_system(result,
                                     qp.model,
                                     qp.results,
                                     qp.work,
                                     n_constraints,
                                     DenseBackend::PrimalLDLT,
                                     size,
                                     stack);
          REQUIRE(result.allFinite());
          CHECK((kkt * result - rhs).lpNorm<Eigen::Infinity>() < 1e-11);
          CHECK((result - reference).lpNorm<Eigen::Infinity>() < 1e-11);
        }
      }
    }
  }
}
