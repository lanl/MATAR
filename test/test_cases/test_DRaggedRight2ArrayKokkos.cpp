/**********************************************************************************************
 © 2020. Triad National Security, LLC. All rights reserved.
 This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos
 National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S.
 Department of Energy/National Nuclear Security Administration. All rights in the program are
 reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear
 Security Administration. The Government is granted for itself and others acting on its behalf a
 nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare
 derivative works, distribute copies to the public, perform publicly and display publicly, and
 to permit others to do so.
 This program is open source under the BSD-3 License.
 Redistribution and use in source and binary forms, with or without modification, are permitted
 provided that the following conditions are met:

 1.  Redistributions of source code must retain the above copyright notice, this list of
 conditions and the following disclaimer.

 2.  Redistributions in binary form must reproduce the above copyright notice, this list of
 conditions and the following disclaimer in the documentation and/or other materials
 provided with the distribution.

 3.  Neither the name of the copyright holder nor the names of its contributors may be used
 to endorse or promote products derived from this software without specific prior
 written permission.
 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
 IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
 CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
 OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
 ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 **********************************************************************************************/


#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <cstddef>
#include <string>
#include <vector>

#include "matar.h"   // DCArrayKokkos, DRaggedRight2ArrayKokkos, FOR_ALL, FOR_REDUCE_SUM, ...

using namespace mtr;

// ===========================================================================
// Host-side helpers (no parallel loops)
// ===========================================================================
namespace {

void make_strides(const std::vector<size_t>& sj,
                  const std::vector<size_t>& sk,
                  DCArrayKokkos<size_t>& out_j,
                  DCArrayKokkos<size_t>& out_k)
{
    const size_t n = sj.size();
    out_j = DCArrayKokkos<size_t>(n, "strides_j_in");
    out_k = DCArrayKokkos<size_t>(n, "strides_k_in");
    for (size_t i = 0; i < n; i++) {
        out_j.host(i) = sj[i];
        out_k.host(i) = sk[i];
    }
    out_j.update_device();
    out_k.update_device();
}

// Host reference prefix sum of block sizes
std::vector<size_t> expected_start(const std::vector<size_t>& sj,
                                   const std::vector<size_t>& sk)
{
    std::vector<size_t> start(sj.size() + 1, 0);
    for (size_t i = 0; i < sj.size(); i++) {
        start[i + 1] = start[i] + sj[i] * sk[i];
    }
    return start;
}

DCArrayKokkos<size_t> make_device_vec(const std::vector<size_t>& v, const char* name)
{
    DCArrayKokkos<size_t> d(v.size(), name);
    for (size_t i = 0; i < v.size(); i++) d.host(i) = v[i];
    d.update_device();
    return d;
}

} // namespace

// ===========================================================================
// Device kernels.
// These are free functions (NOT inside TEST bodies) so that CUDA/HIP extended
// lambdas are legal. None of them are called from a constructor.
// ===========================================================================
namespace ragged_kernels {

// Count mismatches between array strides (device) and expected strides
size_t count_stride_errors(DRaggedRight2ArrayKokkos<double>& a,
                           DCArrayKokkos<size_t>& exp_j,
                           DCArrayKokkos<size_t>& exp_k,
                           const size_t n)
{
    size_t errors = 0, local = 0;
    FOR_REDUCE_SUM(i, 0, n, local, {
        if (a.stride_j(i) != exp_j(i)) local += 1;
        if (a.stride_k(i) != exp_k(i)) local += 1;
    }, errors);
    Kokkos::fence();
    return errors;
}

// Each element stores its own expected flat offset
void fill_with_offsets(DRaggedRight2ArrayKokkos<size_t>& a,
                       DCArrayKokkos<size_t>& d_start,
                       const size_t nrows)
{
    FOR_ALL(i, 0, nrows, {
        const size_t J = a.stride_j(i);
        const size_t K = a.stride_k(i);
        for (size_t j = 0; j < J; j++) {
            for (size_t k = 0; k < K; k++) {
                a(i, j, k) = d_start(i) + j * K + k;
            }
        }
    });
    Kokkos::fence();
}

void fill_pattern(DRaggedRight2ArrayKokkos<double>& a, const size_t nrows)
{
    FOR_ALL(i, 0, nrows, {
        for (size_t j = 0; j < a.stride_j(i); j++) {
            for (size_t k = 0; k < a.stride_k(i); k++) {
                a(i, j, k) = 1000.0 * i + 10.0 * j + k;
            }
        }
    });
    Kokkos::fence();
}

size_t count_pattern_errors(DRaggedRight2ArrayKokkos<double>& a, const size_t nrows)
{
    size_t errors = 0, local = 0;
    FOR_REDUCE_SUM(i, 0, nrows, local, {
        for (size_t j = 0; j < a.stride_j(i); j++) {
            for (size_t k = 0; k < a.stride_k(i); k++) {
                if (a(i, j, k) != 1000.0 * i + 10.0 * j + k) local += 1;
            }
        }
    }, errors);
    Kokkos::fence();
    return errors;
}

// Verify device memory holds dp[n] == 2*n
size_t count_doubled_index_errors(int* dp, const size_t len)
{
    size_t errors = 0, local = 0;
    FOR_REDUCE_SUM(n, 0, len, local, {
        if (dp[n] != static_cast<int>(n) * 2) local += 1;
    }, errors);
    Kokkos::fence();
    return errors;
}

// C-order flat index for a uniform N x J x K layout
void fill_uniform_c_order(DRaggedRight2ArrayKokkos<size_t>& a,
                          const size_t N, const size_t J, const size_t K)
{
    FOR_ALL(i, 0, N, {
        for (size_t j = 0; j < J; j++) {
            for (size_t k = 0; k < K; k++) {
                a(i, j, k) = k + K * (j + J * i);
            }
        }
    });
    Kokkos::fence();
}

void write_first_element(DRaggedRight2ArrayKokkos<double>& b, const double value)
{
    FOR_ALL(i, 0, 1, {
        b(0, 0, 0) = value;
    });
    Kokkos::fence();
}

} // namespace ragged_kernels

// ===========================================================================
// Fixture: block sizes 6, 6, 5, 4 -> total 21
// All data is created in SetUp(), never in the constructor.
// ===========================================================================
class RaggedRight2Test : public ::testing::Test {
protected:
    std::vector<size_t>   sj;
    std::vector<size_t>   sk;
    DCArrayKokkos<size_t> in_j;
    DCArrayKokkos<size_t> in_k;

    void SetUp() override
    {
        sj = {2, 3, 1, 4};
        sk = {3, 2, 5, 1};
        make_strides(sj, sk, in_j, in_k);
    }
};

// ===========================================================================
// Tests
// ===========================================================================

TEST(RaggedRight2ArrayKokkos, DefaultConstructor)
{
    DRaggedRight2ArrayKokkos<double> a;
    EXPECT_EQ(a.size(),   static_cast<size_t>(0));
    EXPECT_EQ(a.dims(0),  static_cast<size_t>(0));
}

TEST_F(RaggedRight2Test, SizeAndDims)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    EXPECT_EQ(a.dims(0), sj.size());
    EXPECT_EQ(a.size(),  static_cast<size_t>(21));
}

TEST_F(RaggedRight2Test, StridesHost)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    for (size_t i = 0; i < sj.size(); i++) {
        EXPECT_EQ(a.stride_j_host(i), sj[i]) << "row " << i;
        EXPECT_EQ(a.stride_k_host(i), sk[i]) << "row " << i;
    }
}

TEST_F(RaggedRight2Test, StridesDevice)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");

    DCArrayKokkos<size_t> exp_j = make_device_vec(sj, "exp_j");
    DCArrayKokkos<size_t> exp_k = make_device_vec(sk, "exp_k");

    const size_t errors =
        ragged_kernels::count_stride_errors(a, exp_j, exp_k, sj.size());
    EXPECT_EQ(errors, static_cast<size_t>(0));
}

// If the layout is correct (contiguous, no gaps, no overlap),
// then host_pointer()[n] == n for all n.
TEST_F(RaggedRight2Test, LayoutContiguousNonOverlapping)
{
    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "a");
    DCArrayKokkos<size_t> d_start =
        make_device_vec(expected_start(sj, sk), "d_start");

    ragged_kernels::fill_with_offsets(a, d_start, sj.size());
    a.update_host();

    const size_t* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) {
        EXPECT_EQ(p[n], n) << "flat index " << n;
    }
}

TEST_F(RaggedRight2Test, WriteReadRoundtripDevice)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    const size_t nrows = sj.size();

    ragged_kernels::fill_pattern(a, nrows);
    const size_t errors = ragged_kernels::count_pattern_errors(a, nrows);

    EXPECT_EQ(errors, static_cast<size_t>(0));
}

TEST_F(RaggedRight2Test, SetValues)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    a.set_values(3.5);
    Kokkos::fence();
    a.update_host();

    const double* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) {
        EXPECT_NEAR(p[n], 3.5, 1e-15) << "flat index " << n;
    }
}

TEST_F(RaggedRight2Test, UpdateDeviceRoundtrip)
{
    DRaggedRight2ArrayKokkos<int> a(in_j, in_k, "a");

    int* hp = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) hp[n] = static_cast<int>(n) * 2;
    a.update_device();

    const size_t errors =
        ragged_kernels::count_doubled_index_errors(a.device_pointer(), a.size());
    EXPECT_EQ(errors, static_cast<size_t>(0));
}

TEST(RaggedRight2ArrayKokkos, ZeroSizedRows)
{
    // Rows 1 and 3 have zero-size blocks
    std::vector<size_t> sj{2, 0, 3, 4};
    std::vector<size_t> sk{2, 5, 2, 0};   // 4, 0, 6, 0 -> total 10

    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "zero_rows");
    EXPECT_EQ(a.size(),  static_cast<size_t>(10));
    EXPECT_EQ(a.dims(0), static_cast<size_t>(4));

    DCArrayKokkos<size_t> d_start =
        make_device_vec(expected_start(sj, sk), "d_start");

    ragged_kernels::fill_with_offsets(a, d_start, sj.size());
    a.update_host();

    const size_t* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) {
        EXPECT_EQ(p[n], n) << "flat index " << n;
    }
}

TEST(RaggedRight2ArrayKokkos, SingleRow)
{
    std::vector<size_t> sj{4}, sk{5};
    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<float> a(in_j, in_k, "single");
    EXPECT_EQ(a.dims(0), static_cast<size_t>(1));
    EXPECT_EQ(a.size(),  static_cast<size_t>(20));
}

TEST(RaggedRight2ArrayKokkos, UniformMatchesRegularArray)
{
    const size_t N = 5, J = 3, K = 4;
    std::vector<size_t> sj(N, J), sk(N, K);
    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "uniform");
    EXPECT_EQ(a.size(), N * J * K);

    ragged_kernels::fill_uniform_c_order(a, N, J, K);
    a.update_host();

    const size_t* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) {
        EXPECT_EQ(p[n], n) << "flat index " << n;
    }
}

TEST_F(RaggedRight2Test, ShallowCopySharesData)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    a.set_values(0.0);
    Kokkos::fence();

    DRaggedRight2ArrayKokkos<double> b = a;

    EXPECT_EQ(b.size(),  a.size());
    EXPECT_EQ(b.dims(0), a.dims(0));
    EXPECT_EQ(b.device_pointer(), a.device_pointer());
    EXPECT_EQ(b.host_pointer(),   a.host_pointer());

    // Write through b, observe through a
    ragged_kernels::write_first_element(b, 42.0);
    a.update_host();
    EXPECT_NEAR(a.host_pointer()[0], 42.0, 1e-15);
}

TEST_F(RaggedRight2Test, GetName)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "my_ragged_array");
    EXPECT_NE(a.get_name().find("my_ragged_array"), std::string::npos);
}

TEST(RaggedRight2ArrayKokkos, UserBlockSizes)
{
    // block 0 = 10x30  ->    300 elems, start      0
    // block 1 =  5x4   ->     20 elems, start    300
    // block 2 = 2000x52-> 104000 elems, start    320
    // end                                      104320
    std::vector<size_t> sj{10, 5, 2000};
    std::vector<size_t> sk{30, 4, 52};

    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "user_blocks");
    EXPECT_EQ(a.dims(0), static_cast<size_t>(3));
    EXPECT_EQ(a.size(),  static_cast<size_t>(104320));

    DCArrayKokkos<size_t> d_start =
        make_device_vec(expected_start(sj, sk), "d_start");

    ragged_kernels::fill_with_offsets(a, d_start, sj.size());
    a.update_host();

    const size_t* p = a.host_pointer();
    size_t bad = 0;
    for (size_t n = 0; n < a.size(); n++) {
        if (p[n] != n) bad++;
    }
    EXPECT_EQ(bad, static_cast<size_t>(0));

    // Spot-check the block boundaries
    EXPECT_EQ(p[299],    static_cast<size_t>(299));     // last of block 0
    EXPECT_EQ(p[300],    static_cast<size_t>(300));     // first of block 1
    EXPECT_EQ(p[319],    static_cast<size_t>(319));     // last of block 1
    EXPECT_EQ(p[320],    static_cast<size_t>(320));     // first of block 2
    EXPECT_EQ(p[104319], static_cast<size_t>(104319));  // last of block 2

    // Strides per block
    EXPECT_EQ(a.stride_j_host(2), static_cast<size_t>(2000));
    EXPECT_EQ(a.stride_k_host(2), static_cast<size_t>(52));
}

// ===========================================================================
// main: Kokkos must be live for the entire gtest run, and every Kokkos-owning
// object must be destroyed before finalize (ScopeGuard handles finalize).
// ===========================================================================
//int main(int argc, char** argv)
//{
//    ::testing::InitGoogleTest(&argc, argv);   // strips gtest flags first
//    int result = 0;
//    {
//        Kokkos::ScopeGuard kokkos_guard(argc, argv);
//        result = RUN_ALL_TESTS();
//    }   // Kokkos::finalize() runs here
//    return result;
//}