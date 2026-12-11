/**********************************************************************************************
 � 2020. Triad National Security, LLC. All rights reserved.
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
#include <Kokkos_Core.hpp>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

#include "matar.h"   // <-- your header providing DCArrayKokkos, FOR_ALL, FOR_REDUCE_SUM, ...


using namespace mtr; 

// ---------------------------------------------------------------------------
// Minimal test harness
// ---------------------------------------------------------------------------
static int g_checks_run     = 0;
static int g_checks_failed  = 0;   // failures in the current test
static int g_tests_failed   = 0;
static int g_tests_run      = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        ++g_checks_run;                                                      \
        if (!(cond)) {                                                       \
            ++g_checks_failed;                                               \
            std::printf("    [FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);\
        }                                                                    \
    } while (0)

#define CHECK_EQ(a, b)                                                       \
    do {                                                                     \
        ++g_checks_run;                                                      \
        auto _va = (a);                                                      \
        auto _vb = (b);                                                      \
        if (!(_va == _vb)) {                                                 \
            ++g_checks_failed;                                               \
            std::printf("    [FAIL] %s:%d: %s == %s  (got %.17g vs %.17g)\n",\
                        __FILE__, __LINE__, #a, #b,                          \
                        (double)_va, (double)_vb);                           \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                \
    do {                                                                     \
        ++g_checks_run;                                                      \
        double _va = (a), _vb = (b);                                         \
        if (std::fabs(_va - _vb) > (tol)) {                                  \
            ++g_checks_failed;                                               \
            std::printf("    [FAIL] %s:%d: %s ~= %s  (got %.17g vs %.17g)\n",\
                        __FILE__, __LINE__, #a, #b, _va, _vb);               \
        }                                                                    \
    } while (0)

#define RUN_TEST(fn)                                                         \
    do {                                                                     \
        g_checks_failed = 0;                                                 \
        ++g_tests_run;                                                       \
        std::printf("[ RUN  ] %s\n", #fn);                                   \
        fn();                                                                \
        if (g_checks_failed == 0) {                                          \
            std::printf("[  OK  ] %s\n", #fn);                               \
        } else {                                                             \
            ++g_tests_failed;                                                \
            std::printf("[ FAIL ] %s (%d failed checks)\n",                  \
                        #fn, g_checks_failed);                               \
        }                                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static void make_strides(const std::vector<size_t>& sj,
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
static std::vector<size_t> expected_start(const std::vector<size_t>& sj,
                                          const std::vector<size_t>& sk)
{
    std::vector<size_t> start(sj.size() + 1, 0);
    for (size_t i = 0; i < sj.size(); i++) {
        start[i + 1] = start[i] + sj[i] * sk[i];
    }
    return start;
}

static DCArrayKokkos<size_t> make_device_vec(const std::vector<size_t>& v,
                                             const char* name)
{
    DCArrayKokkos<size_t> d(v.size(), name);
    for (size_t i = 0; i < v.size(); i++) d.host(i) = v[i];
    d.update_device();
    return d;
}

// "Fixture" data shared by several tests: block sizes 6, 6, 5, 4 -> total 21
struct Fixture {
    std::vector<size_t> sj{2, 3, 1, 4};
    std::vector<size_t> sk{3, 2, 5, 1};
    DCArrayKokkos<size_t> in_j, in_k;
    Fixture() { make_strides(sj, sk, in_j, in_k); }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_default_constructor()
{
    DRaggedRight2ArrayKokkos<double> a;
    CHECK_EQ(a.size(), (size_t)0);
    CHECK_EQ(a.dims(0), (size_t)0);
}

void test_size_and_dims()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<double> a(f.in_j, f.in_k, "a");
    CHECK_EQ(a.dims(0), f.sj.size());
    CHECK_EQ(a.size(), (size_t)21);
}

void test_strides_host()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<double> a(f.in_j, f.in_k, "a");
    for (size_t i = 0; i < f.sj.size(); i++) {
        CHECK_EQ(a.stride_j_host(i), f.sj[i]);
        CHECK_EQ(a.stride_k_host(i), f.sk[i]);
    }
}

void test_strides_device()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<double> a(f.in_j, f.in_k, "a");

    DCArrayKokkos<size_t> exp_j = make_device_vec(f.sj, "exp_j");
    DCArrayKokkos<size_t> exp_k = make_device_vec(f.sk, "exp_k");

    const size_t n = f.sj.size();
    size_t errors = 0, local = 0;
    FOR_REDUCE_SUM(i, 0, n, local, {
        if (a.stride_j(i) != exp_j(i)) local += 1;
        if (a.stride_k(i) != exp_k(i)) local += 1;
    }, errors);
    Kokkos::fence();

    CHECK_EQ(errors, (size_t)0);
}

// Each element stores its own expected flat offset. If the layout is correct
// (contiguous, no gaps, no overlap), then host_pointer()[n] == n for all n.
void test_layout_contiguous_nonoverlapping()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<size_t> a(f.in_j, f.in_k, "a");

    DCArrayKokkos<size_t> d_start = make_device_vec(expected_start(f.sj, f.sk), "d_start");
    const size_t nrows = f.sj.size();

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
    a.update_host();

    const size_t* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) {
        CHECK_EQ(p[n], n);
    }
}

void test_write_read_roundtrip_device()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<double> a(f.in_j, f.in_k, "a");
    const size_t nrows = f.sj.size();

    FOR_ALL(i, 0, nrows, {
        for (size_t j = 0; j < a.stride_j(i); j++) {
            for (size_t k = 0; k < a.stride_k(i); k++) {
                a(i, j, k) = 1000.0 * i + 10.0 * j + k;
            }
        }
    });
    Kokkos::fence();

    size_t errors = 0, local = 0;
    FOR_REDUCE_SUM(i, 0, nrows, local, {
        for (size_t j = 0; j < a.stride_j(i); j++) {
            for (size_t k = 0; k < a.stride_k(i); k++) {
                if (a(i, j, k) != 1000.0 * i + 10.0 * j + k) local += 1;
            }
        }
    }, errors);
    Kokkos::fence();

    CHECK_EQ(errors, (size_t)0);
}

void test_set_values()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<double> a(f.in_j, f.in_k, "a");
    a.set_values(3.5);
    Kokkos::fence();
    a.update_host();

    const double* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) {
        CHECK_NEAR(p[n], 3.5, 1e-15);
    }
}

void test_update_device_roundtrip()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<int> a(f.in_j, f.in_k, "a");

    int* hp = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) hp[n] = static_cast<int>(n) * 2;
    a.update_device();

    int* dp = a.device_pointer();
    const size_t len = a.size();
    size_t errors = 0, local = 0;
    FOR_REDUCE_SUM(n, 0, len, local, {
        if (dp[n] != static_cast<int>(n) * 2) local += 1;
    }, errors);
    Kokkos::fence();

    CHECK_EQ(errors, (size_t)0);
}

void test_zero_sized_rows()
{
    // Rows 1 and 3 have zero-size blocks
    std::vector<size_t> sj{2, 0, 3, 4};
    std::vector<size_t> sk{2, 5, 2, 0};   // 4, 0, 6, 0 -> total 10

    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "zero_rows");
    CHECK_EQ(a.size(), (size_t)10);
    CHECK_EQ(a.dims(0), (size_t)4);

    DCArrayKokkos<size_t> d_start = make_device_vec(expected_start(sj, sk), "d_start");

    const size_t nrows = sj.size();
    FOR_ALL(i, 0, nrows, {
        const size_t K = a.stride_k(i);
        for (size_t j = 0; j < a.stride_j(i); j++) {
            for (size_t k = 0; k < K; k++) {
                a(i, j, k) = d_start(i) + j * K + k;
            }
        }
    });
    Kokkos::fence();
    a.update_host();

    const size_t* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) CHECK_EQ(p[n], n);
}

void test_single_row()
{
    std::vector<size_t> sj{4}, sk{5};
    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<float> a(in_j, in_k, "single");
    CHECK_EQ(a.dims(0), (size_t)1);
    CHECK_EQ(a.size(), (size_t)20);
}

void test_uniform_matches_regular_array()
{
    const size_t N = 5, J = 3, K = 4;
    std::vector<size_t> sj(N, J), sk(N, K);
    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "uniform");
    CHECK_EQ(a.size(), N * J * K);

    FOR_ALL(i, 0, N, {
        for (size_t j = 0; j < J; j++)
            for (size_t k = 0; k < K; k++)
                a(i, j, k) = k + K * (j + J * i);   // C-order flat index
    });
    Kokkos::fence();
    a.update_host();

    const size_t* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) CHECK_EQ(p[n], n);
}

void test_shallow_copy_shares_data()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<double> a(f.in_j, f.in_k, "a");
    a.set_values(0.0);
    Kokkos::fence();

    DRaggedRight2ArrayKokkos<double> b = a;

    CHECK_EQ(b.size(), a.size());
    CHECK_EQ(b.dims(0), a.dims(0));
    CHECK(b.device_pointer() == a.device_pointer());
    CHECK(b.host_pointer()   == a.host_pointer());

    // Write through b, observe through a
    FOR_ALL(i, 0, 1, {
        b(0, 0, 0) = 42.0;
    });
    Kokkos::fence();
    a.update_host();
    CHECK_NEAR(a.host_pointer()[0], 42.0, 1e-15);
}

void test_get_name()
{
    Fixture f;
    DRaggedRight2ArrayKokkos<double> a(f.in_j, f.in_k, "my_ragged_array");
    CHECK(a.get_name().find("my_ragged_array") != std::string::npos);
}

void test_user_block_sizes()
{
    // ----------------
    // block 0 = 10x30
    // block 1 = 5x4
    // block 2 = 2000x52
    // 
    // so 
    // i = [0:2]
    // j = 10, 5, 2000
    // k = 30, 4, 52
    //
    //  block     jxk     elem     start_index_
    // -------------------------------------------
    //  0        10x30     300      0
    //  1        5x4       20       300  
    //  2        2000x54   104,000  320  
    //  end                104,320  104,320

    std::vector<size_t> sj{10, 5, 2000};
    std::vector<size_t> sk{30, 4, 52};

    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "user_blocks");
    CHECK_EQ(a.dims(0), (size_t)3);
    CHECK_EQ(a.size(), (size_t)104320);

    DCArrayKokkos<size_t> d_start = make_device_vec(expected_start(sj, sk), "d_start");

    // Write each element's expected flat offset
    const size_t nrows = sj.size();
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
    a.update_host();

    const size_t* p = a.host_pointer();
    size_t bad = 0;
    for (size_t n = 0; n < a.size(); n++) if (p[n] != n) bad++;
    CHECK_EQ(bad, (size_t)0);

    // Spot-check the block boundaries
    CHECK_EQ(p[299],    (size_t)299);      // last of block 0
    CHECK_EQ(p[300],    (size_t)300);      // first of block 1
    CHECK_EQ(p[319],    (size_t)319);      // last of block 1
    CHECK_EQ(p[320],    (size_t)320);      // first of block 2
    CHECK_EQ(p[104319], (size_t)104319);   // last of block 2

    // Strides per block
    CHECK_EQ(a.stride_j_host(2), (size_t)2000);
    CHECK_EQ(a.stride_k_host(2), (size_t)52);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char** argv)
{
    Kokkos::initialize(argc, argv);
    {
        RUN_TEST(test_default_constructor);
        RUN_TEST(test_size_and_dims);
        RUN_TEST(test_strides_host);
        RUN_TEST(test_strides_device);
        RUN_TEST(test_layout_contiguous_nonoverlapping);
        RUN_TEST(test_write_read_roundtrip_device);
        RUN_TEST(test_set_values);
        RUN_TEST(test_update_device_roundtrip);
        RUN_TEST(test_zero_sized_rows);
        RUN_TEST(test_single_row);
        RUN_TEST(test_uniform_matches_regular_array);
        RUN_TEST(test_shallow_copy_shares_data);
        RUN_TEST(test_get_name);
        RUN_TEST(test_user_block_sizes);

        std::printf("\n==== %d tests run, %d failed (%d total checks) ====\n",
                    g_tests_run, g_tests_failed, g_checks_run);
    }
    Kokkos::finalize();
    return (g_tests_failed == 0) ? 0 : 1;
}