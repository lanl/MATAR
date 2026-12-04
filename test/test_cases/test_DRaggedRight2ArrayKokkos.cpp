#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include <vector>
#include <numeric>

#include "matar.h"   

// testing DRaggedRight2ArrayKokkos

using namespace mtr;  

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

// Build the stride arrays on host, push them to the device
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

// Expected prefix sum of block sizes (host reference)
static std::vector<size_t> expected_start(const std::vector<size_t>& sj,
                                          const std::vector<size_t>& sk)
{
    std::vector<size_t> start(sj.size() + 1, 0);
    for (size_t i = 0; i < sj.size(); i++) {
        start[i + 1] = start[i] + sj[i] * sk[i];
    }
    return start;
}

// ---------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------
class DRaggedRight2Test : public ::testing::Test {
protected:
    std::vector<size_t> sj{2, 3, 1, 4};
    std::vector<size_t> sk{3, 2, 5, 1};   // block sizes: 6, 6, 5, 4 -> total 21

    DCArrayKokkos<size_t> in_j, in_k;

    void SetUp() override { make_strides(sj, sk, in_j, in_k); }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(DRaggedRight2Basic, DefaultConstructor)
{
    DRaggedRight2ArrayKokkos<double> a;
    EXPECT_EQ(a.size(), 0u);
    EXPECT_EQ(a.dims(0), 0u);
}

TEST_F(DRaggedRight2Test, SizeAndDims)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");

    EXPECT_EQ(a.dims(0), sj.size());
    EXPECT_EQ(a.size(), 21u);
}

TEST_F(DRaggedRight2Test, StridesHost)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");

    for (size_t i = 0; i < sj.size(); i++) {
        EXPECT_EQ(a.stride_j_host(i), sj[i]) << "row " << i;
        EXPECT_EQ(a.stride_k_host(i), sk[i]) << "row " << i;
    }
}

TEST_F(DRaggedRight2Test, StridesDevice)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");

    // Compare device-side strides against expected on the device
    DCArrayKokkos<size_t> exp_j(sj.size(), "exp_j");
    DCArrayKokkos<size_t> exp_k(sk.size(), "exp_k");
    for (size_t i = 0; i < sj.size(); i++) {
        exp_j.host(i) = sj[i];
        exp_k.host(i) = sk[i];
    }
    exp_j.update_device();
    exp_k.update_device();

    const size_t n = sj.size();
    size_t errors = 0;
    size_t local  = 0;
    FOR_REDUCE_SUM(i, 0, n, local, {
        if (a.stride_j(i) != exp_j(i)) local += 1;
        if (a.stride_k(i) != exp_k(i)) local += 1;
    }, errors);
    Kokkos::fence();

    EXPECT_EQ(errors, 0u);
}

// Each element is written with its own expected flat offset.
// If layout is correct (contiguous, no gaps, no overlap), then
// host_pointer()[n] == n for every n.
TEST_F(DRaggedRight2Test, LayoutIsContiguousAndNonOverlapping)
{
    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "a");

    // Put the expected start indices on the device
    std::vector<size_t> start = expected_start(sj, sk);
    DCArrayKokkos<size_t> d_start(start.size(), "d_start");
    for (size_t i = 0; i < start.size(); i++) d_start.host(i) = start[i];
    d_start.update_device();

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
    for (size_t n = 0; n < a.size(); n++) {
        EXPECT_EQ(p[n], n) << "flat index " << n;
    }
}

// Write with unique values per (i,j,k), read back on the device and
// count mismatches (tests operator() as both read and write).
TEST_F(DRaggedRight2Test, WriteReadRoundTripOnDevice)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    const size_t nrows = sj.size();

    FOR_ALL(i, 0, nrows, {
        for (size_t j = 0; j < a.stride_j(i); j++) {
            for (size_t k = 0; k < a.stride_k(i); k++) {
                a(i, j, k) = 1000.0 * i + 10.0 * j + k;
            }
        }
    });
    Kokkos::fence();

    size_t errors = 0;
    size_t local  = 0;
    FOR_REDUCE_SUM(i, 0, nrows, local, {
        for (size_t j = 0; j < a.stride_j(i); j++) {
            for (size_t k = 0; k < a.stride_k(i); k++) {
                if (a(i, j, k) != 1000.0 * i + 10.0 * j + k) local += 1;
            }
        }
    }, errors);
    Kokkos::fence();

    EXPECT_EQ(errors, 0u);
}

TEST_F(DRaggedRight2Test, SetValues)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    a.set_values(3.5);
    Kokkos::fence();
    a.update_host();

    const double* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) {
        EXPECT_DOUBLE_EQ(p[n], 3.5) << "flat index " << n;
    }
}

TEST_F(DRaggedRight2Test, UpdateDeviceRoundTrip)
{
    DRaggedRight2ArrayKokkos<int> a(in_j, in_k, "a");

    // Fill on host through the raw pointer, push to device, read on device
    int* hp = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) hp[n] = static_cast<int>(n) * 2;
    a.update_device();

    const int* dp = a.device_pointer();
    const size_t len = a.size();
    size_t errors = 0, local = 0;
    FOR_REDUCE_SUM(n, 0, len, local, {
        if (dp[n] != static_cast<int>(n) * 2) local += 1;
    }, errors);
    Kokkos::fence();

    EXPECT_EQ(errors, 0u);
}

TEST(DRaggedRight2Edge, ZeroSizedRows)
{
    // Rows 1 and 3 have zero-size blocks
    std::vector<size_t> sj{2, 0, 3, 4};
    std::vector<size_t> sk{2, 5, 2, 0};   // 4, 0, 6, 0 -> total 10

    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "zero_rows");
    EXPECT_EQ(a.size(), 10u);
    EXPECT_EQ(a.dims(0), 4u);

    std::vector<size_t> start = expected_start(sj, sk);
    DCArrayKokkos<size_t> d_start(start.size(), "d_start");
    for (size_t i = 0; i < start.size(); i++) d_start.host(i) = start[i];
    d_start.update_device();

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
    for (size_t n = 0; n < a.size(); n++) EXPECT_EQ(p[n], n);
}

TEST(DRaggedRight2Edge, SingleRow)
{
    std::vector<size_t> sj{4}, sk{5};
    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<float> a(in_j, in_k, "single");
    EXPECT_EQ(a.dims(0), 1u);
    EXPECT_EQ(a.size(), 20u);
}

TEST(DRaggedRight2Edge, UniformMatchesRegularArray)
{
    // All rows same shape -> should behave like a regular 3D C-array
    const size_t N = 5, J = 3, K = 4;
    std::vector<size_t> sj(N, J), sk(N, K);
    DCArrayKokkos<size_t> in_j, in_k;
    make_strides(sj, sk, in_j, in_k);

    DRaggedRight2ArrayKokkos<size_t> a(in_j, in_k, "uniform");
    EXPECT_EQ(a.size(), N * J * K);

    FOR_ALL(i, 0, N, {
        for (size_t j = 0; j < J; j++)
            for (size_t k = 0; k < K; k++)
                a(i, j, k) = k + K * (j + J * i);   // C-order flat index
    });
    Kokkos::fence();
    a.update_host();

    const size_t* p = a.host_pointer();
    for (size_t n = 0; n < a.size(); n++) EXPECT_EQ(p[n], n);
}

TEST_F(DRaggedRight2Test, ShallowCopySharesData)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "a");
    a.set_values(0.0);
    Kokkos::fence();

    DRaggedRight2ArrayKokkos<double> b = a;   // copy / assignment

    EXPECT_EQ(b.size(), a.size());
    EXPECT_EQ(b.dims(0), a.dims(0));
    EXPECT_EQ(b.device_pointer(), a.device_pointer());
    EXPECT_EQ(b.host_pointer(),   a.host_pointer());

    // Write through b, observe through a
    FOR_ALL(i, 0, 1, {
        b(0, 0, 0) = 42.0;
    });
    Kokkos::fence();
    a.update_host();
    EXPECT_DOUBLE_EQ(a.host_pointer()[0], 42.0);
}

TEST_F(DRaggedRight2Test, GetName)
{
    DRaggedRight2ArrayKokkos<double> a(in_j, in_k, "my_ragged_array");
    EXPECT_NE(a.get_name().find("my_ragged_array"), std::string::npos);
}

// ---------------------------------------------------------------------------
// main: Kokkos must be initialized before and finalized after all tests
// ---------------------------------------------------------------------------
//int main(int argc, char** argv)
//{
//    Kokkos::initialize(argc, argv);
//    ::testing::InitGoogleTest(&argc, argv);
//    int result = RUN_ALL_TESTS();
//    Kokkos::finalize();
//    return result;
//}