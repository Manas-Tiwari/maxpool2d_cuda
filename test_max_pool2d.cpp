#define CATCH_CONFIG_MAIN
#include "catch.hpp"
#include "max_pool2d.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#define DIFF_ERROR 1e-8

// CUDA error checking macro
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = call;                                                    \
    if (err != cudaSuccess) {                                                  \
      printf("CUDA error at %s:%d - %s\n", __FILE__, __LINE__,                 \
             cudaGetErrorString(err));                                         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

template <typename T = int> void init(T *arr, int size) {
  for (int i = 0; i < size; i++) {
    arr[i] = static_cast<float>(i + 1);
  }
}

void print(int *arr, int size) {
  for (int i = 0; i < size; i++) {
    printf("%d ", arr[i]);
  }
  printf("\n");
}

void print(int *arr, int row, int col) {
  for (int i = 0; i < row; i++) {
    print(arr + i * col, col);
  }
}

template <typename T = float> struct Tensor {
  std::vector<T> data;
  std::vector<int> dims;

  friend bool operator==(Tensor const &obj1, Tensor const &obj2) {
    for (int64_t i = 0; i < obj1.data.size(); i++) {
      // if (std::isnan(obj2.data[i]) && std::isnan(obj1.data[i])) {
      //   continue;
      // }
      if (obj2.data[i] != obj1.data[i]) {
        std::cout << "Error at Index " << i << "\nFirst : " << obj1.data[i]
                  << " Second: " << obj2.data[i] << "\n";
        return false;
      }
    }
    return true;
  }

  friend std::ostream &operator<<(std::ostream &os, Tensor const &tensor) {
    os << "Tensor(";
    os << "data: [";
    for (size_t i = 0; i < 20 && i < tensor.data.size(); ++i) {
      os << tensor.data[i] << ",  ";
      // if ((i + 1) != tensor.data.size() && (i + 1) % tensor.dims.back() == 0)
      // {
      //   os << "\n";
      // }
    }
    os << "], dims: [";
    for (const auto &dim : tensor.dims) {
      os << dim << ", ";
    }
    os << "])\n";
    return os;
  }
};

// Tensor tensor_init(const std::vector<int> &dims) {
//   std::mt19937 gen(42);
//   std::uniform_real_distribution<float> dis(0.0f, 255.0f);
//   int total_ele =
//       std::accumulate(dims.begin(), dims.end(), 1, std::multiplies<>{});
//   auto out = Tensor{std::vector<float>(total_ele), dims};
//   for (int i = 0; i < total_ele; i++) {
//     out.data[i] = dis(gen);
//   }
//
//   return out;
// }

auto calc_out_dims(const std::vector<int> &dims,
                   const std::vector<int> &strides, int kernel) {
  auto row = dims[0];
  auto col = dims[1];
  auto row_stride = strides[0];
  auto col_stride = strides[1];

  int out_row = std::floor((row - (kernel - 1) - 1) / row_stride + 1);
  int out_col = std::floor((col - (kernel - 1) - 1) / col_stride + 1);

  return std::make_pair(out_row, out_col);
}

// TODO:
// 1. Add support for batch size.
// 2. Add support for padding.
// 3. Add support for dilation.
template <typename T = float>
auto main_t(const Tensor<T> &in, const std::vector<int> &strides, int kernel) {
  auto [out_row, out_col] = calc_out_dims(in.dims, strides, kernel);

  int total_in_ele = in.data.size();
  int total_out_ele = out_row * out_col;

  size_t in_size = total_in_ele * sizeof(T);
  size_t out_size = total_out_ele * sizeof(T);

  auto out_tensor =
      Tensor<T>{std::vector<T>(out_row * out_col), {out_row, out_col}};

  int *d_in, *d_out;

  cudaMalloc((void **)(&d_in), in_size);
  cudaMalloc((void **)(&d_out), out_size);

  cudaMemcpy((void *)(d_in), (void *)in.data.data(), in_size,
             cudaMemcpyHostToDevice);

  maxpool2d_launch(d_out, d_in, in.dims[0], in.dims[1], out_row, out_col,
                   strides[0], kernel);

  cudaMemcpy((void *)out_tensor.data.data(), (void *)d_out, out_size,
             cudaMemcpyDeviceToHost);

  cudaFree(d_in);
  cudaFree(d_out);

  return out_tensor;
}

template <typename T = float>
auto maxpool2d_cpu(const Tensor<T> &in, const std::vector<int> &strides,
                   int kernel) {
  INFO("Maxpool2d currently support 2D input.")
  REQUIRE(in.dims.size() == 2);

  INFO("Strides len should match input tensor rank.")
  REQUIRE(strides.size() == 2);

  auto row = in.dims[0];
  auto col = in.dims[1];
  auto row_stride = strides[0];
  auto col_stride = strides[1];

  auto [out_row, out_col] = calc_out_dims(in.dims, strides, kernel);

  auto out_tensor =
      Tensor<T>{std::vector<T>(out_row * out_col), {out_row, out_col}};

  for (int r = 0; r < out_row; r++) {
    auto curr_row_offset = r * out_col;
    for (int c = 0; c < out_col; c++) {
      auto kernel_row_start_idx = r * row_stride;
      auto kernel_col_start_idx = c * col_stride;

      auto g_max = std::numeric_limits<T>::lowest();
      // Start from above row and col index in input tensor and find max of
      // values of dims {kernel x kernel}.
      for (int in_row_offset = 0; in_row_offset < kernel; in_row_offset++) {
        auto in_offset =
            (kernel_row_start_idx + in_row_offset) * col + kernel_col_start_idx;
        auto in_start_ptr = in.data.cbegin() + in_offset;
        auto l_max = *std::max_element(in_start_ptr, in_start_ptr + kernel);
        g_max = std::max(l_max, g_max);
      }

      out_tensor.data[r * out_col + c] = g_max;
    }
  }

  return out_tensor;
}

TEST_CASE("Basic test", "[basic]") {
  auto in_tensor = Tensor<int>{std::vector<int>(25), {5, 5}};
  auto strides = std::vector<int>{2, 2};
  auto kernel = 3;
  init<int>(in_tensor.data.data(), in_tensor.data.size());
  auto out_cpu = maxpool2d_cpu(in_tensor, strides, kernel);
  auto out_gpu = main_t(in_tensor, strides, kernel);
  REQUIRE(out_cpu.data == out_gpu.data);
}

TEST_CASE("Large test1", "[basic]") {
  auto in_tensor = Tensor<int>{std::vector<int>(1024 * 1024), {1024, 1024}};
  auto strides = std::vector<int>{2, 2};
  auto kernel = 32;
  init<int>(in_tensor.data.data(), in_tensor.data.size());
  auto out_cpu = maxpool2d_cpu<int>(in_tensor, strides, kernel);
  auto out_gpu = main_t<int>(in_tensor, strides, kernel);
  REQUIRE(out_cpu.data == out_gpu.data);
}

TEST_CASE("Large test2", "[basic]") {
  auto in_tensor = Tensor<int>{std::vector<int>(1024 * 1024 * 4), {2048, 2048}};
  auto strides = std::vector<int>{1, 1};
  auto kernel = 64;
  init<int>(in_tensor.data.data(), in_tensor.data.size());
  auto out_cpu = maxpool2d_cpu<int>(in_tensor, strides, kernel);
  auto out_gpu = main_t<int>(in_tensor, strides, kernel);
  REQUIRE(out_cpu.data == out_gpu.data);
}

// TEST_CASE("Large test 1GB", "[advance]") {
//   auto side = 1024 * 32;
//   auto in_tensor = Tensor<int>{std::vector<int>(side * side), {side, side}};
//   auto strides = std::vector<int>{8, 8};
//   auto kernel = 32;
//   init<int>(in_tensor.data.data(), in_tensor.data.size());
//   auto out_cpu = maxpool2d_cpu<int>(in_tensor, strides, kernel);
//   auto out_gpu = main_t<int>(in_tensor, strides, kernel);
//   bool verify_res = out_cpu == out_gpu;
//   REQUIRE(verify_res);
// }

// TEST_CASE("Large test", "[advance]") {
//   auto side = 1024 * 32;
//   auto in_tensor = Tensor<int>{std::vector<int>(side * side), {side, side}};
//   auto strides = std::vector<int>{128, 128};
//   auto kernel = 128;
//   init<int>(in_tensor.data.data(), in_tensor.data.size());
//   auto out_cpu = maxpool2d_cpu<int>(in_tensor, strides, kernel);
//   auto out_gpu = main_t<int>(in_tensor, strides, kernel);
//   bool verify_res = out_cpu == out_gpu;
//   REQUIRE(verify_res);
// }
