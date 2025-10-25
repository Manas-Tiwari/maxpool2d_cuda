#include <corecrt_math.h>
#include <math.h>
#include <stdio.h>

#include "max_pool2d.h"
#include <cuda_runtime.h>

#include "max_pool2d_kernel.cuh"

#define BLOCK_NUM 8
#define THREADS_PER_BLOCK 32

__global__ void maxpool2d_kernel(int *out, int *in, int in_row, int in_col,
                                 int out_row, int out_col, int stride,
                                 int kernel_size) {
  int th_id = blockIdx.x * blockDim.x + threadIdx.x;

  int TOTAL_THREAD_NUM = BLOCK_NUM * THREADS_PER_BLOCK;

  int total_in_ele = in_row * in_col;
  int total_out_ele = out_row * out_col;

  int out_rows_per_thread = out_row / TOTAL_THREAD_NUM;
  int out_rem_rows = out_row % TOTAL_THREAD_NUM;

  int start_row = th_id * out_rows_per_thread;
  if (out_rem_rows > 0 && out_rem_rows > th_id) {
    out_rows_per_thread++;
    start_row += th_id;
  } else {
    start_row += out_rem_rows;
  }
  int end_row = start_row + out_rows_per_thread;

  for (int row_idx = start_row; row_idx < end_row; row_idx++) {
    int curr_row = row_idx;

    for (int col_idx = 0; col_idx < out_col; col_idx++) {
      // Find max from input matrix.

      float local_max = -1.0f / 0.0f;

      // in_window_ptr will point to starting element of kernel window, we need
      // to find max of window {kernel_size * kernel_size}.
      int *in_window_ptr = in + curr_row * in_col * stride + col_idx * stride;

      for (int in_row_offset = 0; in_row_offset < kernel_size;
           in_row_offset++) {
        int *curr_window_ptr = in_window_ptr + in_row_offset * in_col;

        for (int in_col_offset = 0; in_col_offset < kernel_size;
             in_col_offset++) {
          local_max = fmaxf(local_max, curr_window_ptr[in_col_offset]);
        }
      }

      out[curr_row * out_col + col_idx] = local_max;
    }
  }
}

extern "C" void maxpool2d_launch(int *out, int *in, int in_row, int in_col,
                                 int out_row, int out_col, int kernel_size,
                                 int stride) {

  printf("[Device]: MaxPool Kernel Launch Call Start.\n");
  maxpool2d_kernel<<<BLOCK_NUM, THREADS_PER_BLOCK>>>(
      out, in, in_row, in_col, out_row, out_col, kernel_size, stride);

  cudaDeviceSynchronize();
  printf("[Device]: MaxPool Kernel Launch Call End.\n");
}
