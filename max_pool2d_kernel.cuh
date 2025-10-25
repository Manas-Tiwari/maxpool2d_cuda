#pragma once

__global__ void maxpool2d_kernel(int *out, int *in, int in_row, int in_col,
                                 int out_row, int out_col, int kernel_size,
                                 int stride);