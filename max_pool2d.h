#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void maxpool2d_launch(int *out, int *in, int in_row, int in_col, int out_row,
                      int out_col, int kernel_size, int stride);

#ifdef __cplusplus
}
#endif