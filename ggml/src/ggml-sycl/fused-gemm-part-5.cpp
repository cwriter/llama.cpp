// One device image group of the grouped joint_matrix GEMM: the formats with fg_part_of() == 5.
// See fg_grouped_jm_launch in fused-gemm.cpp.
#define GGML_SYCL_FG_PART 5
#include "fused-gemm.cpp"
