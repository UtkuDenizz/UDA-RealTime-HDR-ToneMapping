#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

// reinhard operator: compresses dynamic range to fit standard display limits
__global__ void hdr_reinhard_kernel(unsigned char* input, unsigned char* output, int width, int height, float exposure, float gamma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * 3;

        for (int c = 0; c < 3; c++) {
            // normalization: converting 0-255 to 0.0-1.0 float
            float color = (float)input[idx + c] / 255.0f;

            // exposure scaling
            color *= exposure;

            // tone mapping formula: l / (1 + l)
            float mapped = color / (1.0f + color);

            // gamma correction: adjusting for human eye perception
            float corrected = powf(mapped, 1.0f / gamma);

            // denormalization: mapping back to 8-bit integer
            output[idx + c] = (unsigned char)(corrected * 255.0f);
        }
    }
}

extern "C" void apply_hdr(unsigned char* d_input, unsigned char* d_output, int w, int h, float exp, float gam) {
    // defining 2d grid of 16x16 thread blocks
    dim3 threads(16, 16);
    dim3 blocks((w + threads.x - 1) / threads.x, (h + threads.y - 1) / threads.y);

    hdr_reinhard_kernel<<<blocks, threads>>>(d_input, d_output, w, h, exp, gam);
}
