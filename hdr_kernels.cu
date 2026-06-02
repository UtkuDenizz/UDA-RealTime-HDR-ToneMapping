#include <cuda_runtime.h>
#include <device_launch_parameters.h>

// Simple Global Tone Mapping Kernel
__global__ void hdr_reinhard_kernel(unsigned char* input, unsigned char* output, int width, int height, float exposure, float gamma) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = (y * width + x) * 3;

        for (int c = 0; c < 3; c++) {
            // 1. Normalize RGB to [0, 1]
            float color = input[idx + c] / 255.0f;

            // 2. Apply Exposure
            color *= exposure;

            // 3. Reinhard Tone Mapping Formula: color / (1 + color)
            float mapped = color / (1.0f + color);

            // 4. Gamma Correction (Simplified)
            float corrected = powf(mapped, 1.0f / gamma);

            // 5. Back to [0, 255]
            output[idx + c] = (unsigned char)(corrected * 255.0f);
        }
    }
}

// Wrapper for C++ call
extern "C" void apply_hdr(unsigned char* d_input, unsigned char* d_output, int w, int h, float exp, float gam) {
    // Standard 16x16 block size (typical student choice)
    dim3 threads(16, 16);
    dim3 blocks((w + threads.x - 1) / threads.x, (h + threads.y - 1) / threads.y);

    hdr_reinhard_kernel<<<blocks, threads>>>(d_input, d_output, w, h, exp, gam);
}
