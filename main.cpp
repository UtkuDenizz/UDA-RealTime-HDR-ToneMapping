#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>
#include "filter_utils.h"

extern "C" void apply_hdr(unsigned char* d_input, unsigned char* d_output, int w, int h, float exp, float gam);

int main() {
    int width = 1280;
    int height = 720;

    // gpu memory allocation: preparing buffers for image processing
    size_t img_size = width * height * 3;
    unsigned char *d_in, *d_out;
    cudaMalloc(&d_in, img_size);
    cudaMalloc(&d_out, img_size);

    cv::Mat frame(height, width, CV_8UC3);
    cv::Mat result_frame(height, width, CV_8UC3);

    int x_pos = 0;
    while (true) {
        // synthetic mode: generate artificial frames if no camera is available
        frame.setTo(cv::Scalar(40, 40, 40)); 
        cv::rectangle(frame, cv::Rect(x_pos % (width - 200), height / 4, 200, 200), cv::Scalar(0, 255, 0), -1);
        cv::putText(frame, "hdr test", cv::Point(50, 100), cv::FONT_HERSHEY_SIMPLEX, 2, cv::Scalar(255, 255, 255), 3);
        x_pos += 10;

        // data transfer: host to device (cpu to gpu)
        cudaMemcpy(d_in, frame.data, img_size, cudaMemcpyHostToDevice);
        
        // kernel execution: applying reinhard tone mapping with exposure and gamma
        apply_hdr(d_in, d_out, width, height, 1.2f, 2.2f);
        
        // synchronization: ensuring gpu is finished before copying back
        cudaDeviceSynchronize();
        cudaMemcpy(result_frame.data, d_out, img_size, cudaMemcpyDeviceToHost);

        // visualization using opencv
        cv::imshow("cuda hdr output", result_frame);

        if (cv::waitKey(1) == 'q') break;
    }

    // memory cleanup: releasing gpu resources
    cudaFree(d_in);
    cudaFree(d_out);
    cv::destroyAllWindows();
    return 0;
}
