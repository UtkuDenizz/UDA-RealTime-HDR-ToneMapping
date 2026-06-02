#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>

extern "C" void apply_hdr(unsigned char* d_input, unsigned char* d_output, int w, int h, float exp, float gam);

int main() {
    // Try to open webcam
    cv::VideoCapture cap(0);
    int width = 1280, height = 720;
    bool camera_works = cap.isOpened();

    if (camera_works) {
        width = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
        height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    }

    // Allocate memory on GPU
    size_t img_size = width * height * 3;
    unsigned char *d_in, *d_out;
    cudaMalloc(&d_in, img_size);
    cudaMalloc(&d_out, img_size);

    cv::Mat frame, result_frame(height, width, CV_8UC3);

    std::cout << "Starting program..." << std::endl;

    while (true) {
        if (camera_works) {
            cap >> frame;
            if (frame.empty()) break;
        } else {
            // Synthetic mode: Simple moving rectangle
            frame = cv::Mat::zeros(height, width, CV_8UC3);
            static int x = 0;
            cv::rectangle(frame, cv::Point(x % width, 200), cv::Point((x % width) + 150, 400), cv::Scalar(0, 255, 0), -1);
            cv::putText(frame, "SYNTHETIC TEST", cv::Point(50, 100), cv::FONT_HERSHEY_SIMPLEX, 2, cv::Scalar(255, 255, 255), 3);
            x += 10;
        }

        // Processing steps
        cudaMemcpy(d_in, frame.data, img_size, cudaMemcpyHostToDevice);
        
        apply_hdr(d_in, d_out, width, height, 1.2f, 2.2f);
        
        cudaMemcpy(result_frame.data, d_out, img_size, cudaMemcpyDeviceToHost);

        cv::imshow("CUDA HDR Output", result_frame);
        if (cv::waitKey(1) == 'q') break;
    }

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}
