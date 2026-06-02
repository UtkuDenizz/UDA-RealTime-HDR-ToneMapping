# CUDA Real-Time HDR Tone Mapping

This repository contains a high-performance **CUDA-accelerated HDR (High Dynamic Range) Tone Mapping** pipeline. The project is designed to process standard video streams or synthetic data in real-time, applying the Reinhard algorithm to enhance image details by compressing dynamic range.

## 🚀 Features
* **GPU Accelerated:** Leverages parallel CUDA kernels for real-time pixel-wise processing.
* **Reinhard Operator:** Implements the global tone mapping formula: $L / (1 + L)$.
* **Automatic Synthetic Mode:** If no webcam is detected, the system generates a dynamic 2D test pattern to verify kernel logic and performance.
* **Gamma Correction:** Integrated gamma adjustment (standard 2.2) for optimized human eye perception.

## 🛠 Technical Workflow
The application follows a structured GPU processing pipeline:
1.  **Data Transfer:** Raw image data is moved from CPU (Host) to GPU (Device) VRAM using `cudaMemcpy`.
2.  **Parallel Execution:** A 2D grid of $16 \times 16$ thread blocks processes each pixel independently.
3.  **Tone Mapping:** Pixels are normalized to $[0.0, 1.0]$, scaled by exposure, and compressed via the Reinhard operator.
4.  **Retrieval:** Processed frames are retrieved back to the Host and displayed using OpenCV.

## 📊 Performance Benchmark
*Measurements based on 1280x720 (720p) resolution.*

| Processing Unit | Method | Avg. Execution Time |
| :--- | :--- | :--- |
| **CPU** | Sequential C++ Loop | ~240.0 ms |
| **GPU (CUDA)** | Parallel Reinhard Kernel | **~1.73 ms** |

## 💻 Setup & Compilation

### Environment
* **CUDA Toolkit:** 12.x or higher
* **OpenCV:** 4.11.0 (Paths configured for `C:\Tools\OpenCV\opencv\opencv`)
* **Compiler:** `nvcc` via Developer Command Prompt for VS 2022

### Build Command
Run this command in the project directory:
```bash
nvcc main.cpp hdr_kernels.cu -o hdr_webcam -I"C:\Tools\OpenCV\opencv\opencv\build\include" -L"C:\Tools\OpenCV\opencv\opencv\build\x64\vc16\lib" -lopencv_world4110
hdr_webcam
