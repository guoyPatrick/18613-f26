/*
 * Mandelbrot GPU Lab
 * CUDA renderer skeleton
 *
 * Required interface:
 *   ./mandelbrot_gpu WIDTH HEIGHT MAX_ITER OUTPUT.ppm
 *
 * Required timing output:
 *   kernel_ms,<milliseconds>
 *   copy_ms,<milliseconds>
 *   total_ms,<milliseconds>
 *
 * You must implement the renderer yourself. See the lab handout appendices
 * for CUDA indexing, memory APIs, CUDA events, and debugging tips.
 */

#include <cuda_runtime.h>

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

__global__
void mandelbrot_kernel(int* image, int width, int height, int max_iter) {
    // TODO: Compute px and py from blockIdx, blockDim, and threadIdx.
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;


    // TODO: Return immediately if px or py is outside the image bounds.
    if (px >= width || py >= height) {
        return;
    }



    // TODO: Map pixel coordinate to complex-plane coordinate.
    const double cx = -2.0 + 3.0 * px / (width - 1);
    const double cy = -1.5 + 3.0 * py / (height - 1);
    double x = 0.0;
    double y = 0.0;
    int iter = 0;


    // TODO: Compute Mandelbrot iteration count.

    while (iter < max_iter && x * x + y * y <= 4.0) {
        double x_new = x * x - y * y + cx;
        double y_new = 2.0 * x * y + cy;
        x = x_new;
        y = y_new;
        ++iter;
    }

    // TODO: Store iteration count in image[py * width + px].
    image[static_cast<size_t>(py) * width + px] = iter;
    (void)image;
    (void)width;
    (void)height;
    (void)max_iter;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage," << argv[0]
                  << " WIDTH HEIGHT MAX_ITER OUTPUT.ppm\n";
        return 1;
    }

    int width = std::atoi(argv[1]);
    int height = std::atoi(argv[2]);
    int max_iter = std::atoi(argv[3]);
    std::string output = argv[4];

    if (width <= 1 || height <= 1 || max_iter <= 0) {
        std::cerr << "error,invalid_arguments\n";
        return 1;
    }

    size_t count = static_cast<size_t>(width) * height;
    size_t bytes = count * sizeof(int);

    std::vector<int> image(count);
    int* d_image = nullptr;

    auto total_start = std::chrono::high_resolution_clock::now();

    // TODO: Allocate device memory with cudaMalloc.
    auto check_cuda = [](cudaError_t err) {
        if (err != cudaSuccess) {
            std::cerr << "cuda_error," << cudaGetErrorString(err) << "\n";
            std::exit(1);
        }
    };
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_image), bytes));


    // TODO: Configure block and grid dimensions.
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x,
              (height + block.y - 1) / block.y);
    // Suggested starting point:
    //   dim3 block(16, 16);
    //   dim3 grid((width + block.x - 1) / block.x,
    //             (height + block.y - 1) / block.y);

    // TODO: Use CUDA events to time only the kernel execution.
    std::cerr << "block=" << block.x << "x" << block.y << "\n";
    cudaEvent_t start, stop;
    check_cuda(cudaEventCreate(&start));
    check_cuda(cudaEventCreate(&stop));
    check_cuda(cudaEventRecord(start));

    // TODO: Launch mandelbrot_kernel<<<grid, block>>>(...).
    mandelbrot_kernel<<<grid, block>>>(d_image, width, height, max_iter);

    // TODO: Check for kernel launch errors and synchronize as needed.
    check_cuda(cudaGetLastError());
    check_cuda(cudaEventRecord(stop));
    check_cuda(cudaEventSynchronize(stop));

    float kernel_ms = 0.0f;

    auto copy_start = std::chrono::high_resolution_clock::now();

    // TODO: Copy image data from device to host using cudaMemcpy.
    check_cuda(cudaMemcpy(image.data(), d_image, bytes,
                          cudaMemcpyDeviceToHost));

    auto copy_end = std::chrono::high_resolution_clock::now();

    // TODO: Free device memory and destroy CUDA events.
    check_cuda(cudaEventElapsedTime(&kernel_ms, start, stop));
    check_cuda(cudaFree(d_image));
    check_cuda(cudaEventDestroy(start));
    check_cuda(cudaEventDestroy(stop));

    auto total_end = std::chrono::high_resolution_clock::now();

    double copy_ms = std::chrono::duration<double, std::milli>(copy_end - copy_start).count();
    double total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();

    // TODO: Write the image vector to OUTPUT.ppm using the P3 PPM format.
     std::ofstream out(output);
    if (!out) {
        std::cerr << "error,cannot_open_output," << output << "\n";
        return 1;
    }
    out << "P3\n" << width << " " << height << "\n255\n";
    for (int iter : image) {
        int shade = iter == max_iter
            ? 0 : 255 - static_cast<int>(255LL * iter / max_iter);
        out << shade << " " << shade << " " << shade << "\n";
    }
    out.close();
    if (!out) {
        std::cerr << "error,cannot_write_output," << output << "\n";
        return 1;
    }
    // See Appendix B of the handout.
    (void)output;
    (void)image;
    (void)bytes;
    (void)d_image;

    // Required machine-readable timing lines for Autolab.
    std::cout << "kernel_ms," << kernel_ms << "\n";
    std::cout << "copy_ms," << copy_ms << "\n";
    std::cout << "total_ms," << total_ms << "\n";

    return 0;
}

