/*
 * Mandelbrot GPU Lab
 * CPU renderer skeleton
 *
 * Required interface:
 *   ./mandelbrot_cpu WIDTH HEIGHT MAX_ITER OUTPUT.ppm
 *
 * Required timing output:
 *   cpu_ms,<milliseconds>
 *
 * You must implement the renderer yourself. See the lab handout appendices
 * for the Mandelbrot equations, pixel mapping, and PPM format.
 */

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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

    std::vector<int> image(static_cast<size_t>(width) * height);

    // TODO: Define the complex-plane bounds.
    // Suggested starting region:
    //   xmin = -2.0, xmax = 1.0
    //   ymin = -1.5, ymax = 1.5

    const double xmin = -2.0, xmax = 1.0;
    const double ymin = -1.5, ymax = 1.5;

    auto start = std::chrono::high_resolution_clock::now();

    // TODO: Implement the serial CPU Mandelbrot renderer.
    // Requirements:
    //   1. Iterate over every pixel.
    //   2. Map each pixel (px, py) to a complex coordinate (cx, cy).
    //   3. Apply the Mandelbrot recurrence until escape or max_iter.
    //   4. Store the iteration count in image[py * width + px].

    for (int py = 0; py < height; ++py) {
        const double cy = ymin + (ymax - ymin) * py / (height - 1);
        for (int px = 0; px < width; ++px) {
            const double cx = xmin + (xmax - xmin) * px / (width - 1);
            double x = 0.0;
            double y = 0.0;
            int iter = 0;
            while (iter < max_iter && x * x + y * y <= 4.0) {
                const double x_new = x * x - y * y + cx;
                const double y_new = 2.0 * x * y + cy;
                x = x_new;
                y = y_new;
                ++iter;
            }
            image[static_cast<size_t>(py) * width + px] = iter;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();

    double cpu_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // TODO: Write the image vector to OUTPUT.ppm using the P3 PPM format.
    // See Appendix B of the handout.

    std::ofstream out(output);
    if (!out) {
        std::cerr << "error,cannot_open_output," << output << "\n";
        return 1;
    }
    out << "P3\n" << width << " " << height << "\n255\n";
    for (int py = 0; py < height; ++py) {
        for (int px = 0; px < width; ++px) {
            const int iter = image[static_cast<size_t>(py) * width + px];
            const int shade = iter == max_iter
                ? 0 : 255 - static_cast<int>(255LL * iter / max_iter);
            out << shade << " " << shade << " " << shade << "\n";
        }
    }
    out.close();
    if (!out) {
        std::cerr << "error,cannot_write_output," << output << "\n";
        return 1;
    }


    // Required machine-readable timing line for Autolab.
    std::cout << "cpu_ms," << cpu_ms << "\n";



    std::ofstream counts(output + ".iters");
    if (!counts) {
        std::cerr << "error,cannot_open_iteration_output\n";
        return 1;
    }

    for (int py = 0; py < height; ++py) {
        for (int px = 0; px < width; ++px) {
            counts << image[static_cast<size_t>(py) * width + px] << " ";
        }
        counts << "\n";
    }

    counts.close();
    if (!counts) {
        std::cerr << "error,cannot_write_iteration_output\n";
        return 1;
    }

    return 0;
}

