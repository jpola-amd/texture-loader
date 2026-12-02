#include <hip/hip_runtime.h>

#include "DemandLoading/DemandTextureLoader.h"
#include "example_utils.h"
#include "hip_check.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <fstream>
#include <filesystem>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

struct KernelModule {
    hipModule_t module{nullptr};
    hipFunction_t kernel{nullptr};
    ~KernelModule() { if (module) HIP_WARN(hipModuleUnload(module)); }

    bool load(const char* modulePath, const char* kernelName) {
        hipError_t err = hipModuleLoad(&module, modulePath);
        if (err != hipSuccess) {
            std::cerr << "Failed to load HIP module: " << hipGetErrorString(err) << "\n";
            return false;
        }
        err = hipModuleGetFunction(&kernel, module, kernelName);
        if (err != hipSuccess) {
            std::cerr << "Failed to get kernel function: " << hipGetErrorString(err) << "\n";
            HIP_WARN(hipModuleUnload(module));
            module = nullptr;
            return false;
        }
        return true;
    }
};

int main() try {
    namespace fs = std::filesystem;

    // Create output subfolder
    const std::string outputDir = "tiled_render_output";
    fs::create_directories(outputDir);

    std::cout << "Tiled render example\n";

    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "No HIP devices found!\n";
        return 1;
    }

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::cout << "Using device: " << prop.name << "\n";

    KernelModule module;
    if (!module.load("tiled_render_kernel.co", "renderKernelWrapper")) {
        return 1;
    }

    hip_demand::Options options;
    options.backend = hip_demand::Backend::HardwareTextures;
    options.maxTextureBytes = 512 * 1024 * 1024;
    options.maxTextures = 256;
    options.maxRequests = 1920 * 1080;
    options.enableEviction = true;

    hip_demand::DemandTextureLoader loader(options);

    std::vector<uint32_t> textureIds;
    std::cout << "Creating textures...\n";
    for (int i = 0; i < 16; ++i) {
        int size = 512 + i * 128;
        char filename[256];
        sprintf(filename, "%s/texture_%02d.png", outputDir.c_str(), i);

        hip_demand::TextureDescriptor desc;
        desc.addressMode[0] = hipAddressModeWrap;
        desc.addressMode[1] = hipAddressModeWrap;
        desc.filterMode = hipFilterModeLinear;

        // The loader takes its pixels from an image source, and it builds no mip level: the
        // image source gives the full mip chain.
        try {
            std::shared_ptr<hip_demand::ImageSource> image = examples::openExistingImage(filename);
            if (image) {
                std::cout << "  Loaded existing: " << filename << " (" << image->getInfo().width << "x" << image->getInfo().height << ")\n";
            } else {
                std::vector<uint8_t> data(size * size * 4);
                for (int y = 0; y < size; ++y) {
                    for (int x = 0; x < size; ++x) {
                        int idx = (y * size + x) * 4;
                        data[idx + 0] = static_cast<uint8_t>((i * 16) % 256);
                        data[idx + 1] = static_cast<uint8_t>((x * 255) / size);
                        data[idx + 2] = static_cast<uint8_t>((y * 255) / size);
                        data[idx + 3] = 255;
                    }
                }
                stbi_write_png(filename, size, size, 4, data.data(), size * 4);

                image = examples::makeMipMappedImage(std::move(data), size, size);
            }

            const uint32_t id = loader.createTexture(image, desc);
            textureIds.push_back(id);
            std::cout << "  Texture " << id << " (" << image->getInfo().width << "x" << image->getInfo().height << ")\n";
        } catch (const std::exception& e) {
            std::cerr << "  Failed to create texture " << i << ": " << e.what() << "\n";
        }
    }

    const int width = 1920;
    const int height = 1080;
    float4* d_output = nullptr;
    HIP_CHECK(hipMalloc(&d_output, width * height * sizeof(float4)));

    uint32_t* d_textureIds = nullptr;
    HIP_CHECK(hipMalloc(&d_textureIds, textureIds.size() * sizeof(uint32_t)));
    HIP_CHECK(hipMemcpy(d_textureIds, textureIds.data(), textureIds.size() * sizeof(uint32_t), hipMemcpyHostToDevice));

    // The stream is declared after the loader: it is synchronized and destroyed before the loader.
    examples::LaunchStream launchStream;
    hipStream_t stream = launchStream.stream;

    int maxPasses = 8;
    size_t totalLoaded = 0;

    for (int pass = 0; pass < maxPasses; ++pass) {
        // The loader fills the block. The kernel takes the device context out of it.
        hip_demand::DeviceContextBlock block;
        loader.launchPrepare(stream, block);
        examples::requireHardwareBlock(block);

        float time = pass * 0.15f;
        int numTextures = static_cast<int>(textureIds.size());
        int k_width = width;
        int k_height = height;

        void* args[] = { &block, &d_output, &k_width, &k_height, &d_textureIds, &numTextures, &time };

        dim3 blockSize(16, 16);
        dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                      (height + blockSize.y - 1) / blockSize.y);

        HIP_CHECK(hipModuleLaunchKernel(
            module.kernel,
            gridSize.x, gridSize.y, gridSize.z,
            blockSize.x, blockSize.y, blockSize.z,
            0,
            stream,
            args,
            nullptr));

        HIP_CHECK(hipStreamSynchronize(stream));

        hip_demand::Ticket ticket = loader.processRequests(stream, block);
        ticket.wait();
        const hip_demand::Statistics stats = loader.getStatistics();
        size_t loaded = stats.numRequests;
        totalLoaded += loaded;
        std::cout << "Pass " << (pass + 1) << ": " << loaded << " requests processed, resident="
                  << stats.numResidentTextures << " mem="
                  << (stats.residentTextureBytes / (1024*1024)) << "MB";
        if (stats.requestOverflow) std::cout << " (overflow)";
        std::cout << "\n";

        if (loaded == 0 && pass > 0) {
            break;
        }
    }

    std::vector<float4> h_output(width * height);
    HIP_CHECK(hipMemcpy(h_output.data(), d_output, width * height * sizeof(float4), hipMemcpyDeviceToHost));

    std::vector<uint8_t> output_rgb(width * height * 3);
    for (int i = 0; i < width * height; ++i) {
        output_rgb[i*3 + 0] = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, h_output[i].x * 255.0f)));
        output_rgb[i*3 + 1] = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, h_output[i].y * 255.0f)));
        output_rgb[i*3 + 2] = static_cast<uint8_t>(fminf(255.0f, fmaxf(0.0f, h_output[i].z * 255.0f)));
    }
    std::string outputPath = outputDir + "/output_tiled.png";
    stbi_write_png(outputPath.c_str(), width, height, 3, output_rgb.data(), width * 3);
    std::cout << "Saved " << outputPath << "\n";

    HIP_WARN(hipFree(d_output));
    HIP_WARN(hipFree(d_textureIds));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
}
