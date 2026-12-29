#include <hip/hip_runtime.h>

#include "DemandLoading/DemandTextureLoader.h"
#include "DemandLoading/Logging.h"
#include "example_utils.h"
#include "hip_check.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <filesystem>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Demo goal: stress demand loading by flying over multiple 8K textures under a tight memory budget,
// forcing paging and eviction while cycling textures each pass.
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

// Makes the pixels of one mega texture, saves them as a PNG file and returns them.
static std::vector<uint8_t> generateMegaTexture(const char* filename, int size, float hueShift) {
    std::vector<uint8_t> data(size * size * 4);
    for (int y = 0; y < size; ++y) {
        float fy = static_cast<float>(y) / static_cast<float>(size);
        for (int x = 0; x < size; ++x) {
            float fx = static_cast<float>(x) / static_cast<float>(size);
            int idx = (y * size + x) * 4;
            // Rotate and phase-shift per texture so A/B/C look different
            float angle = hueShift * 2.3f;
            float ca = std::cos(angle);
            float sa = std::sin(angle);
            float rx = fx * ca - fy * sa;
            float ry = fx * sa + fy * ca;

            float swirl = 0.5f + 0.5f * std::sin(6.28318f * (rx * 3.0f + ry * 1.5f) + hueShift * 3.7f);
            float grad = 0.4f + 0.6f * fx;
            float band = 0.5f + 0.5f * std::cos(6.28318f * (ry * 2.4f + rx * 1.1f) + hueShift * 5.1f);
            float radial = std::sqrt((fx - 0.5f) * (fx - 0.5f) + (fy - 0.5f) * (fy - 0.5f));
            float vignette = 1.0f - std::min(radial * 1.4f, 1.0f);

            float r = 0.55f * swirl + 0.45f * vignette;
            float g = 0.5f * band + 0.5f * grad;
            float b = 0.6f * (1.0f - band * 0.5f) + 0.4f * std::sin(6.28318f * (radial * 3.0f + hueShift));

            r = fminf(fmaxf(r, 0.0f), 1.0f);
            g = fminf(fmaxf(g, 0.0f), 1.0f);
            b = fminf(fmaxf(b, 0.0f), 1.0f);

            data[idx + 0] = static_cast<uint8_t>(255.0f * r);
            data[idx + 1] = static_cast<uint8_t>(255.0f * g);
            data[idx + 2] = static_cast<uint8_t>(255.0f * b);
            data[idx + 3] = 255;
        }
    }
    stbi_write_png(filename, size, size, 4, data.data(), size * 4);
    std::cout << "  Generated mega texture: " << filename << " (" << size << "x" << size << ")\n";
    return data;
}

int main() try {
    namespace fs = std::filesystem;

    // Create output subfolder
    const std::string outputDir = "mega_texture_output";
    fs::create_directories(outputDir);

    std::cout << "Mega-texture flythrough example\n";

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
    if (!module.load("mega_texture_kernel.co", "renderKernelWrapper")) {
        return 1;
    }

    hip_demand::Options options;
    options.backend = hip_demand::Backend::HardwareTextures;
    options.maxTextureBytes = 256 * 1024 * 1024; // tighter budget to force paging
    options.maxTextures = 64;
    options.maxRequests = 1920 * 1080;
    options.enableEviction = true;

    hip_demand::setLogLevel(hip_demand::LogLevel::Debug);
    hip_demand::DemandTextureLoader loader(options);

    const int texSize = 8192;
    std::vector<std::string> filenames = {
        outputDir + "/mega_texture_A.png",
        outputDir + "/mega_texture_B.png",
        outputDir + "/mega_texture_C.png"
    };

    std::vector<uint32_t> textureIds;
    hip_demand::TextureDescriptor desc;
    desc.addressMode[0] = hipAddressModeWrap;
    desc.addressMode[1] = hipAddressModeWrap;
    desc.filterMode = hipFilterModeLinear;

    // The loader takes its pixels from an image source, and it builds no mip level: the image
    // source gives the full mip chain.
    for (size_t i = 0; i < filenames.size(); ++i) {
        const char* filename = filenames[i].c_str();
        try {
            std::shared_ptr<hip_demand::ImageSource> image = examples::openExistingImage(filename);
            if (image) {
                std::cout << "  Loaded existing mega texture: " << filename << " (" << image->getInfo().width << "x" << image->getInfo().height << ")\n";
            } else {
                std::cout << "Generating mega texture (" << filename << ")...\n";
                // Use non-integer phase offsets so textures A/B/C are visually distinct
                float hueShift = static_cast<float>(i) * 0.37f;
                image = examples::makeMipMappedImage(generateMegaTexture(filename, texSize, hueShift), texSize, texSize);
            }
            textureIds.push_back(loader.createTexture(image, desc));
        } catch (const std::exception& e) {
            std::cerr << "Failed to create mega texture: " << filename << ": " << e.what() << "\n";
            return 1;
        }
    }

    const int width = 1920;
    const int height = 1080;
    float4* d_output = nullptr;
    HIP_CHECK(hipMalloc(&d_output, width * height * sizeof(float4)));

    // The stream is declared after the loader: it is synchronized and destroyed before the loader.
    examples::LaunchStream launchStream;
    hipStream_t stream = launchStream.stream;

    int maxPasses = 12;
    size_t totalLoaded = 0;

    for (int pass = 0; pass < maxPasses; ++pass) {
        // The loader fills the block. The kernel takes the device context out of it.
        hip_demand::DeviceContextBlock block;
        loader.launchPrepare(stream, block);
        examples::requireHardwareBlock(block);
        
        float time = pass * 0.3f;
        float zoom = 1.6f;
        uint32_t texId = textureIds[pass % textureIds.size()];
        int k_width = width;
        int k_height = height;

        void* args[] = { &block, &d_output, &k_width, &k_height, &texId, &time, &zoom };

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
    std::string outputPath = outputDir + "/output_mega.png";
    stbi_write_png(outputPath.c_str(), width, height, 3, output_rgb.data(), width * 3);
    std::cout << "Saved " << outputPath << "\n";

    HIP_WARN(hipFree(d_output));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
}
