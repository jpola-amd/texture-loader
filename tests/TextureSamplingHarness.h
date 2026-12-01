// SPDX-License-Identifier: MIT
#pragma once

#include "TextureSamplingTestData.h"
#include <DemandLoading/DeviceContext.h>
#include <filesystem>
#include <vector>

namespace hip_demand { namespace test {

std::filesystem::path samplingModulePath();

class TextureSamplingHarness {
public:
    static constexpr uint32_t MaxSamples = 256;

    TextureSamplingHarness() = default;
    ~TextureSamplingHarness();
    TextureSamplingHarness(const TextureSamplingHarness&) = delete;
    TextureSamplingHarness& operator=(const TextureSamplingHarness&) = delete;

    hipError_t open(const std::filesystem::path& modulePath, const char* symbol = "sampleLegacyTextures");
    // Opens the kernel that takes a DeviceContextBlock. Sample it with sample(block, ...).
    hipError_t openBlockKernel(const std::filesystem::path& modulePath);
    // The caller must finish publishing context/storage before sampling on the private stream.
    // Returns only after the kernel and result transfer have completed.
    hipError_t sample(DeviceContext context, const std::vector<SamplingInput>& inputs,
                      std::vector<SamplingResult>& results);
    // The same for the kernel of openBlockKernel(). The caller compares the block with matches()
    // before this call, as a client does before a launch.
    hipError_t sample(const DeviceContextBlock& block, const std::vector<SamplingInput>& inputs,
                      std::vector<SamplingResult>& results);
    hipError_t close();
    bool isClosed() const { return !module_ && !stream_ && !inputs_ && !outputs_; }

private:
    hipError_t launch(void* contextArgument, const std::vector<SamplingInput>& inputs,
                      std::vector<SamplingResult>& results);

    hipModule_t module_ = nullptr;
    hipFunction_t kernel_ = nullptr;
    hipStream_t stream_ = nullptr;
    SamplingInput* inputs_ = nullptr;
    SamplingResult* outputs_ = nullptr;
    // The first argument of the kernel is a DeviceContextBlock, and not a DeviceContext.
    bool takesBlock_ = false;
};

} }
