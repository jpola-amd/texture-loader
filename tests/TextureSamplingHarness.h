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

    // Opens the kernel that takes a DeviceContextBlock and takes the typed context out of it on the
    // device, as a client does. Sample it with sample(block, ...).
    hipError_t open(const std::filesystem::path& modulePath, const char* symbol = "sampleTexturesThroughBlock");
    // Opens the kernel that takes a typed DeviceContext. Sample it with sample(context, ...). For the
    // test that compares the two ways of a client: the context out of the block on the device, and
    // out of the block on the host.
    hipError_t openTypedKernel(const std::filesystem::path& modulePath);
    // The caller must finish publishing context/storage before sampling on the private stream.
    // Returns only after the kernel and result transfer have completed.
    // The caller compares the block of a loader with matches() before this call, as a client does
    // before a launch. An empty block is the context of a client with no loader.
    hipError_t sample(const DeviceContextBlock& block, const std::vector<SamplingInput>& inputs,
                      std::vector<SamplingResult>& results);
    // The same for the kernel of openTypedKernel().
    hipError_t sample(DeviceContext context, const std::vector<SamplingInput>& inputs,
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
    bool takesBlock_ = true;
};

// A block that holds this typed context, with the header that the hardware loader writes. For a test
// that makes a context of its own, or that changes a field of the context of a loader. A client does
// not do this: only a loader fills a block.
DeviceContextBlock blockWith(const DeviceContext& context);

} }
