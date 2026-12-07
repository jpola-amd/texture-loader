// SPDX-License-Identifier: MIT
// Test utilities and fixtures

#pragma once

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/LoaderTestAccess.h>
#include <DemandLoading/Logging.h>
#include "SamplingTestSupport.h"

#include <cstdint>
#include <stdexcept>
#include <vector>
#include <string>
#include <filesystem>
#include <iostream>

namespace hip_demand {
namespace test {

/// Test fixture that initializes HIP
class HipTestFixture : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_NO_THROW(device_ = parseTestDevice(std::getenv("HIP_DEMAND_TEST_DEVICE")));
        hipError_t err = hipInit(0);
        ASSERT_EQ(err, hipSuccess) << "Failed to initialize HIP";
        
        int deviceCount = 0;
        err = hipGetDeviceCount(&deviceCount);
        ASSERT_EQ(err, hipSuccess) << "Failed to get device count";
        ASSERT_GT(deviceCount, 0) << "No HIP devices available";
        ASSERT_LT(device_, deviceCount) << "HIP_DEMAND_TEST_DEVICE selects an unavailable device";
        
        err = hipSetDevice(device_);
        ASSERT_EQ(err, hipSuccess) << "Failed to set device";
        initialized_ = true;
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, device_), hipSuccess);
        int runtime = 0, driver = 0;
        ASSERT_EQ(hipRuntimeGetVersion(&runtime), hipSuccess);
        ASSERT_EQ(hipDriverGetVersion(&driver), hipSuccess);
        std::cout << "HIP test device=" << device_ << " " << properties.name << " "
                  << properties.gcnArchName << " runtime=" << runtime << " driver=" << driver << '\n';
    }
    
    void TearDown() override {
        if (initialized_ && resetsDevice_)
            EXPECT_EQ(hipDeviceReset(), hipSuccess) << "Failed to reset device";
    }

    int device_ = 0;
    bool initialized_ = false;
    /// False for a fixture whose tests leave an aborted loader alive: see NoDeviceReset.
    bool resetsDevice_ = true;
};

/// A fixture of the hardware loader for the tests that abort a loader. An aborted loader is not
/// destroyed: it stays alive with its device memory and its threads. So the fixture does not reset
/// the device at its end. Give the suite a name that starts with "VmmRun": it then runs with the
/// tests of the VMM loader ("--gtest_filter=Vmm*"), and no test of that run resets the device.
template <class Fixture>
class NoDeviceReset : public Fixture {
protected:
    NoDeviceReset() { this->resetsDevice_ = false; }
};

/// Test fixture with a DemandTextureLoader instance
class LoaderTestFixture : public HipTestFixture {
protected:
    void SetUp() override {
        HipTestFixture::SetUp();
        if (HasFatalFailure())
            return;
        
        Options options;
        options.maxTextures = 64;
        options.maxRequests = 256;
        options.maxTextureBytes = 256 * 1024 * 1024;  // 256 MB for tests
        options.maxThreads = 2;
        
        ASSERT_NO_THROW(loader_ = std::make_unique<DemandTextureLoader>(options));
        ASSERT_NE(loader_, nullptr);
        hardware_ = hardwareImpl(*loader_);
        ASSERT_NE(hardware_, nullptr);
    }
    
    void TearDown() override {
        hardware_ = nullptr;
        loader_.reset();
        HipTestFixture::TearDown();
    }
    
    std::unique_ptr<DemandTextureLoader> loader_;
    /// The implementation behind loader_, for the functions that the public class does not have:
    /// createTexture() of a file name, createTextureFromMemory(), the eviction controls and
    /// updateEvictionPriority().
    hardware::DemandTextureLoaderImpl* hardware_ = nullptr;
};

/// The typed context of the next launch of a hardware loader: launchPrepare(stream, block), and
/// then the context out of the block. For a test that examines a field of the context.
/// The call is a launchPrepare(): it makes the HIP calls of one, and it throws as one. It waits for
/// the stream, so no upload of the loader is queued when it returns.
inline DeviceContext preparedContext(DemandTextureLoader& loader, hipStream_t stream = nullptr) {
    DeviceContextBlock block;
    loader.launchPrepare(stream, block);
    EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
    EXPECT_TRUE(matches(block, Backend::HardwareTextures)) << "launchPrepare() did not fill the block";
    return deviceContext(block);
}

/// One request pass of a hardware loader for the block. Returns the number of textures that the
/// pass made resident: the growth of Statistics::numResidentTextures. A pass that also evicts
/// gives a smaller number.
/// The hardware pass does its work in the call, so its ticket must be complete here.
inline size_t loadedByPass(DemandTextureLoader& loader, hipStream_t stream, const DeviceContextBlock& block) {
    const size_t before = loader.getStatistics().numResidentTextures;
    const Ticket ticket = loader.processRequests(stream, block);
    EXPECT_EQ(ticket.numTasksRemaining(), 0) << "the ticket of a hardware pass is complete when the call returns";
    const size_t after = loader.getStatistics().numResidentTextures;
    return after > before ? after - before : 0;
}

/// The text of the exception of the type E that the call throws. The test fails when the call
/// throws nothing, or an exception of another type.
template <class E, class Call>
std::string thrownText(Call&& call) {
    try {
        call();
    } catch (const E& e) {
        return e.what();
    } catch (const std::exception& e) {
        ADD_FAILURE() << "the call threw another type of exception: " << e.what();
        return {};
    } catch (...) {
        ADD_FAILURE() << "the call threw an exception that is no std::exception";
        return {};
    }
    ADD_FAILURE() << "the call threw nothing";
    return {};
}

/// True when the text has the name that HIP gives to the error.
inline bool namesHipError(const std::string& text, hipError_t error) {
    return text.find(hipGetErrorString(error)) != std::string::npos;
}

/// Takes what the loader writes to its log while the object lives. The log of the loader goes to
/// stderr. The object sets the log level, and stop() sets the level of before again. The level is
/// Error when the test gives none: a line at the level Warn is then not in the text.
class LoaderLogCapture {
public:
    explicit LoaderLogCapture(LogLevel level = LogLevel::Error) : level_(getLogLevel()) {
        setLogLevel(level);
        testing::internal::CaptureStderr();
    }
    ~LoaderLogCapture() {
        if (active_)
            stop();
    }
    LoaderLogCapture(const LoaderLogCapture&) = delete;
    LoaderLogCapture& operator=(const LoaderLogCapture&) = delete;

    /// Ends the capture and returns the text.
    std::string stop() {
        active_ = false;
        std::string text = testing::internal::GetCapturedStderr();
        setLogLevel(level_);
        return text;
    }

private:
    LogLevel level_;
    bool active_ = true;
};

/// The number of lines of the text that have the part.
inline size_t countLines(const std::string& text, const std::string& part) {
    size_t count = 0;
    size_t begin = 0;
    while (begin < text.size()) {
        size_t end = text.find('\n', begin);
        if (end == std::string::npos)
            end = text.size();
        if (text.substr(begin, end - begin).find(part) != std::string::npos)
            ++count;
        begin = end + 1;
    }
    return count;
}

/// Generate test image data (solid color or gradient)
inline std::vector<uint8_t> generateTestImage(int width, int height, int channels, 
                                               uint8_t r = 128, uint8_t g = 128, 
                                               uint8_t b = 128, uint8_t a = 255) {
    std::vector<uint8_t> data(width * height * channels);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (y * width + x) * channels;
            data[idx + 0] = r;
            if (channels > 1) data[idx + 1] = g;
            if (channels > 2) data[idx + 2] = b;
            if (channels > 3) data[idx + 3] = a;
        }
    }
    return data;
}

/// Generate gradient test image
inline std::vector<uint8_t> generateGradientImage(int width, int height, int channels) {
    std::vector<uint8_t> data(width * height * channels);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t idx = (y * width + x) * channels;
            data[idx + 0] = static_cast<uint8_t>(x * 255 / width);
            if (channels > 1) data[idx + 1] = static_cast<uint8_t>(y * 255 / height);
            if (channels > 2) data[idx + 2] = static_cast<uint8_t>((x + y) * 127 / (width + height));
            if (channels > 3) data[idx + 3] = 255;
        }
    }
    return data;
}

/// Get test images directory path
inline std::string getTestImagesPath() {
    // Look for test_images relative to the executable or source
    std::filesystem::path candidates[] = {
        "test_images",
        "../test_images",
        "../../test_images",
    };
    
    for (const auto& path : candidates) {
        if (std::filesystem::exists(path)) {
            return path.string();
        }
    }
    return "test_images";  // Default
}

}  // namespace test
}  // namespace hip_demand
