// SPDX-License-Identifier: MIT
// Unit tests for DemandTextureLoader

#include "TestUtils.h"
#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/DeviceContextBlock.h>
#include <DemandLoading/Internal/HipCalls.h>
#include <DemandLoading/Internal/Utils.h>
#include <ImageSource/ImageSource.h>
#include <ImageSource/TextureInfo.h>

#include <thread>
#include <chrono>
#include <set>
#include <cstring>
#include <string>

namespace hip_demand {
namespace test {

// ============================================================================
// Mock ImageSource for Testing
// ============================================================================

class MockImageSource : public ImageSource {
public:
    MockImageSource(unsigned int width, unsigned int height, unsigned int channels,
                    unsigned long long contentHash = 0)
        : width_(width), height_(height), channels_(channels), contentHash_(contentHash) {
        // Generate test data
        data_.resize(width * height * channels);
        for (size_t i = 0; i < data_.size(); ++i) {
            data_[i] = static_cast<unsigned char>(i % 256);
        }
    }
    
    void open(TextureInfo* info) override {
        isOpen_ = true;
        if (info) {
            info->width = width_;
            info->height = height_;
            info->format = HIP_AD_FORMAT_UNSIGNED_INT8;
            info->numChannels = channels_;
            info->numMipLevels = calculateNumMipLevels(width_, height_);
            info->isValid = true;
            info->isTiled = false;
        }
    }
    
    void close() override { isOpen_ = false; }
    bool isOpen() const override { return isOpen_; }
    
    const TextureInfo& getInfo() const override {
        static TextureInfo info;
        info.width = width_;
        info.height = height_;
        info.format = HIP_AD_FORMAT_UNSIGNED_INT8;
        info.numChannels = channels_;
        info.numMipLevels = calculateNumMipLevels(width_, height_);
        info.isValid = true;
        info.isTiled = false;
        return info;
    }
    
    bool readMipLevel(char* dest, unsigned int mipLevel,
                     unsigned int expectedWidth, unsigned int expectedHeight,
                     hipStream_t stream = 0) override {
        if (mipLevel != 0) return false;
        if (expectedWidth != width_ || expectedHeight != height_) return false;
        std::memcpy(dest, data_.data(), data_.size());
        bytesRead_ += data_.size();
        return true;
    }

    bool readTile(char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t stream) override {
        (void)stream;
        if (dest == nullptr || mipLevel != 0) return false;

        const size_t firstX = static_cast<size_t>(tile.x) * tile.width;
        const size_t firstY = static_cast<size_t>(tile.y) * tile.height;
        if (firstX >= width_ || firstY >= height_) return false;

        const size_t copyWidth = std::min(static_cast<size_t>(tile.width), width_ - firstX);
        const size_t copyHeight = std::min(static_cast<size_t>(tile.height), height_ - firstY);
        const size_t tileRowBytes = static_cast<size_t>(tile.width) * channels_;

        if (copyWidth < tile.width || copyHeight < tile.height) {
            std::memset(dest, 0, static_cast<size_t>(tile.height) * tileRowBytes);
        }

        for (size_t row = 0; row < copyHeight; ++row) {
            const size_t sourceOffset = ((firstY + row) * width_ + firstX) * channels_;
            const size_t destOffset = row * tileRowBytes;
            std::memcpy(dest + destOffset, data_.data() + sourceOffset, copyWidth * channels_);
        }

        bytesRead_ += copyWidth * copyHeight * channels_;
        return true;
    }
    
    bool readBaseColor(float4& dest) override {
        dest = make_float4(0.5f, 0.5f, 0.5f, 1.0f);
        return true;
    }
    
    unsigned long long getNumBytesRead() const override { return bytesRead_; }
    double getTotalReadTime() const override { return 0.001; }
    
    /// Return the content hash for deduplication
    unsigned long long getHash(hipStream_t stream = 0) const override {
        (void)stream;
        return contentHash_;
    }

private:
    unsigned int width_;
    unsigned int height_;
    unsigned int channels_;
    unsigned long long contentHash_;
    std::vector<unsigned char> data_;
    bool isOpen_ = false;
    unsigned long long bytesRead_ = 0;
};

// ============================================================================
// Construction Tests
// ============================================================================

TEST_F(HipTestFixture, DefaultConstruction) {
    DemandTextureLoader loader;
    EXPECT_EQ(loader.getLastError(), LoaderError::Success);
    EXPECT_EQ(loader.getResidentTextureCount(), 0u);
    EXPECT_EQ(loader.getTotalTextureMemory(), 0u);
    EXPECT_FALSE(loader.isAborted());
}

TEST_F(HipTestFixture, CustomOptions) {
    LoaderOptions options;
    options.maxTextures = 128;
    options.maxRequestsPerLaunch = 512;
    options.maxTextureMemory = 512 * 1024 * 1024;
    options.maxThreads = 4;
    
    DemandTextureLoader loader(options);
    EXPECT_EQ(loader.getLastError(), LoaderError::Success);
    EXPECT_EQ(loader.getMaxTextureMemory(), 512u * 1024u * 1024u);
}

// ============================================================================
// Texture Creation Tests
// ============================================================================

TEST_F(LoaderTestFixture, CreateTextureFromMemory) {
    auto imageData = generateTestImage(64, 64, 4);
    
    TextureHandle handle = loader_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    EXPECT_TRUE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::Success);
    EXPECT_EQ(handle.width, 64);
    EXPECT_EQ(handle.height, 64);
    EXPECT_EQ(handle.channels, 4);
    EXPECT_EQ(handle.id, 0u);  // First texture
}

TEST_F(LoaderTestFixture, CreateTextureFromImageSource) {
    auto imgSource = std::make_shared<MockImageSource>(128, 128, 4);
    
    TextureHandle handle = loader_->createTexture(imgSource);
    
    EXPECT_TRUE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::Success);
    EXPECT_EQ(handle.width, 128);
    EXPECT_EQ(handle.height, 128);
    EXPECT_EQ(handle.channels, 4);
    EXPECT_EQ(handle.id, 0u);
}

TEST_F(LoaderTestFixture, CreateTextureFromImageSourceWithDesc) {
    auto imgSource = std::make_shared<MockImageSource>(64, 64, 3);
    
    TextureDesc desc;
    desc.addressMode[0] = hipAddressModeClamp;
    desc.addressMode[1] = hipAddressModeClamp;
    desc.filterMode = hipFilterModePoint;
    
    TextureHandle handle = loader_->createTexture(imgSource, desc);
    
    EXPECT_TRUE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::Success);
    EXPECT_EQ(handle.width, 64);
    EXPECT_EQ(handle.height, 64);
    EXPECT_EQ(handle.channels, 3);
}

TEST_F(LoaderTestFixture, CreateTextureFromNullImageSource) {
    std::shared_ptr<ImageSource> nullSource = nullptr;
    
    TextureHandle handle = loader_->createTexture(nullSource);
    
    EXPECT_FALSE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::InvalidParameter);
}

TEST_F(LoaderTestFixture, CreateMultipleTextures) {
    std::vector<TextureHandle> handles;
    
    for (int i = 0; i < 10; ++i) {
        auto imageData = generateTestImage(32, 32, 4, i * 25, 128, 255 - i * 25);
        TextureHandle handle = loader_->createTextureFromMemory(
            imageData.data(), 32, 32, 4);
        
        EXPECT_TRUE(handle.valid);
        EXPECT_EQ(handle.id, static_cast<uint32_t>(i));
        handles.push_back(handle);
    }
    
    EXPECT_EQ(handles.size(), 10u);
}

TEST_F(LoaderTestFixture, CreateTextureInvalidParams) {
    // Null data
    TextureHandle handle = loader_->createTextureFromMemory(nullptr, 64, 64, 4);
    EXPECT_FALSE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::InvalidParameter);
    
    // Zero width
    auto imageData = generateTestImage(64, 64, 4);
    handle = loader_->createTextureFromMemory(imageData.data(), 0, 64, 4);
    EXPECT_FALSE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::InvalidParameter);
    
    // Zero height
    handle = loader_->createTextureFromMemory(imageData.data(), 64, 0, 4);
    EXPECT_FALSE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::InvalidParameter);
    
    // Zero channels
    handle = loader_->createTextureFromMemory(imageData.data(), 64, 64, 0);
    EXPECT_FALSE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::InvalidParameter);
}

TEST_F(LoaderTestFixture, CreateTextureWithDescriptor) {
    auto imageData = generateTestImage(64, 64, 4);
    
    TextureDesc desc;
    desc.addressMode[0] = hipAddressModeClamp;
    desc.addressMode[1] = hipAddressModeClamp;
    desc.filterMode = hipFilterModePoint;
    desc.sRGB = true;
    
    TextureHandle handle = loader_->createTextureFromMemory(
        imageData.data(), 64, 64, 4, desc);
    
    EXPECT_TRUE(handle.valid);
    EXPECT_EQ(handle.error, LoaderError::Success);
}

// ============================================================================
// Device Context Tests
// ============================================================================

TEST_F(LoaderTestFixture, GetDeviceContext) {
    DeviceContext ctx = loader_->getDeviceContext();
    
    EXPECT_NE(ctx.textures, nullptr);
    EXPECT_NE(ctx.requests, nullptr);
    EXPECT_NE(ctx.residentFlags, nullptr);
    EXPECT_NE(ctx.requestCount, nullptr);
    EXPECT_NE(ctx.requestOverflow, nullptr);
    // The limit of the ids is the number of registered textures: this loader has none. The capacity is 64.
    EXPECT_EQ(ctx.maxTextures, 0u);
    EXPECT_EQ(ctx.maxRequests, 256u);
}

TEST_F(LoaderTestFixture, LaunchPrepare) {
    auto imageData = generateTestImage(64, 64, 4);
    loader_->createTextureFromMemory(imageData.data(), 64, 64, 4);
    
    hipStream_t stream;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    
    // Should not throw or fail
    loader_->launchPrepare(stream);
    
    DeviceContext ctx = loader_->getDeviceContext();
    EXPECT_NE(ctx.textures, nullptr);
    
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess) << "Failed to destroy stream";
}

// ============================================================================
// Statistics Tests
// ============================================================================

TEST_F(LoaderTestFixture, InitialStatistics) {
    EXPECT_EQ(loader_->getResidentTextureCount(), 0u);
    EXPECT_EQ(loader_->getTotalTextureMemory(), 0u);
    EXPECT_EQ(loader_->getRequestCount(), 0u);
    EXPECT_FALSE(loader_->hadRequestOverflow());
}

// ============================================================================
// Eviction Control Tests
// ============================================================================

TEST_F(LoaderTestFixture, SetMaxTextureMemory) {
    size_t newLimit = 128 * 1024 * 1024;  // 128 MB
    loader_->setMaxTextureMemory(newLimit);
    EXPECT_EQ(loader_->getMaxTextureMemory(), newLimit);
}

TEST_F(LoaderTestFixture, EnableDisableEviction) {
    // These should not throw
    loader_->enableEviction(true);
    loader_->enableEviction(false);
    loader_->enableEviction(true);
}

TEST_F(LoaderTestFixture, UpdateEvictionPriority) {
    auto imageData = generateTestImage(64, 64, 4);
    TextureHandle handle = loader_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    ASSERT_TRUE(handle.valid);
    
    // These should not throw
    loader_->updateEvictionPriority(handle.id, EvictionPriority::Low);
    loader_->updateEvictionPriority(handle.id, EvictionPriority::High);
    loader_->updateEvictionPriority(handle.id, EvictionPriority::KeepResident);
    loader_->updateEvictionPriority(handle.id, EvictionPriority::Normal);
}

// ============================================================================
// Unload Tests
// ============================================================================

TEST_F(LoaderTestFixture, UnloadTexture) {
    auto imageData = generateTestImage(64, 64, 4);
    TextureHandle handle = loader_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    ASSERT_TRUE(handle.valid);
    
    // Should not throw
    loader_->unloadTexture(handle.id);
}

TEST_F(LoaderTestFixture, UnloadAll) {
    // Create several textures
    for (int i = 0; i < 5; ++i) {
        auto imageData = generateTestImage(32, 32, 4);
        loader_->createTextureFromMemory(imageData.data(), 32, 32, 4);
    }
    
    // Should not throw
    loader_->unloadAll();
    
    EXPECT_EQ(loader_->getResidentTextureCount(), 0u);
}

// ============================================================================
// Abort Tests
// ============================================================================

TEST_F(LoaderTestFixture, AbortLoader) {
    EXPECT_FALSE(loader_->isAborted());
    
    loader_->abort();
    
    EXPECT_TRUE(loader_->isAborted());
}

TEST_F(LoaderTestFixture, AbortPreventsNewRequests) {
    auto imageData = generateTestImage(64, 64, 4);
    TextureHandle handle = loader_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    ASSERT_TRUE(handle.valid);
    
    loader_->abort();
    
    hipStream_t stream;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    
    DeviceContext ctx = loader_->getDeviceContext();
    
    // processRequests should return 0 after abort
    size_t loaded = loader_->processRequests(stream, ctx);
    EXPECT_EQ(loaded, 0u);
    
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess) << "Failed to destroy stream";
}

// ============================================================================
// Device Context Block Tests
// ============================================================================

// launchPrepare( stream, block ) and processRequests( stream, block ) of the hardware loader.
// The tests record requests as a lookup of a kernel does: they write the request list and its count
// on the device, through the pointers of the context in the block.
class HardwareBlockTest : public LoaderTestFixture {
protected:
    static constexpr unsigned char OldByte = 0xA5;

    // A block with content of before: each byte is OldByte.
    static DeviceContextBlock usedBlock() {
        DeviceContextBlock block;
        std::memset(static_cast<void*>(&block), OldByte, sizeof(block));
        return block;
    }

    TextureHandle createTexture() {
        const auto imageData = generateTestImage(8, 8, 4);
        const TextureHandle handle = loader_->createTextureFromMemory(imageData.data(), 8, 8, 4);
        EXPECT_TRUE(handle.valid);
        return handle;
    }

    void prepare(DemandTextureLoader& loader, DeviceContextBlock& block) {
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    void writeRequests(const DeviceContextBlock& block, const std::vector<uint32_t>& ids) {
        const DeviceContext& context = hip_demand::deviceContext(block);
        const uint32_t count = static_cast<uint32_t>(ids.size());
        ASSERT_LE(count, context.maxRequests);
        ASSERT_EQ(hipMemcpy(context.requests, ids.data(), ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
    }

    uint32_t deviceRequestCount(const DeviceContextBlock& block) {
        uint32_t count = UINT32_MAX;
        EXPECT_EQ(hipMemcpy(&count, hip_demand::deviceContext(block).requestCount, sizeof(count),
                            hipMemcpyDeviceToHost), hipSuccess);
        return count;
    }

    // One texture is registered, and the device has one request for it. The loader gets a block that
    // it must refuse. Each such block here has pointers that are valid or null, so a loader that reads
    // them does no harm: it loads the texture, and the test fails.
    void expectRefused(const char* name, const DeviceContextBlock& refused, const DeviceContextBlock& own) {
        SCOPED_TRACE(name);
        ASSERT_FALSE(matches(refused, Backend::HardwareTextures));
        const TextureHandle handle = createTexture();
        ASSERT_TRUE(handle.valid);
        ASSERT_EQ(loader_->getLastError(), LoaderError::Success);
        ASSERT_NO_FATAL_FAILURE(writeRequests(own, {handle.id}));

        EXPECT_EQ(loader_->processRequests(nullptr, refused), 0u);
        EXPECT_EQ(loader_->getLastError(), LoaderError::InvalidParameter);
        // The loader did not read the request count: its statistics have the count of before.
        EXPECT_EQ(loader_->getRequestCount(), 0u);
        EXPECT_EQ(loader_->getResidentTextureCount(), 0u);
        EXPECT_EQ(deviceRequestCount(own), 1u);
    }
};

TEST_F(HardwareBlockTest, LaunchPrepareFillsTheBlock) {
    DeviceContextBlock block = usedBlock();
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    EXPECT_EQ(loader_->getLastError(), LoaderError::Success);

    EXPECT_EQ(block.layoutVersion, DeviceContextBlockLayoutVersion);
    EXPECT_EQ(block.backend, Backend::HardwareTextures);
    EXPECT_EQ(block.contextBytes, sizeof(DeviceContext));
    EXPECT_EQ(block.reserved, 0u);
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    EXPECT_FALSE(matches(block, Backend::Vmm));

    // The bytes are the typed context of the same moment. The bytes after it are zeros.
    DeviceContext typed = loader_->getDeviceContext();
    ASSERT_NE(typed.samplers, nullptr);
    EXPECT_EQ(std::memcmp(block.context, &typed, sizeof(typed)), 0);
    for (size_t i = sizeof(typed); i < sizeof(block.context); ++i)
        ASSERT_EQ(block.context[i], 0) << "byte " << i << " after the context";
    EXPECT_EQ(hip_demand::deviceContext(block).maxTextures, 0u);

    // The limit of the ids in the block is the number of textures that are registered at the call.
    createTexture();
    createTexture();
    block = usedBlock();
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    EXPECT_EQ(hip_demand::deviceContext(block).maxTextures, 2u);
    typed = loader_->getDeviceContext();
    EXPECT_EQ(std::memcmp(block.context, &typed, sizeof(typed)), 0);

    // The function of today for a typed context gives the same bytes.
    DeviceContext fromTypedCall{};
    ASSERT_TRUE(loader_->launchPrepare(nullptr, fromTypedCall));
    EXPECT_EQ(std::memcmp(block.context, &fromTypedCall, sizeof(fromTypedCall)), 0);
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
}

// launchPrepare( stream, block ) does the work of launchPrepare( stream ): it sets the request count
// on the device to zero for the next launch.
TEST_F(HardwareBlockTest, LaunchPrepareWithABlockPreparesTheLaunch) {
    const TextureHandle handle = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {handle.id}));
    ASSERT_EQ(deviceRequestCount(block), 1u);

    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    EXPECT_EQ(deviceRequestCount(block), 0u);
}

TEST_F(HardwareBlockTest, ProcessRequestsLoadsTheRequestsOfTheBlock) {
    const TextureHandle first = createTexture();
    const TextureHandle second = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {first.id, second.id}));

    EXPECT_EQ(loader_->processRequests(nullptr, block), 2u);
    EXPECT_EQ(loader_->getLastError(), LoaderError::Success);
    EXPECT_EQ(loader_->getRequestCount(), 2u);
    EXPECT_EQ(loader_->getResidentTextureCount(), 2u);

    // The next launch finds both textures resident: the device has their texture objects.
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    TextureObject objects[2]{};
    ASSERT_EQ(hipMemcpy(objects, hip_demand::deviceContext(block).textures, sizeof(objects), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_NE(objects[0], 0u);
    EXPECT_NE(objects[1], 0u);
}

TEST_F(HardwareBlockTest, ProcessRequestsRefusesAnEmptyBlock) {
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));

    // A block of zeros, and the block of this loader with no layout version.
    DeviceContextBlock noVersion = own;
    noVersion.layoutVersion = 0;
    ASSERT_NO_FATAL_FAILURE(expectRefused("zeros", DeviceContextBlock{}, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("no layout version", noVersion, own));

    // The loader works after it refused a block: the block of the loader loads both textures.
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));
    ASSERT_NO_FATAL_FAILURE(writeRequests(own, {0, 1}));
    EXPECT_EQ(loader_->processRequests(nullptr, own), 2u);
    EXPECT_EQ(loader_->getResidentTextureCount(), 2u);
}

TEST_F(HardwareBlockTest, ProcessRequestsRefusesTheBlockOfTheOtherBackend) {
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));

    // What the VMM loader fills, with an empty context.
    DeviceContextBlock vmmBlock = usedBlock();
    internal::fillBlock(vmmBlock, vmm::DeviceContext{});
    ASSERT_TRUE(matches(vmmBlock, Backend::Vmm));
    // The header of a VMM block before the context of this loader.
    DeviceContextBlock vmmHeader = own;
    vmmHeader.backend = Backend::Vmm;
    vmmHeader.contextBytes = contextBytesOf(Backend::Vmm);
    // The tag alone, and tags that name no backend.
    DeviceContextBlock vmmTag = own;
    vmmTag.backend = Backend::Vmm;
    DeviceContextBlock noTag = own;
    noTag.backend = Backend::None;
    DeviceContextBlock unknownTag = own;
    unknownTag.backend = static_cast<Backend>(3);

    ASSERT_NO_FATAL_FAILURE(expectRefused("the block of a VMM loader", vmmBlock, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("the header of a VMM block", vmmHeader, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("the tag of the VMM backend", vmmTag, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("the tag of no backend", noTag, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("a tag that names no backend", unknownTag, own));
}

TEST_F(HardwareBlockTest, ProcessRequestsRefusesAnotherLayoutVersion) {
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));

    for (uint32_t version : {2u, 256u, UINT32_MAX}) {
        DeviceContextBlock other = own;
        other.layoutVersion = version;
        ASSERT_NO_FATAL_FAILURE(expectRefused(("layout version " + std::to_string(version)).c_str(), other, own));
    }
    // A client that was compiled with another size of the context.
    DeviceContextBlock otherSize = own;
    otherSize.contextBytes = sizeof(DeviceContext) + 8;
    ASSERT_NO_FATAL_FAILURE(expectRefused("another context size", otherSize, own));
}

// The field reserved is free for a later flag: the loader does not refuse a block for it.
TEST_F(HardwareBlockTest, ProcessRequestsDoesNotReadTheReservedField) {
    const TextureHandle handle = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {handle.id}));
    block.reserved = 0xFFFFFFFFu;
    EXPECT_EQ(loader_->processRequests(nullptr, block), 1u);
    EXPECT_EQ(loader_->getLastError(), LoaderError::Success);
}

// A loader that failed to initialize has no context. It gives an empty block, so that matches() is
// false and the client starts no launch. Its error stays the error of the initialization.
TEST_F(HardwareBlockTest, AFailedLoaderGivesAnEmptyBlock) {
    const auto faults = std::make_shared<internal::HipFaultState>();
    faults->fail(internal::HipOperation::GetDevice, hipErrorInvalidDevice);
    internal::setHipFaultState(faults);
    DemandTextureLoader failed;
    internal::setHipFaultState(nullptr);
    ASSERT_EQ(failed.getLastError(), LoaderError::HipError);

    DeviceContextBlock block = usedBlock();
    failed.launchPrepare(nullptr, block);
    const DeviceContextBlock empty{};
    EXPECT_EQ(std::memcmp(&block, &empty, sizeof(block)), 0);
    EXPECT_FALSE(matches(block, Backend::HardwareTextures));
    EXPECT_FALSE(matches(block, Backend::Vmm));

    // The block of a loader that works is not a reason for another error.
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));
    EXPECT_EQ(failed.processRequests(nullptr, block), 0u);
    EXPECT_EQ(failed.getLastError(), LoaderError::HipError);
    EXPECT_EQ(failed.processRequests(nullptr, own), 0u);
    EXPECT_EQ(failed.getLastError(), LoaderError::HipError);
}

// After abort() the loader returns 0 and does not examine the block: an empty block is no error.
TEST_F(HardwareBlockTest, AfterAbortProcessRequestsDoesNotExamineTheBlock) {
    const TextureHandle handle = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {handle.id}));

    loader_->abort();
    EXPECT_EQ(loader_->processRequests(nullptr, block), 0u);
    EXPECT_EQ(loader_->processRequests(nullptr, DeviceContextBlock{}), 0u);
    EXPECT_EQ(loader_->getLastError(), LoaderError::Success);
    EXPECT_EQ(loader_->getRequestCount(), 0u);
    EXPECT_EQ(loader_->getResidentTextureCount(), 0u);
}

// ============================================================================
// Texture Deduplication Tests
// ============================================================================

TEST_F(LoaderTestFixture, DeduplicateSameImageSourcePointer) {
    // Same ImageSource pointer should return the same texture ID
    auto imgSource = std::make_shared<MockImageSource>(64, 64, 4);
    
    TextureHandle handle1 = loader_->createTexture(imgSource);
    TextureHandle handle2 = loader_->createTexture(imgSource);
    
    EXPECT_TRUE(handle1.valid);
    EXPECT_TRUE(handle2.valid);
    EXPECT_EQ(handle1.id, handle2.id);  // Same texture ID
}

TEST_F(LoaderTestFixture, DeduplicateSameContentHash) {
    // Different ImageSource objects with same content hash should return same texture ID
    const unsigned long long sharedHash = 0xDEADBEEF12345678ULL;
    
    auto imgSource1 = std::make_shared<MockImageSource>(64, 64, 4, sharedHash);
    auto imgSource2 = std::make_shared<MockImageSource>(64, 64, 4, sharedHash);
    
    // Verify they are different objects
    EXPECT_NE(imgSource1.get(), imgSource2.get());
    
    // But same hash
    EXPECT_EQ(imgSource1->getHash(), imgSource2->getHash());
    
    TextureHandle handle1 = loader_->createTexture(imgSource1);
    TextureHandle handle2 = loader_->createTexture(imgSource2);
    
    EXPECT_TRUE(handle1.valid);
    EXPECT_TRUE(handle2.valid);
    EXPECT_EQ(handle1.id, handle2.id);  // Same texture ID due to content hash match
}

TEST_F(LoaderTestFixture, NoDuplicateForDifferentContentHash) {
    // Different content hashes should create different textures
    auto imgSource1 = std::make_shared<MockImageSource>(64, 64, 4, 0x1111111111111111ULL);
    auto imgSource2 = std::make_shared<MockImageSource>(64, 64, 4, 0x2222222222222222ULL);
    
    TextureHandle handle1 = loader_->createTexture(imgSource1);
    TextureHandle handle2 = loader_->createTexture(imgSource2);
    
    EXPECT_TRUE(handle1.valid);
    EXPECT_TRUE(handle2.valid);
    EXPECT_NE(handle1.id, handle2.id);  // Different texture IDs
}

TEST_F(LoaderTestFixture, NoDuplicateForZeroHash) {
    // Zero hash (default) should not trigger content-based deduplication
    auto imgSource1 = std::make_shared<MockImageSource>(64, 64, 4, 0);  // Zero hash
    auto imgSource2 = std::make_shared<MockImageSource>(64, 64, 4, 0);  // Zero hash
    
    TextureHandle handle1 = loader_->createTexture(imgSource1);
    TextureHandle handle2 = loader_->createTexture(imgSource2);
    
    EXPECT_TRUE(handle1.valid);
    EXPECT_TRUE(handle2.valid);
    EXPECT_NE(handle1.id, handle2.id);  // Different texture IDs (no dedup for zero hash)
}

TEST_F(LoaderTestFixture, DeduplicateAfterPointerCheckFails) {
    // Test that content hash check works even after pointer check fails
    const unsigned long long sharedHash = 0xCAFEBABE00000001ULL;
    
    auto imgSource1 = std::make_shared<MockImageSource>(128, 128, 4, sharedHash);
    TextureHandle handle1 = loader_->createTexture(imgSource1);
    EXPECT_TRUE(handle1.valid);
    EXPECT_EQ(handle1.id, 0u);
    
    // Create a different ImageSource with the same hash
    auto imgSource2 = std::make_shared<MockImageSource>(128, 128, 4, sharedHash);
    TextureHandle handle2 = loader_->createTexture(imgSource2);
    
    // Should reuse the first texture via content hash
    EXPECT_TRUE(handle2.valid);
    EXPECT_EQ(handle2.id, handle1.id);
    
    // Now use the same pointer again - should also work (via pointer check)
    TextureHandle handle3 = loader_->createTexture(imgSource2);
    EXPECT_TRUE(handle3.valid);
    EXPECT_EQ(handle3.id, handle1.id);
}

TEST_F(LoaderTestFixture, DeduplicateMixedImageSources) {
    // Mix of ImageSource objects with different deduplication scenarios
    const unsigned long long hash1 = 0xAAAAAAAAAAAAAAAAULL;
    const unsigned long long hash2 = 0xBBBBBBBBBBBBBBBBULL;
    
    auto srcA1 = std::make_shared<MockImageSource>(32, 32, 4, hash1);
    auto srcA2 = std::make_shared<MockImageSource>(32, 32, 4, hash1);  // Same hash as A1
    auto srcB1 = std::make_shared<MockImageSource>(32, 32, 4, hash2);
    auto srcB2 = std::make_shared<MockImageSource>(32, 32, 4, hash2);  // Same hash as B1
    auto srcC = std::make_shared<MockImageSource>(32, 32, 4, 0);       // Zero hash
    auto srcD = std::make_shared<MockImageSource>(32, 32, 4, 0);       // Zero hash (different)
    
    TextureHandle hA1 = loader_->createTexture(srcA1);
    TextureHandle hB1 = loader_->createTexture(srcB1);
    TextureHandle hC = loader_->createTexture(srcC);
    TextureHandle hD = loader_->createTexture(srcD);
    TextureHandle hA2 = loader_->createTexture(srcA2);  // Should match A1
    TextureHandle hB2 = loader_->createTexture(srcB2);  // Should match B1
    
    // All valid
    EXPECT_TRUE(hA1.valid);
    EXPECT_TRUE(hA2.valid);
    EXPECT_TRUE(hB1.valid);
    EXPECT_TRUE(hB2.valid);
    EXPECT_TRUE(hC.valid);
    EXPECT_TRUE(hD.valid);
    
    // A1 and A2 should match (same hash)
    EXPECT_EQ(hA1.id, hA2.id);
    
    // B1 and B2 should match (same hash)
    EXPECT_EQ(hB1.id, hB2.id);
    
    // A and B should be different
    EXPECT_NE(hA1.id, hB1.id);
    
    // C and D should be different (zero hash = no content dedup)
    EXPECT_NE(hC.id, hD.id);
    
    // We should have 4 unique texture IDs: A, B, C, D
    std::set<uint32_t> uniqueIds = {hA1.id, hB1.id, hC.id, hD.id};
    EXPECT_EQ(uniqueIds.size(), 4u);
}

// ============================================================================
// Error String Tests
// ============================================================================

TEST(ErrorStringTest, AllErrorCodes) {
    EXPECT_STREQ(getErrorString(LoaderError::Success), "Success");
    EXPECT_STREQ(getErrorString(LoaderError::InvalidTextureId), "Invalid texture ID");
    EXPECT_STREQ(getErrorString(LoaderError::MaxTexturesExceeded), "Maximum textures exceeded");
    EXPECT_STREQ(getErrorString(LoaderError::FileNotFound), "File not found");
    EXPECT_STREQ(getErrorString(LoaderError::ImageLoadFailed), "Image load failed");
    EXPECT_STREQ(getErrorString(LoaderError::OutOfMemory), "Out of memory");
    EXPECT_STREQ(getErrorString(LoaderError::InvalidParameter), "Invalid parameter");
    EXPECT_STREQ(getErrorString(LoaderError::HipError), "HIP error");
}

}  // namespace test
}  // namespace hip_demand
