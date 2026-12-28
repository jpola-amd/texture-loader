// SPDX-License-Identifier: MIT
#include "TestUtils.h"
#include "ImageDataTestUtils.h"
#include "TextureSamplingHarness.h"
#include <DemandLoading/Internal/HipCalls.h>
#include <ImageSource/MipMapImageSource.h>
#include <cmath>
#include <iomanip>
#include <set>
#include <tuple>

namespace hip_demand { namespace test {
namespace {

// Fixed before device execution. Normalized bytes and authored float constants
// allow 1e-6 absolute error, including exactly representable spatial/LOD weights.
constexpr float PixelTolerance = 1e-6f;
// Fractional gradient LOD may incur approximate log2 and fixed-point mip weights.
// Allow two 8-bit fractional quantizations, scaled by adjacent-level contrast.
constexpr float GradientWeightTolerance = 1.f / 128;

std::array<float, 4> components(float4 value) {
    return {value.x, value.y, value.z, value.w};
}

std::array<float, 4> sourcePixel(const TypedImageSource& source, unsigned int level, size_t pixel) {
    const auto& bytes = source.mipPixels.empty() ? source.pixels : source.mipPixels.at(level);
    std::array<float, 4> result{};
    for (size_t channel = 0; channel < 4; ++channel)
        result[channel] = source.info.format == HIP_AD_FORMAT_FLOAT
            ? internal::readChannel<float>(bytes.data() + (pixel * 4 + channel) * sizeof(float))
            : bytes.at(pixel * 4 + channel) / 255.f;
    return result;
}

void expectSample(const SamplingResult& result, const std::array<float, 4>& expected,
                  const std::array<float, 4>& tolerance = {PixelTolerance, PixelTolerance,
                                                          PixelTolerance, PixelTolerance}) {
    EXPECT_EQ(result.resident, 1u);
    const auto actual = components(result.value);
    for (size_t channel = 0; channel < 4; ++channel) {
        EXPECT_TRUE(std::isfinite(actual[channel])) << "channel=" << channel;
        EXPECT_NEAR(actual[channel], expected[channel], tolerance[channel]) << "channel=" << channel;
    }
}

SamplingInput inputFor(uint32_t id, SamplingPath path, float u, float v, float lod = 0) {
    SamplingInput input;
    input.textureId = id;
    input.path = path;
    input.u = u;
    input.v = v;
    input.lod = lod;
    return input;
}

struct NativeTexture {
    hipTextureObject_t object{};
    TextureObject* table = nullptr;
    ~NativeTexture() {
        if (table) EXPECT_EQ(hipFree(table), hipSuccess);
        if (object) EXPECT_EQ(hipDestroyTextureObject(object), hipSuccess);
    }
};

class TextureSamplingTest : public LoaderTestFixture {
protected:
    void SetUp() override {
        LoaderTestFixture::SetUp();
        if (HasFatalFailure())
            return;
        std::filesystem::path path;
        ASSERT_NO_THROW(path = samplingModulePath());
        std::cout << "Sampling module=" << path.string() << " pixel tolerance=" << PixelTolerance
                  << " fractional gradient weight tolerance=" << GradientWeightTolerance << '\n';
        ASSERT_EQ(harness_.open(path), hipSuccess) << "Required HIP sampling module could not be loaded";
    }
    void TearDown() override {
        EXPECT_EQ(harness_.close(), hipSuccess);
        EXPECT_TRUE(harness_.isClosed());
        LoaderTestFixture::TearDown();
    }
    // Registers the image, and loads its texture with loadRegistered(). Each call is a new id.
    void requestAndLoad(const std::shared_ptr<ImageSource>& source, const TextureDescriptor& desc,
                        uint32_t& handle, hipTextureObject_t& texture) {
        handle = loader_->createTexture(source, desc);
        ASSERT_NE(handle, InvalidTextureId);
        ASSERT_NO_FATAL_FAILURE(loadRegistered(handle, texture));
    }
    // One launch that samples a texture that is registered and not resident, its request pass, and the
    // launchPrepare() of the next launch. Gives the texture object of the id on the device.
    void loadRegistered(uint32_t handle, hipTextureObject_t& texture) {
        loader_->launchPrepare(nullptr, block_);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block_, Backend::HardwareTextures));
        const DeviceContext& context = hip_demand::deviceContext(block_);
        std::vector<SamplingResult> miss;
        ASSERT_EQ(harness_.sample(block_, {inputFor(handle, SamplingPath::Implicit, .5f, .5f)}, miss),
                  hipSuccess);
        ASSERT_EQ(miss.size(), 1u);
        EXPECT_EQ(miss[0].resident, 0u);
        EXPECT_EQ(components(miss[0].value), (std::array<float, 4>{1, 0, 1, 1}));
        uint32_t requests = 0;
        ASSERT_EQ(hipMemcpy(&requests, context.requestCount, sizeof(requests), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(requests, 1u);
        ASSERT_EQ(loadedByPass(*loader_, nullptr, block_), 1u);
        loader_->launchPrepare(nullptr, block_);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block_, Backend::HardwareTextures));
        ASSERT_EQ(hipMemcpy(&texture, context.textures + handle, sizeof(texture), hipMemcpyDeviceToHost),
                  hipSuccess);
        ASSERT_NE(texture, hipTextureObject_t{});
    }
    void verifyStorage(const TypedImageSource& source, hipTextureObject_t texture, bool mipmapped,
                       unsigned int levels = 0) {
        if (levels == 0)
            levels = source.info.numMipLevels;
        hipResourceDesc resource{};
        ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, texture), hipSuccess);
        ASSERT_EQ(resource.resType, mipmapped ? hipResourceTypeMipmappedArray : hipResourceTypeArray)
            << "Required authored multilevel storage is unavailable; base-only fallback is NOT a sampling pass";
        size_t expectedMemory = 0;
        for (unsigned int level = 0; level < levels; ++level) {
            SCOPED_TRACE(level);
            hipArray_t array{};
            if (mipmapped) {
                ASSERT_EQ(hipGetMipmappedArrayLevel(&array, resource.res.mipmap.mipmap, level), hipSuccess)
                    << "Every authored mip must exist in the real device allocation";
            } else {
                array = resource.res.array.array;
            }
            ASSERT_NE(array, nullptr);
            hipChannelFormatDesc channel{};
            hipExtent extent{};
            unsigned int flags = 0;
            ASSERT_EQ(hipArrayGetInfo(&channel, &extent, &flags, array), hipSuccess);
            const unsigned int width = std::max(1u, source.info.width >> level);
            const unsigned int height = std::max(1u, source.info.height >> level);
            EXPECT_EQ(extent.width, width);
            EXPECT_EQ(extent.height, height);
            EXPECT_EQ(channel.x, source.info.format == HIP_AD_FORMAT_FLOAT ? 32 : 8);
            EXPECT_EQ(channel.y, channel.x);
            EXPECT_EQ(channel.z, channel.x);
            EXPECT_EQ(channel.w, channel.x);
            const auto& expected = source.mipPixels.empty() ? source.pixels : source.mipPixels[level];
            const size_t rowBytes = expected.size() / height;
            std::vector<unsigned char> actual(expected.size());
            ASSERT_EQ(hipMemcpy2DFromArray(actual.data(), rowBytes, array, 0, 0, rowBytes, height,
                                           hipMemcpyDeviceToHost), hipSuccess);
            EXPECT_EQ(actual, expected) << "Authored storage must not be replaced by generated pixels";
            expectedMemory += expected.size();
        }
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, expectedMemory);
        if (mipmapped) {
            hipArray_t extra{};
            EXPECT_NE(hipGetMipmappedArrayLevel(&extra, resource.res.mipmap.mipmap, levels), hipSuccess)
                << "The allocation must not contain levels beyond the actual chain";
        }
    }
    TextureSamplingHarness harness_;
    // The block of the last launchPrepare() of requestAndLoad(): the block of the launch that follows.
    // A texture that a test registers after it is not in this block.
    DeviceContextBlock block_;
};

class LegacyTextureSamplingTest : public TextureSamplingTest, public testing::WithParamInterface<bool> {};


/**
 * Test case for authored mipmaps with explicit LOD and gradient sampling paths.
 * This is not working as expected on Windows. 
 * The mixing betwen the authored mipmaps and the explicit LOD sampling seems to cause incorrect results.
 * At least it is not linear as expected 
 * SWDEV-608984
 * 
 */
TEST_P(LegacyTextureSamplingTest, AuthoredMipExplicitLodAndGradient) {
    auto source = std::make_shared<TypedImageSource>(makeAuthoredMipSource(GetParam()));
    TextureDescriptor desc;
    desc.filterMode = hipFilterModeLinear;
    desc.mipmapFilterMode = hipFilterModeLinear; // Qualify current linear mode, not item 02.
    // With the linear filter and an anisotropy of 4 or more the driver sharpens the mip blend.
    desc.maxAnisotropy = 1;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
    EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0, 1, 2, 3}));
    EXPECT_EQ(source->baseColorReads, 0u);

    std::vector<SamplingInput> inputs{inputFor(handle, SamplingPath::Implicit, .5f, .5f)};
    for (float lod : {-2.f, 0.f, .25f, .5f, 1.f, 1.5f, 2.f, 2.5f, 3.f, 5.f})
        inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, lod));
    for (float lod : {0.f, .5f, 1.f, 1.5f, 2.f, 2.5f, 3.f}) {
        auto input = inputFor(handle, SamplingPath::Gradient, .5f, .5f, lod);
        input.ddx = {std::exp2(lod) / source->info.width, 0};
        input.ddy = {0, std::exp2(lod) / source->info.height};
        inputs.push_back(input);
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    hipDeviceProp_t properties{};
    ASSERT_EQ(hipGetDeviceProperties(&properties, device_), hipSuccess);
#ifdef _WIN32
    const bool allowKnownIssue = hasKnownMipBlendIssue(true, properties.gcnArchName);
#else
    const bool allowKnownIssue = hasKnownMipBlendIssue(false, properties.gcnArchName);
#endif
    bool observedKnownIssue = false;
    for (size_t index = 0; index < inputs.size(); ++index) {
        const auto& input = inputs[index];
        SCOPED_TRACE(::testing::Message() << "path=" << static_cast<int>(input.path) << " lod=" << input.lod);
        const float lod = std::clamp(input.lod, 0.f, 3.f);
        const auto lower = static_cast<unsigned int>(std::floor(lod));
        const auto upper = std::min(lower + 1, 3u);
        const float fraction = lod - lower;
        const auto first = sourcePixel(*source, lower, 0);
        const auto second = sourcePixel(*source, upper, 0);
        std::array<float, 4> expected{}, tolerance{};
        for (size_t channel = 0; channel < 4; ++channel) {
            expected[channel] = first[channel] + fraction * (second[channel] - first[channel]);
            tolerance[channel] = PixelTolerance;
            if (input.path == SamplingPath::Gradient && fraction != 0)
                tolerance[channel] += GradientWeightTolerance * std::abs(second[channel] - first[channel]);
        }
        const auto comparison = compareMipBlend(components(results[index].value), first, second,
                                                 fraction, tolerance, allowKnownIssue);
        if (comparison == MipBlendComparison::KnownIncorrect) {
            EXPECT_EQ(results[index].resident, 1u);
            observedKnownIssue = true;
        } else {
            expectSample(results[index], expected, tolerance);
        }
    }
    if (observedKnownIssue && !HasFailure()) {
        GTEST_SKIP() << "Expected incorrect behavior (upstream issue pending): Windows gfx1201 native mip "
                       "blending matches clamp(1.25 * fractional LOD - 0.125, 0, 1), e.g. LOD 0.25 "
                       "uses weight 0.1875 instead of 0.25. All samples were checked; this is not a "
                       "filtering qualification pass. A corrected runtime will pass normally.";
    }
}

TEST_P(LegacyTextureSamplingTest, SingleLevelPointWrapPreservesSpatialPixels) {
    auto source = std::make_shared<TypedImageSource>(makeBoundaryPatternSource(GetParam()));
    TextureDescriptor desc;
    desc.filterMode = hipFilterModePoint;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, false));
    EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0}));
    std::vector<SamplingInput> inputs;
    std::vector<std::array<float, 4>> expected;
    for (SamplingPath path : {SamplingPath::Implicit, SamplingPath::Lod, SamplingPath::Gradient}) {
        for (float offset : {-1.f, 0.f, 1.f}) {
            for (unsigned int y = 0; y < 4; ++y) {
                for (unsigned int x = 0; x < 4; ++x) {
                    auto input = inputFor(handle, path, (x + .5f) / 4 + offset,
                                          (y + .5f) / 4 - offset, 3);
                    input.ddx = {.5f, 0};
                    input.ddy = {0, .5f};
                    inputs.push_back(input);
                    expected.push_back(sourcePixel(*source, 0, y * 4 + x));
                }
            }
        }
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), expected.size());
    for (size_t index = 0; index < results.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "sample=" << index << " u=" << inputs[index].u << " v=" << inputs[index].v);
        expectSample(results[index], expected[index]);
    }
}

TEST_P(LegacyTextureSamplingTest, NativeExplicitLodMatchesLoaderWrapper) {
    auto source = std::make_shared<TypedImageSource>(makeAuthoredMipSource(GetParam()));
    TextureDescriptor desc;
    // The native sampler below has no anisotropy. With the linear filter and an anisotropy of 4 or more the
    // driver sharpens the mip blend at a fractional LOD.
    desc.maxAnisotropy = 1;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
    hipResourceDesc resource{};
    hipTextureDesc returned{};
    ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, texture), hipSuccess);
    ASSERT_EQ(hipGetTextureObjectTextureDesc(&returned, texture), hipSuccess);
    EXPECT_EQ(returned.mipmapFilterMode, hipFilterModeLinear);
    EXPECT_EQ(returned.filterMode, hipFilterModeLinear);
    EXPECT_EQ(returned.normalizedCoords, 1);
    EXPECT_FLOAT_EQ(returned.minMipmapLevelClamp, 0);
    EXPECT_FLOAT_EQ(returned.maxMipmapLevelClamp, 3);
    EXPECT_FLOAT_EQ(returned.mipmapLevelBias, 0);
    std::cout << "Native comparison: resource=" << resource.resType
              << " mipFilter=" << returned.mipmapFilterMode
              << " maxAnisotropy=" << returned.maxAnisotropy << '\n';

    NativeTexture native;
    hipTextureDesc sampler{};
    sampler.addressMode[0] = sampler.addressMode[1] = hipAddressModeWrap;
    sampler.filterMode = sampler.mipmapFilterMode = hipFilterModeLinear;
    sampler.normalizedCoords = 1;
    sampler.readMode = GetParam() ? hipReadModeElementType : hipReadModeNormalizedFloat;
    sampler.maxMipmapLevelClamp = 3;
    ASSERT_EQ(hipCreateTextureObject(&native.object, &resource, &sampler, nullptr), hipSuccess);
    ASSERT_EQ(hipMalloc(&native.table, sizeof(TextureObject)), hipSuccess);
    ASSERT_EQ(hipMemcpy(native.table, &native.object, sizeof(native.object), hipMemcpyHostToDevice), hipSuccess);
    DeviceContext context{};
    context.textures = native.table;
    std::vector<SamplingInput> inputs;
    for (float lod : {0.f, .25f, .5f, .75f, 1.f, 1.25f, 2.25f, 3.f})
        inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, lod));
    std::vector<SamplingResult> wrapped, direct;
    ASSERT_EQ(harness_.sample(block_, inputs, wrapped), hipSuccess);
    for (auto& input : inputs) {
        input.textureId = 0;
        input.path = SamplingPath::NativeLod;
    }
    ASSERT_EQ(harness_.sample(blockWith(context), inputs, direct), hipSuccess);
    ASSERT_EQ(direct.size(), wrapped.size());
    for (size_t i = 0; i < direct.size(); ++i) {
        expectSample(direct[i], components(wrapped[i].value));
        std::cout << "Native LOD=" << inputs[i].lod << " red=" << direct[i].value.x
                  << " wrapped red=" << wrapped[i].value.x << '\n';
    }
}

TEST_P(LegacyTextureSamplingTest, NativeMipWeightSweepDiagnostics) {
    auto source = std::make_shared<TypedImageSource>(makeAuthoredMipSource(GetParam()));
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, TextureDescriptor{}, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
    hipResourceDesc resource{};
    ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, texture), hipSuccess);

    for (auto spatial : {hipFilterModePoint, hipFilterModeLinear}) {
        for (auto mip : {hipFilterModePoint, hipFilterModeLinear}) {
            for (unsigned int anisotropy : {0u, 1u, 16u}) {
                SCOPED_TRACE(::testing::Message() << "spatial=" << spatial << " mip=" << mip
                                                 << " anisotropy=" << anisotropy);
                NativeTexture native;
                hipTextureDesc sampler{};
                sampler.addressMode[0] = sampler.addressMode[1] = hipAddressModeWrap;
                sampler.filterMode = spatial;
                sampler.mipmapFilterMode = mip;
                sampler.maxAnisotropy = anisotropy;
                sampler.normalizedCoords = 1;
                sampler.readMode = GetParam() ? hipReadModeElementType : hipReadModeNormalizedFloat;
                sampler.maxMipmapLevelClamp = 3;
                const hipError_t creation = hipCreateTextureObject(&native.object, &resource, &sampler, nullptr);
                if (creation == hipErrorNotSupported) {
                    std::cout << "LOD_CONFIG format=" << (GetParam() ? "Float" : "Byte")
                              << " spatial=" << spatial << " mip=" << mip << " aniso=" << anisotropy
                              << " unsupported=" << static_cast<int>(creation) << '\n';
                    continue;
                }
                ASSERT_EQ(creation, hipSuccess);
                ASSERT_EQ(hipMalloc(&native.table, sizeof(TextureObject)), hipSuccess);
                ASSERT_EQ(hipMemcpy(native.table, &native.object, sizeof(native.object), hipMemcpyHostToDevice), hipSuccess);
                // The context of the loader, with the table of the native texture.
                DeviceContext context = hip_demand::deviceContext(block_);
                context.textures = native.table;
                const DeviceContextBlock nativeBlock = blockWith(context);
                std::vector<SamplingResult> descriptor;
                ASSERT_EQ(harness_.sample(nativeBlock, {inputFor(0, SamplingPath::NativeSamplerWords, 0, 0)},
                                          descriptor), hipSuccess);
                ASSERT_EQ(descriptor.size(), 1u);
                std::array<uint32_t, 4> words{};
                std::memcpy(words.data(), &descriptor[0].value, sizeof(words));
                ASSERT_EQ(harness_.sample(nativeBlock, {inputFor(0, SamplingPath::NativeImageControlWord, 0, 0)},
                                          descriptor), hipSuccess);
                ASSERT_EQ(descriptor.size(), 1u);
                uint32_t imageWord5 = 0;
                std::memcpy(&imageWord5, &descriptor[0].value.x, sizeof(imageWord5));
                std::cout << "LOD_SAMPLER format=" << (GetParam() ? "Float" : "Byte")
                          << " spatial=" << spatial << " mip=" << mip << " aniso=" << anisotropy
                          << " words=" << std::hex << words[0] << ',' << words[1] << ','
                          << words[2] << ',' << words[3] << " imageWord5=" << imageWord5 << std::dec << '\n';
                std::vector<SamplingInput> inputs;
                for (SamplingPath path : {SamplingPath::NativeLod, SamplingPath::Gradient}) {
                    for (unsigned int step = 0; step <= 48; ++step) {
                        const float lod = step / 16.f;
                        auto input = inputFor(0, path, .5f, .5f, lod);
                        input.ddx = {std::exp2(lod) / source->info.width, 0};
                        input.ddy = {0, std::exp2(lod) / source->info.height};
                        inputs.push_back(input);
                    }
                }
                std::vector<SamplingResult> results;
                ASSERT_EQ(harness_.sample(nativeBlock, inputs, results), hipSuccess);
                ASSERT_EQ(results.size(), inputs.size());
                for (size_t i = 0; i < inputs.size(); ++i) {
                    const float lod = inputs[i].lod;
                    const unsigned int lower = static_cast<unsigned int>(lod);
                    const unsigned int upper = std::min(lower + 1, 3u);
                    const auto first = sourcePixel(*source, lower, 0);
                    const auto second = sourcePixel(*source, upper, 0);
                    const float fraction = lod - lower;
                    EXPECT_EQ(results[i].resident, 1u);
                    for (float channel : components(results[i].value))
                        EXPECT_TRUE(std::isfinite(channel));
                    if (fraction == 0)
                        expectSample(results[i], first);
                    const float weight = lower == upper ? 0 :
                        (results[i].value.x - first[0]) / (second[0] - first[0]);
                    std::cout << std::setprecision(9) << "LOD_SWEEP format=" << (GetParam() ? "Float" : "Byte")
                              << " spatial=" << spatial << " mip=" << mip << " aniso=" << anisotropy
                              << " path=" << (inputs[i].path == SamplingPath::NativeLod ? "Lod" : "Grad")
                              << " lod=" << lod << " red=" << results[i].value.x << " weight=" << weight
                              << " linearError=" << results[i].value.x -
                                  (first[0] + fraction * (second[0] - first[0])) << '\n';
                }
            }
        }
    }
}

std::array<float, 4> spatialPixel(const TypedImageSource& source, unsigned int level,
                                float u, float v, const TextureDescriptor& desc) {
    const int width = std::max(1u, source.info.width >> level);
    const int height = std::max(1u, source.info.height >> level);
    const auto address = [](int index, int size, hipTextureAddressMode mode) {
        return mode == hipAddressModeWrap ? (index % size + size) % size
                                         : std::clamp(index, 0, size - 1);
    };
    const auto pixel = [&](int x, int y) {
        return sourcePixel(source, level, address(y, height, desc.addressMode[1]) * width +
                                         address(x, width, desc.addressMode[0]));
    };
    if (desc.normalizedCoords) {
        u *= width;
        v *= height;
    }
    if (desc.filterMode == hipFilterModePoint)
        return pixel(static_cast<int>(std::floor(u)), static_cast<int>(std::floor(v)));
    const float x = u - .5f, y = v - .5f;
    const int ix = static_cast<int>(std::floor(x)), iy = static_cast<int>(std::floor(y));
    const float fx = x - ix, fy = y - iy;
    const auto a = pixel(ix, iy), b = pixel(ix + 1, iy);
    const auto c = pixel(ix, iy + 1), d = pixel(ix + 1, iy + 1);
    std::array<float, 4> result{};
    for (size_t channel = 0; channel < 4; ++channel)
        result[channel] = (1-fy) * ((1-fx)*a[channel] + fx*b[channel]) +
                          fy * ((1-fx)*c[channel] + fx*d[channel]);
    return result;
}

TEST_P(LegacyTextureSamplingTest, SingleLevelLinearWrapPreservesBoundaryInterpolation) {
    auto source = std::make_shared<TypedImageSource>(makeBoundaryPatternSource(GetParam()));
    TextureDescriptor desc;
    desc.filterMode = hipFilterModeLinear;
    // Isotropic filtering: the reference is one bilinear sample.
    desc.maxAnisotropy = 1;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, false));
    const std::array<std::array<float, 2>, 12> coordinates{{
        {0, .125f}, {1, .125f}, {.125f, 0}, {.125f, 1}, {0, 0}, {1, 1},
        {-.0625f, .375f}, {1.0625f, .375f}, {.375f, -.0625f}, {.375f, 1.0625f},
        {.1875f, .375f}, {.625f, .5625f}
    }};
    std::vector<SamplingInput> inputs;
    for (SamplingPath path : {SamplingPath::Implicit, SamplingPath::Lod, SamplingPath::Gradient}) {
        for (const auto& uv : coordinates) {
            auto input = inputFor(handle, path, uv[0], uv[1], 2.5f);
            input.ddx = {.5f, 0};
            input.ddy = {0, .5f};
            inputs.push_back(input);
        }
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    for (size_t index = 0; index < results.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "path=" << static_cast<int>(inputs[index].path)
                                        << " u=" << inputs[index].u << " v=" << inputs[index].v);
        expectSample(results[index], spatialPixel(*source, 0, inputs[index].u, inputs[index].v, desc));
    }
}

INSTANTIATE_TEST_SUITE_P(ByteAndFloat, LegacyTextureSamplingTest, testing::Bool(),
    [](const testing::TestParamInfo<bool>& info) { return info.param ? "Float" : "Byte"; });

using FilterModes = std::tuple<hipTextureFilterMode, hipTextureFilterMode>;

class MipFilteringTest : public TextureSamplingTest, public testing::WithParamInterface<FilterModes> {
protected:
    void SetUp() override {
        faults_ = std::make_shared<internal::HipFaultState>();
        internal::setHipFaultState(faults_);
        TextureSamplingTest::SetUp();
        internal::setHipFaultState(nullptr);
        if (HasFatalFailure())
            return;
        hipDeviceProp_t properties{};
        ASSERT_EQ(hipGetDeviceProperties(&properties, device_), hipSuccess);
#ifdef _WIN32
        allowKnownIssue_ = hasKnownMipBlendIssue(true, properties.gcnArchName);
#else
        allowKnownIssue_ = hasKnownMipBlendIssue(false, properties.gcnArchName);
#endif
    }
    TextureDescriptor descriptor() const {
        TextureDescriptor desc;
        desc.filterMode = std::get<0>(GetParam());
        desc.mipmapFilterMode = std::get<1>(GetParam());
        desc.sRGB = false;
        // The references of this fixture are isotropic. With the linear filter and an anisotropy of 4 or
        // more the driver also sharpens the mip blend.
        desc.maxAnisotropy = 1;
        return desc;
    }
    void verifySampler(hipTextureObject_t texture, const TextureDescriptor& desc, unsigned int levels,
                       bool mipmapped = true) {
        hipTextureDesc returned{};
        ASSERT_EQ(hipGetTextureObjectTextureDesc(&returned, texture), hipSuccess);
        EXPECT_EQ(returned.filterMode, desc.filterMode);
        EXPECT_EQ(returned.addressMode[0], desc.addressMode[0]);
        EXPECT_EQ(returned.addressMode[1], desc.addressMode[1]);
        EXPECT_EQ(returned.normalizedCoords, desc.normalizedCoords ? 1 : 0);
        EXPECT_EQ(returned.readMode, hipReadModeElementType);
        EXPECT_EQ(returned.sRGB, 0);
        EXPECT_EQ(returned.maxAnisotropy, desc.maxAnisotropy);
        EXPECT_FLOAT_EQ(returned.mipmapLevelBias, 0);
        if (mipmapped) {
            EXPECT_EQ(returned.mipmapFilterMode, desc.mipmapFilterMode);
            EXPECT_FLOAT_EQ(returned.minMipmapLevelClamp, 0);
            EXPECT_FLOAT_EQ(returned.maxMipmapLevelClamp, float(levels - 1));
        }
    }
    void checkSamples(const TypedImageSource& source, const TextureDescriptor& desc,
                      const std::vector<SamplingInput>& inputs, const std::vector<SamplingResult>& results,
                      unsigned int levels = 5) {
        ASSERT_EQ(results.size(), inputs.size());
        float maxError = 0;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = inputs[i];
            SCOPED_TRACE(testing::Message() << "sample=" << i << " size=" << source.info.width << "x"
                << source.info.height << " path=" << static_cast<int>(input.path) << " lod=" << input.lod
                << " uv=" << input.u << "," << input.v);
            const float lod = std::clamp(input.lod, 0.f, float(levels - 1));
            const bool point = desc.mipmapFilterMode == hipFilterModePoint;
            const auto lower = static_cast<unsigned int>(std::floor(lod + (point ? .5f : 0)));
            const auto upper = point ? lower : std::min(lower + 1, levels - 1);
            const float fraction = point ? 0 : lod - lower;
            const auto first = spatialPixel(source, lower, input.u, input.v, desc);
            const auto second = spatialPixel(source, upper, input.u, input.v, desc);
            std::array<float, 4> expected{}, tolerance{};
            const auto actual = components(results[i].value);
            for (size_t c = 0; c < 4; ++c) {
                expected[c] = first[c] + fraction * (second[c] - first[c]);
                tolerance[c] = PixelTolerance;
                if (input.path == SamplingPath::Gradient && fraction != 0)
                    tolerance[c] += GradientWeightTolerance * std::abs(second[c] - first[c]);
                maxError = std::max(maxError, std::abs(actual[c] - expected[c]));
            }
            // Known native Windows gfx1201 linear-mip defect (SWDEV-608984).
            // As in the legacy mip test, only the measured curve is eligible;
            // unexpected errors still fail and a corrected runtime passes.
            const auto comparison = point ? MipBlendComparison::Unexpected :
                compareMipBlend(actual, first, second, fraction, tolerance, allowKnownIssue_);
            if (comparison == MipBlendComparison::KnownIncorrect) {
                EXPECT_EQ(results[i].resident, 1u);
                observedKnownIssue_ = true;
            } else {
                expectSample(results[i], expected, tolerance);
            }
        }
        std::cout << "Mip filtering samples=" << inputs.size() << " size=" << source.info.width << "x"
                  << source.info.height << " spatial=" << desc.filterMode << " mip=" << desc.mipmapFilterMode
                  << " max absolute channel error=" << maxError << '\n';
    }
    void reportKnownIssue() {
        if (observedKnownIssue_ && !HasFailure()) {
            GTEST_SKIP() << "Expected incorrect behavior (upstream issue pending, SWDEV-608984): Windows "
                           "gfx1201 native linear-mip blending matches clamp(1.25 * fractional LOD - "
                           "0.125, 0, 1), e.g. LOD 0.25 uses weight 0.1875 instead of 0.25. All samples "
                           "were checked; this is not a filtering qualification pass.";
        }
    }
    std::shared_ptr<internal::HipFaultState> faults_;
    bool allowKnownIssue_ = false;
    bool observedKnownIssue_ = false;
};

// A byte image with one level in a MipMapImageSource. The texture has the levels of the wrapper, and
// the spatial filter and the mip filter are independent on them. The loader builds no level.
TEST_P(MipFilteringTest, GeneratedByteRoundingKeepsSpatialAndMipModesIndependent) {
    auto source = std::make_shared<TypedImageSource>(makeBoundaryPatternSource(false));
    // The reference: the levels of a second wrapper, around a copy of the source.
    TypedImageSource reference = *source;
    {
        MipMapImageSource wrapper(std::make_shared<TypedImageSource>(*source));
        TextureInfo info;
        wrapper.open(&info);
        ASSERT_EQ(info.numMipLevels, 3u);
        reference.info.numMipLevels = info.numMipLevels;
        for (unsigned int level = 0; level < info.numMipLevels; ++level) {
            const unsigned int side = 4u >> level;
            std::vector<unsigned char> pixels(side * side * 4);
            ASSERT_TRUE(wrapper.readMipLevel(reinterpret_cast<char*>(pixels.data()), level, side, side));
            reference.mipPixels.push_back(pixels);
        }
    }
    const auto desc = descriptor();
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(createMipMapImageSource(source), desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(reference, texture, true));
    const bool point = desc.mipmapFilterMode == hipFilterModePoint;
    // Half-way linear weights are exact and distinct from the known quarter-LOD
    // runtime defect covered by the existing qualification tests below.
    const std::vector<float> lods = point ? std::vector<float>{0, .25f, .75f, 1, 1.25f, 1.75f, 2}
                                          : std::vector<float>{0, .5f, 1, 1.5f, 2};
    std::vector<SamplingInput> inputs;
    std::vector<std::array<float, 4>> expected;
    for (float lod : lods) {
        for (float u : {-.125f, .1875f, .5f, .875f, 1.125f}) {
            for (float v : {.25f, .5625f}) {
                inputs.push_back(inputFor(handle, SamplingPath::Lod, u, v, lod));
                const auto lower = static_cast<unsigned int>(std::floor(lod + (point ? .5f : 0)));
                const auto upper = point ? lower : std::min(lower + 1, reference.info.numMipLevels - 1);
                const float fraction = point ? 0 : lod - lower;
                const auto first = spatialPixel(reference, lower, u, v, desc);
                const auto second = spatialPixel(reference, upper, u, v, desc);
                std::array<float, 4> value{};
                for (unsigned int c = 0; c < 4; ++c)
                    value[c] = first[c] + fraction * (second[c] - first[c]);
                expected.push_back(value);
            }
        }
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), expected.size());
    for (size_t i = 0; i < results.size(); ++i) {
        SCOPED_TRACE(i);
        expectSample(results[i], expected[i]);
    }
    EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0}));
}

// The source has the full chain of 16 x 16 (5 levels), one level, or a part of the chain (3 levels).
// The texture has exactly the levels of the source, also after an unload and a new load.
TEST_P(MipFilteringTest, AuthoredChainSamplerStateAndReload) {
    for (unsigned int levels : {5u, 1u, 3u}) {
        auto source = std::make_shared<TypedImageSource>(makeFilteringMipSource());
        source->info.numMipLevels = levels;
        source->mipPixels.resize(levels);
        auto desc = descriptor();
        desc.addressMode[1] = hipAddressModeClamp;
        const bool mipmapped = levels > 1;
        // The test registers the image one time. Each pass requests that id again, after the unload
        // of the pass before.
        const uint32_t handle = loader_->createTexture(source, desc);
        ASSERT_NE(handle, InvalidTextureId);
        for (unsigned int pass = 0; pass < 3; ++pass) {
            SCOPED_TRACE(testing::Message() << "levels=" << levels << " pass=" << pass);
            hipTextureObject_t texture{};
            ASSERT_NO_FATAL_FAILURE(loadRegistered(handle, texture));
            ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, mipmapped, levels));
            ASSERT_NO_FATAL_FAILURE(verifySampler(texture, desc, levels, mipmapped));
            std::vector<SamplingInput> inputs;
            for (unsigned int level = 0; level < levels; ++level)
                inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, float(level)));
            inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, -2));
            inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, 6));
            std::vector<SamplingResult> results;
            ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
            ASSERT_NO_FATAL_FAILURE(checkSamples(*source, desc, inputs, results, levels));
            std::vector<unsigned int> expectedReads;
            for (unsigned int repeat = 0; repeat <= pass; ++repeat)
                for (unsigned int level = 0; level < levels; ++level)
                    expectedReads.push_back(level);
            EXPECT_EQ(source->readLevels, expectedReads);
            EXPECT_EQ(source->baseColorReads, 0u);
            loader_->unloadTexture(handle);
            EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
            EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
        }
    }
}

TEST_P(MipFilteringTest, ExplicitSelectionTransitionsAndClamps) {
    auto source = std::make_shared<TypedImageSource>(makeFilteringMipSource());
    const auto desc = descriptor();
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
    std::vector<SamplingInput> inputs;
    for (float lod : {-2.f, 0.f, 4.f, 6.f})
        inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, lod));
    for (unsigned int level = 0; level < 4; ++level)
        for (float fraction : {0.f, .25f, .5f - 1.f/64, .5f + 1.f/64, .75f, 1.f - 1.f/64})
            inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, level + fraction));
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    checkSamples(*source, desc, inputs, results);
    reportKnownIssue();
}

TEST_P(MipFilteringTest, HalfwayTiesAreCharacterizedSeparately) {
    auto source = std::make_shared<TypedImageSource>(makeFilteringMipSource());
    const auto desc = descriptor();
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
    std::vector<SamplingInput> inputs;
    for (unsigned int level = 0; level < 4; ++level)
        inputs.push_back(inputFor(handle, SamplingPath::Lod, .5f, .5f, level + .5f));
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    if (desc.mipmapFilterMode == hipFilterModeLinear) {
        checkSamples(*source, desc, inputs, results);
    } else {
        ASSERT_EQ(results.size(), inputs.size());
        for (size_t i = 0; i < results.size(); ++i) {
            const auto actual = components(results[i].value);
            const auto lower = sourcePixel(*source, static_cast<unsigned int>(i), 0);
            const auto upper = sourcePixel(*source, static_cast<unsigned int>(i + 1), 0);
            const auto matches = [&](const std::array<float, 4>& expected) {
                for (size_t c = 0; c < 4; ++c)
                    if (!std::isfinite(actual[c]) || std::abs(actual[c] - expected[c]) > PixelTolerance)
                        return false;
                return true;
            };
            EXPECT_EQ(results[i].resident, 1u);
            EXPECT_TRUE(matches(lower) || matches(upper)) << "A point tie must never blend levels";
            std::cout << "Point tie lod=" << inputs[i].lod << " selected="
                      << (matches(lower) ? "lower" : matches(upper) ? "upper" : "neither") << '\n';
        }
    }
}

TEST_P(MipFilteringTest, NonconstantSpatialAndMipModesAreIndependent) {
    for (auto address : {hipAddressModeWrap, hipAddressModeClamp}) {
        auto source = std::make_shared<TypedImageSource>(makeFilteringMipSource(16, 16, true));
        auto desc = descriptor();
        desc.addressMode[0] = desc.addressMode[1] = address;
        uint32_t handle = InvalidTextureId;
        hipTextureObject_t texture{};
        ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
        ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
        ASSERT_NO_FATAL_FAILURE(verifySampler(texture, desc, 5));
        std::vector<SamplingInput> inputs;
        for (float lod : {0.f, .25f, .75f, 1.f, 1.25f, 1.75f, 2.f, 2.25f, 2.75f, 3.f, 4.f})
            for (const auto& uv : {std::array<float, 2>{0, 0}, {1, 1}, {-.03125f, .375f},
                                   {1.03125f, .375f}, {.1875f, .375f}, {.375f, .1875f}})
                inputs.push_back(inputFor(handle, SamplingPath::Lod, uv[0], uv[1], lod));
        std::vector<SamplingResult> results;
        ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
        checkSamples(*source, desc, inputs, results);
        loader_->unloadTexture(handle);
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
    }
    reportKnownIssue();
}

TEST_P(MipFilteringTest, IsotropicGradientsMatchOriginalLodAcrossShapesAndAxes) {
    for (const auto& dimensions : {std::array<unsigned int, 2>{16, 16}, {19, 19}, {16, 8}, {19, 11},
                                   {16, 1}, {1, 16}, {19, 1}, {1, 19}}) {
        auto source = std::make_shared<TypedImageSource>(makeFilteringMipSource(dimensions[0], dimensions[1]));
        const auto desc = descriptor();
        uint32_t handle = InvalidTextureId;
        hipTextureObject_t texture{};
        ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
        ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
        for (unsigned int orientation = 0; orientation < 4; ++orientation) {
            SCOPED_TRACE(testing::Message() << "derivative orientation=" << orientation);
            std::vector<SamplingInput> inputs;
            for (float lod : {-2.f, 0.f, .25f, .75f, 1.f, 1.25f, 1.75f, 2.f, 2.25f,
                               2.75f, 3.f, 3.25f, 3.75f, 4.f, 6.f}) {
                for (const auto& uv : {std::array<float, 2>{0, 0}, {1, 1}, {-.125f, 1.125f}}) {
                    auto input = inputFor(handle, SamplingPath::Gradient, uv[0], uv[1], lod);
                    const float rho = std::exp2(lod);
                    input.ddx = {rho / dimensions[0], 0};
                    input.ddy = {0, rho / dimensions[1]};
                    if (orientation & 1)
                        std::swap(input.ddx, input.ddy);
                    if (orientation & 2) {
                        input.ddx.x = -input.ddx.x;
                        input.ddx.y = -input.ddx.y;
                        input.ddy.x = -input.ddy.x;
                        input.ddy.y = -input.ddy.y;
                    }
                    inputs.push_back(input);
                    input.path = SamplingPath::Lod;
                    inputs.push_back(input);
                }
            }
            std::vector<SamplingResult> results;
            ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
            checkSamples(*source, desc, inputs, results);
            ASSERT_EQ(results.size(), inputs.size());
            for (size_t i = 0; i < results.size(); i += 2) {
                const float lod = std::clamp(inputs[i].lod, 0.f, 4.f);
                const auto lower = static_cast<unsigned int>(std::floor(lod));
                const auto first = sourcePixel(*source, lower, 0);
                const auto second = sourcePixel(*source, std::min(lower + 1, 4u), 0);
                std::array<float, 4> tolerance{};
                for (size_t c = 0; c < 4; ++c)
                    tolerance[c] = PixelTolerance +
                        (desc.mipmapFilterMode == hipFilterModeLinear && lod != lower
                            ? GradientWeightTolerance * std::abs(second[c] - first[c]) : 0);
                expectSample(results[i], components(results[i + 1].value), tolerance);
            }
        }
        loader_->unloadTexture(handle);
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
    }
    reportKnownIssue();
}

// A source with one level gives a plain array with one level, for a 16 x 16 image and for a 1 x 1
// image. Each LOD and each gradient then reads level 0. That is not the fallback of a device that
// has no mipmapped arrays.
TEST_P(MipFilteringTest, IntentionalSingleLevelIsNotMipCapabilityFallback) {
    for (bool singleton : {false, true}) {
        for (bool normalized : {false, true}) {
            auto source = std::make_shared<TypedImageSource>(
                makeFilteringMipSource(singleton ? 1 : 16, singleton ? 1 : 16, true));
            source->info.numMipLevels = 1;
            source->mipPixels.resize(1);
            auto desc = descriptor();
            desc.normalizedCoords = normalized;
            desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
            uint32_t handle = InvalidTextureId;
            hipTextureObject_t texture{};
            ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
            ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, false, 1));
            ASSERT_NO_FATAL_FAILURE(verifySampler(texture, desc, 1, false));
            EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0}));
            std::vector<SamplingInput> inputs;
            for (SamplingPath path : {SamplingPath::Lod, SamplingPath::Gradient})
                for (float lod : {-2.f, 0.f, .25f, .75f, 4.f, 8.f}) {
                    auto input = inputFor(handle, path, .375f, .1875f, lod);
                    input.ddx = {4, 0};
                    input.ddy = {0, 4};
                    inputs.push_back(input);
                }
            std::vector<SamplingResult> results;
            ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
            checkSamples(*source, desc, inputs, results, 1);
            loader_->unloadTexture(handle);
            EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
        }
    }
}

TEST_P(MipFilteringTest, FailedMultilevelLoadNeverPublishesAndRetryRetainsMode) {
    using internal::HipOperation;
    for (const auto& fault : {std::pair<HipOperation, size_t>{HipOperation::AllocateMipmapped, 1},
                              {HipOperation::Upload, 1}, {HipOperation::Upload, 3},
                              {HipOperation::Upload, 5}, {HipOperation::CreateSampler, 1}}) {
        SCOPED_TRACE(testing::Message() << "operation=" << static_cast<int>(fault.first)
                                      << " invocation=" << fault.second);
        auto source = std::make_shared<TypedImageSource>(makeFilteringMipSource());
        const auto desc = descriptor();
        auto handle = loader_->createTexture(source, desc);
        ASSERT_NE(handle, InvalidTextureId);
        const auto error = fault.first == HipOperation::AllocateMipmapped ? hipErrorOutOfMemory
                                                                         : hipErrorNotSupported;
        faults_->fail(fault.first, error, fault.second);
        loader_->launchPrepare(nullptr, block_);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        std::vector<SamplingResult> results;
        const auto miss = inputFor(handle, SamplingPath::Gradient, .5f, .5f, 2);
        ASSERT_EQ(harness_.sample(block_, {miss}, results), hipSuccess);
        ASSERT_EQ(results.size(), 1u);
        EXPECT_EQ(results[0].resident, 0u);
        // The pass has one texture, so the HIP error of its load throws. The text has the HIP error.
        const std::string text = thrownText<std::runtime_error>(
            [&] { loader_->processRequests(nullptr, block_); });
        EXPECT_TRUE(namesHipError(text, error)) << text;
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
        EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
        const auto records = faults_->records();
        EXPECT_TRUE(std::any_of(records.begin(), records.end(), [&](const internal::HipCallRecord& record) {
            return record.operation == fault.first && record.error == error && record.injected;
        }));
        loader_->launchPrepare(nullptr, block_);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        hipTextureObject_t texture{};
        ASSERT_EQ(hipMemcpy(&texture, hip_demand::deviceContext(block_).textures + handle, sizeof(texture),
                            hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(texture, hipTextureObject_t{});
        // The retry: the next request for the same id loads it.
        ASSERT_NO_FATAL_FAILURE(loadRegistered(handle, texture));
        ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, true));
        ASSERT_NO_FATAL_FAILURE(verifySampler(texture, desc, 5));
        const auto input = inputFor(handle, SamplingPath::Lod, .5f, .5f,
                                    desc.mipmapFilterMode == hipFilterModePoint ? .75f : 2.f);
        ASSERT_EQ(harness_.sample(block_, {input}, results), hipSuccess);
        checkSamples(*source, desc, {input}, results);
        loader_->unloadTexture(handle);
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
    }
}

INSTANTIATE_TEST_SUITE_P(SpatialAndMip, MipFilteringTest,
    testing::Combine(testing::Values(hipFilterModePoint, hipFilterModeLinear),
                     testing::Values(hipFilterModePoint, hipFilterModeLinear)),
    [](const testing::TestParamInfo<FilterModes>& info) {
        return std::string(std::get<0>(info.param) == hipFilterModePoint ? "SpatialPoint" : "SpatialLinear") +
               (std::get<1>(info.param) == hipFilterModePoint ? "MipPoint" : "MipLinear");
    });

class SamplingHarnessDeviceTest : public HipTestFixture {};

TEST_F(SamplingHarnessDeviceTest, SuccessfulCleanupAndReopen) {
    TextureSamplingHarness harness;
    std::filesystem::path module;
    ASSERT_NO_THROW(module = samplingModulePath());
    for (unsigned int pass = 0; pass < 2; ++pass) {
        ASSERT_EQ(harness.open(module), hipSuccess);
        EXPECT_FALSE(harness.isClosed());
        std::vector<SamplingInput> inputs;
        for (SamplingPath path : {SamplingPath::Implicit, SamplingPath::Lod, SamplingPath::Gradient,
                                  SamplingPath::RecordRequest}) {
            auto input = inputFor(UINT32_MAX, path, .5f, .5f);
            input.defaultColor = {-2, .25f, 7, .5f};
            inputs.push_back(input);
        }
        std::vector<SamplingResult> results;
        ASSERT_EQ(harness.sample(DeviceContextBlock{}, inputs, results), hipSuccess);
        ASSERT_EQ(results.size(), inputs.size());
        for (size_t i = 0; i < results.size(); ++i) {
            SCOPED_TRACE(testing::Message() << "path=" << static_cast<int>(inputs[i].path));
            if (inputs[i].path == SamplingPath::RecordRequest) {
                // No lookup: the kernel returns its start values.
                EXPECT_EQ(results[i].resident, 0u);
                EXPECT_EQ(components(results[i].value), (std::array<float, 4>{-2, .25f, 7, .5f}));
                continue;
            }
            // An empty block holds an empty context. Each id is then an id that no texture has: zero and resident.
            EXPECT_EQ(results[i].resident, 1u);
            EXPECT_EQ(components(results[i].value), (std::array<float, 4>{0, 0, 0, 0}));
        }
        ASSERT_EQ(harness.close(), hipSuccess);
        EXPECT_TRUE(harness.isClosed());
        EXPECT_EQ(harness.close(), hipSuccess);
    }
}

TEST_F(SamplingHarnessDeviceTest, PartialSetupFailureRollsBackAndNextLaunchSucceeds) {
    TextureSamplingHarness harness;
    std::filesystem::path module;
    ASSERT_NO_THROW(module = samplingModulePath());
    // Symbol lookup follows module/stream/buffer acquisition, exercising partial setup rollback.
    EXPECT_NE(harness.open(module, "deliberatelyMissingSamplingEntryPoint"), hipSuccess);
    EXPECT_TRUE(harness.isClosed());
    EXPECT_NE(harness.open(module.parent_path() / "deliberately-missing-sampling-module.co"), hipSuccess);
    EXPECT_TRUE(harness.isClosed());
    ASSERT_EQ(harness.open(module), hipSuccess);
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness.sample(DeviceContextBlock{}, {SamplingInput{}}, results), hipSuccess);
    ASSERT_EQ(results.size(), 1u);
    // An empty block holds an empty context: the id is an id that no texture has, so the lookup gives zero
    // and resident.
    EXPECT_EQ(results[0].resident, 1u);
    EXPECT_EQ(components(results[0].value), (std::array<float, 4>{0, 0, 0, 0}));
    EXPECT_EQ(harness.close(), hipSuccess);
    EXPECT_TRUE(harness.isClosed());
}

TEST_F(SamplingHarnessDeviceTest, InvalidBatchDoesNotMutateOutputAndFixtureRemainsUsable) {
    TextureSamplingHarness harness;
    std::filesystem::path module;
    ASSERT_NO_THROW(module = samplingModulePath());
    ASSERT_EQ(harness.open(module), hipSuccess);
    std::vector<SamplingResult> results(1);
    results[0].resident = 123;
    EXPECT_EQ(harness.sample(DeviceContextBlock{}, {}, results), hipErrorInvalidValue);
    EXPECT_EQ(harness.sample(DeviceContextBlock{}, std::vector<SamplingInput>(TextureSamplingHarness::MaxSamples + 1),
                             results), hipErrorInvalidValue);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].resident, 123u);
    ASSERT_EQ(harness.sample(DeviceContextBlock{}, std::vector<SamplingInput>(TextureSamplingHarness::MaxSamples),
                             results), hipSuccess);
    ASSERT_EQ(results.size(), TextureSamplingHarness::MaxSamples);
    // An empty block holds an empty context: each id is an id that no texture has, so each lookup gives zero
    // and resident.
    // The harness fills the output with 0xff before the launch, so these values are those of the kernel.
    for (const auto& result : results) {
        EXPECT_EQ(result.resident, 1u);
        EXPECT_EQ(components(result.value), (std::array<float, 4>{0, 0, 0, 0}));
    }
    ASSERT_EQ(harness.close(), hipSuccess);
    EXPECT_EQ(harness.sample(DeviceContextBlock{}, {SamplingInput{}}, results), hipErrorInvalidValue);
    EXPECT_TRUE(harness.isClosed());
}

uint32_t readRequestCount(const DeviceContext& context) {
    uint32_t requests = 0;
    EXPECT_EQ(hipMemcpy(&requests, context.requestCount, sizeof(requests), hipMemcpyDeviceToHost), hipSuccess);
    return requests;
}

TEST_F(TextureSamplingTest, OtkStyleEntryPointsMatchLegacySampling) {
    auto source = std::make_shared<TypedImageSource>(makeAuthoredMipSource(false));
    TextureDescriptor desc;
    desc.filterMode = hipFilterModePoint;
    desc.mipmapFilterMode = hipFilterModePoint;
    desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    DeviceContextBlock block;
    const DeviceContext& context = hip_demand::deviceContext(block);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));

    const std::vector<std::pair<SamplingPath, SamplingPath>> pairs{
        {SamplingPath::Implicit, SamplingPath::OtkImplicit},
        {SamplingPath::Lod, SamplingPath::OtkLod},
        {SamplingPath::Gradient, SamplingPath::OtkGradient}};
    for (const auto& [legacyPath, otkPath] : pairs) {
        for (unsigned int level = 0; level < source->info.numMipLevels; ++level) {
            SCOPED_TRACE(::testing::Message() << "path=" << static_cast<int>(otkPath) << " level=" << level);
            const float gradient = std::ldexp(1.f, static_cast<int>(level)) / source->info.width;
            SamplingInput legacy = inputFor(handle, legacyPath, .25f, .75f, static_cast<float>(level));
            legacy.ddx = make_float2(gradient, 0);
            legacy.ddy = make_float2(0, gradient);
            SamplingInput otk = legacy;
            otk.path = otkPath;
            std::vector<SamplingResult> results;
            ASSERT_EQ(harness_.sample(block, {legacy, otk}, results), hipSuccess);
            ASSERT_EQ(results.size(), 2u);
            EXPECT_EQ(results[1].resident, 1u);
            EXPECT_EQ(components(results[1].value), components(results[0].value));
            if (legacyPath != SamplingPath::Implicit)
                expectSample(results[1], sourcePixel(*source, level, 0));
        }
    }
    EXPECT_EQ(readRequestCount(context), 0u);
}

TEST_F(TextureSamplingTest, PagingMapOrRequestPublishesSamplerOnlyWhileResident) {
    auto source = std::make_shared<TypedImageSource>(makeAuthoredMipSource(true));
    TextureDescriptor desc;
    desc.addressMode[0] = hipAddressModeClamp;
    desc.mipmapFilterMode = hipFilterModeLinear;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    // The block of the last launchPrepare() of requestAndLoad().
    DeviceContextBlock block = block_;
    const DeviceContext& context = hip_demand::deviceContext(block);
    ASSERT_NE(context.samplers, nullptr);

    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block, {inputFor(handle, SamplingPath::PagingSampler, 0, 0),
                                        inputFor(handle, SamplingPath::PagingSamplerDesc, 0, 0)},
                              results), hipSuccess);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].resident, 1u);
    EXPECT_EQ(components(results[0].value),
              (std::array<float, 4>{8.f, 8.f, static_cast<float>(source->info.numMipLevels), 0.f}));
    EXPECT_EQ(results[1].resident, 1u);
    // The descriptor keeps the default maxAnisotropy, which is 16.
    EXPECT_EQ(components(results[1].value),
              (std::array<float, 4>{16.f, static_cast<float>(hipAddressModeClamp), 1.f, 1.f}));
    EXPECT_EQ(readRequestCount(context), 0u);

    // A non-resident sampler page records one request; out-of-range pages record none.
    auto other = std::make_shared<TypedImageSource>(makeAuthoredMipSource(false));
    const uint32_t pending = loader_->createTexture(other, TextureDescriptor{});
    ASSERT_NE(pending, InvalidTextureId);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_EQ(harness_.sample(block, {inputFor(pending, SamplingPath::PagingSampler, 0, 0),
                                        inputFor(context.maxTextures, SamplingPath::PagingSampler, 0, 0)},
                              results), hipSuccess);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].resident, 0u);
    EXPECT_EQ(results[1].resident, 0u);
    EXPECT_EQ(readRequestCount(context), 1u);
    uint32_t requested = UINT32_MAX;
    ASSERT_EQ(hipMemcpy(&requested, context.requests, sizeof(requested), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(requested, pending);

    // Unloading retires the published sampler with the texture.
    loader_->unloadTexture(handle);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_EQ(harness_.sample(block, {inputFor(handle, SamplingPath::PagingSampler, 0, 0),
                                        inputFor(handle, SamplingPath::OtkGradient, .5f, .5f)},
                              results), hipSuccess);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0].resident, 0u);
    EXPECT_EQ(results[1].resident, 0u);
    EXPECT_EQ(components(results[1].value), (std::array<float, 4>{1, 0, 1, 0}));
    TextureSampler cleared{};
    ASSERT_EQ(hipMemcpy(&cleared, context.samplers + handle, sizeof(cleared), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_EQ(cleared.texture, 0u);
    EXPECT_EQ(cleared.desc.isInitialized, 0u);
}

// The lookups of TextureSampling.h: the five that return bool, and the OptiX Toolkit-style templates of four of
// them. tex2DGradLinearMip has no template. Arnold calls Cubic and LinearMip.
constexpr std::array<SamplingPath, 9> LookupPaths{
    SamplingPath::Implicit,    SamplingPath::Lod,    SamplingPath::Gradient,    SamplingPath::Cubic,
    SamplingPath::LinearMip,   SamplingPath::OtkImplicit, SamplingPath::OtkLod, SamplingPath::OtkGradient,
    SamplingPath::OtkCubic};

bool isTemplatePath(SamplingPath path) {
    return path == SamplingPath::OtkImplicit || path == SamplingPath::OtkLod ||
           path == SamplingPath::OtkGradient || path == SamplingPath::OtkCubic;
}

// The default color of the caller in the tests below. No texel and no rule of the sampler gives it.
constexpr std::array<float, 4> CallerDefault{-2, .125f, 9, .5f};

SamplingInput lookupInput(uint32_t id, SamplingPath path) {
    SamplingInput input = inputFor(id, path, .5f, .5f);
    // lod is the filter mode of the cubic lookups (2 is bicubic), and the anisotropy of LinearMip.
    if (path == SamplingPath::Cubic || path == SamplingPath::OtkCubic)
        input.lod = 2;
    else if (path == SamplingPath::LinearMip)
        input.lod = 1;
    input.ddx = make_float2(.25f, 0);
    input.ddy = make_float2(0, .25f);
    input.defaultColor = make_float4(CallerDefault[0], CallerDefault[1], CallerDefault[2], CallerDefault[3]);
    return input;
}

// Values in the request list that no kernel writes. A request changes the first of them.
constexpr std::array<uint32_t, 8> RequestCanary{17, 18, 19, 20, 21, 22, 23, 24};

// A launch puts each id that it asks for once in the request list, whatever the number of waves that ask for
// it, and the next launch puts it there again. With one entry for each wave, the waves of a texture that many
// pixels sample can fill the list before the other textures of the launch have one.
TEST_F(TextureSamplingTest, EachTextureTakesOneRequestPerLaunch) {
    const uint32_t many = loader_->createTexture(std::make_shared<TypedImageSource>(makeAuthoredMipSource(false)),
                                                 TextureDescriptor{});
    const uint32_t one = loader_->createTexture(std::make_shared<TypedImageSource>(makeAuthoredMipSource(false)),
                                                TextureDescriptor{});
    ASSERT_NE(many, InvalidTextureId);
    ASSERT_NE(one, InvalidTextureId);
    std::vector<SamplingInput> inputs(TextureSamplingHarness::MaxSamples - 1, lookupInput(many, SamplingPath::Implicit));
    inputs.push_back(lookupInput(one, SamplingPath::Implicit));

    DeviceContextBlock block;
    std::vector<SamplingResult> results;
    for (int launch = 0; launch < 2; ++launch) {
        SCOPED_TRACE(testing::Message() << "launch=" << launch);
        loader_->launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
        const DeviceContext& context = hip_demand::deviceContext(block);
        ASSERT_EQ(readRequestCount(context), 2u);
        std::array<uint32_t, 2> requests{};
        ASSERT_EQ(hipMemcpy(requests.data(), context.requests, sizeof(requests), hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(std::set<uint32_t>(requests.begin(), requests.end()), (std::set<uint32_t>{many, one}));
    }
}

void writeRequestCanary(const DeviceContext& context) {
    ASSERT_EQ(hipMemcpy(context.requests, RequestCanary.data(), sizeof(RequestCanary), hipMemcpyHostToDevice),
              hipSuccess);
}

struct RequestState {
    uint32_t count = UINT32_MAX;
    uint32_t overflow = UINT32_MAX;
    std::array<uint32_t, 8> requests{};
};

void readRequestState(const DeviceContext& context, RequestState& state) {
    ASSERT_EQ(hipMemcpy(&state.count, context.requestCount, sizeof(state.count), hipMemcpyDeviceToHost), hipSuccess);
    ASSERT_EQ(hipMemcpy(&state.overflow, context.requestOverflow, sizeof(state.overflow), hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(state.requests.data(), context.requests, sizeof(state.requests), hipMemcpyDeviceToHost),
              hipSuccess);
}

void expectNoRequest(const DeviceContext& context) {
    RequestState state;
    ASSERT_NO_FATAL_FAILURE(readRequestState(context, state));
    EXPECT_EQ(state.count, 0u);
    EXPECT_EQ(state.overflow, 0u);
    EXPECT_EQ(state.requests, RequestCanary) << "The list of requests changed";
}

// The address that the path PagingAddress returns as bits in x and y.
uint64_t pagingAddress(const SamplingResult& result) {
    uint32_t low = 0, high = 0;
    std::memcpy(&low, &result.value.x, sizeof(low));
    std::memcpy(&high, &result.value.y, sizeof(high));
    return (static_cast<uint64_t>(high) << 32) | low;
}

// A 4 x 4 float texture of one color, with one level. Each filter gives that color.
constexpr std::array<float, 4> UniformColor{.25f, .5f, .75f, 1};

std::shared_ptr<TypedImageSource> makeUniformSource() {
    auto source = std::make_shared<TypedImageSource>();
    source->info.width = source->info.height = 4;
    source->info.numChannels = 4;
    source->info.numMipLevels = 1;
    source->info.format = HIP_AD_FORMAT_FLOAT;
    source->info.isValid = true;
    std::vector<float> texels;
    for (int texel = 0; texel < 16; ++texel)
        texels.insert(texels.end(), UniformColor.begin(), UniformColor.end());
    source->pixels.resize(texels.size() * sizeof(float));
    std::memcpy(source->pixels.data(), texels.data(), source->pixels.size());
    return source;
}

// An id that no texture has is an id at or above the number of registered textures. Each lookup returns zero
// and says "resident" for it, and records no request. The capacity of this loader is 64, so the first id that
// is not registered is inside the capacity.
TEST_F(TextureSamplingTest, IdThatNoTextureHasReadsAsZeroAndResident) {
    const auto expectZeroAndResident = [&](const char* state, uint32_t registered) {
        SCOPED_TRACE(state);
        DeviceContextBlock block;
        const DeviceContext& context = hip_demand::deviceContext(block);
        loader_->launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block, Backend::HardwareTextures));
        ASSERT_EQ(context.maxTextures, registered);
        ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));
        std::vector<SamplingInput> inputs;
        // 63 is the last id of the capacity, and 64 is the first id after it.
        for (uint32_t id : {registered, registered + 1, 63u, 64u, InvalidTextureId - 1, InvalidTextureId})
            for (SamplingPath path : LookupPaths)
                inputs.push_back(lookupInput(id, path));
        std::vector<SamplingResult> results;
        ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
        ASSERT_EQ(results.size(), inputs.size());
        for (size_t i = 0; i < results.size(); ++i) {
            SCOPED_TRACE(testing::Message() << "id=" << inputs[i].textureId
                                            << " path=" << static_cast<int>(inputs[i].path));
            EXPECT_EQ(results[i].resident, 1u);
            EXPECT_EQ(components(results[i].value), (std::array<float, 4>{0, 0, 0, 0}));
        }
        ASSERT_NO_FATAL_FAILURE(expectNoRequest(context));
        EXPECT_EQ(loader_->processRequests(nullptr, block).numTasksTotal(), 0) << "the launch asked for nothing";
    };

    ASSERT_NO_FATAL_FAILURE(expectZeroAndResident("no texture", 0));

    const auto source = makeUniformSource();
    TextureDescriptor desc;
    const uint32_t pending = loader_->createTexture(source, desc);
    ASSERT_NE(pending, InvalidTextureId);
    ASSERT_EQ(pending, 0u);
    ASSERT_NO_FATAL_FAILURE(expectZeroAndResident("one texture that is not resident", 1));

    // A registration that failed adds no id. The first id that is not registered is still 1.
    const float texel[4]{};
    ASSERT_THROW(hardware_->createTextureFromMemory(texel, 0, 1, 4), std::invalid_argument);
    ASSERT_NO_FATAL_FAILURE(expectZeroAndResident("after a registration that failed", 1));

    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(loadRegistered(pending, texture));
    ASSERT_NO_FATAL_FAILURE(expectZeroAndResident("one resident texture", 1));
}

// The limit of a context is that of the launchPrepare() that filled its block. A block of before a registration
// does not have the new id: a lookup with that id returns zero and says "resident", and records no request. The
// block of the next launchPrepare() has the id.
TEST_F(TextureSamplingTest, ContextOfBeforeARegistrationDoesNotHaveTheNewId) {
    DeviceContextBlock before;
    loader_->launchPrepare(nullptr, before);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(before, Backend::HardwareTextures));
    const DeviceContext& contextBefore = hip_demand::deviceContext(before);
    TextureDescriptor desc;
    const uint32_t handle = loader_->createTexture(makeUniformSource(), desc);
    ASSERT_NE(handle, InvalidTextureId);
    ASSERT_EQ(contextBefore.maxTextures, handle);
    ASSERT_NO_FATAL_FAILURE(writeRequestCanary(contextBefore));
    const std::vector<SamplingInput> inputs{lookupInput(handle, SamplingPath::Cubic)};
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(before, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].resident, 1u);
    EXPECT_EQ(components(results[0].value), (std::array<float, 4>{0, 0, 0, 0}));
    ASSERT_NO_FATAL_FAILURE(expectNoRequest(contextBefore));

    // The next launchPrepare() writes the number of registered textures into the block that it fills. The
    // loader does not change a block that it filled before.
    DeviceContextBlock now;
    loader_->launchPrepare(nullptr, now);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(now, Backend::HardwareTextures));
    const DeviceContext& contextNow = hip_demand::deviceContext(now);
    ASSERT_EQ(contextNow.maxTextures, handle + 1);
    ASSERT_EQ(contextBefore.maxTextures, handle);
    ASSERT_NO_FATAL_FAILURE(expectNoRequest(contextNow));

    ASSERT_EQ(harness_.sample(now, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0].resident, 0u);
    EXPECT_EQ(components(results[0].value), CallerDefault);
    RequestState state;
    ASSERT_NO_FATAL_FAILURE(readRequestState(contextNow, state));
    EXPECT_EQ(state.count, 1u);
    EXPECT_EQ(state.requests[0], handle);
    EXPECT_EQ(loadedByPass(*loader_, nullptr, now), 1u);
}

// A client with no loader has an empty block, and Arnold with no loader has one. Its context is empty. Each id
// is then an id that no texture has. The pointers of the context are null, so a lookup must return before it
// reads through one of them.
TEST_F(TextureSamplingTest, EmptyContextReadsAsZeroAndResident) {
    std::vector<SamplingInput> inputs;
    for (uint32_t id : {0u, 1u, 63u, 4096u, InvalidTextureId - 1, InvalidTextureId})
        for (SamplingPath path : LookupPaths)
            inputs.push_back(lookupInput(id, path));
    const size_t lookups = inputs.size();
    // pagingMapOrRequest() has no sample to return: 0 and not valid, as before.
    for (uint32_t id : {0u, InvalidTextureId})
        inputs.push_back(lookupInput(id, SamplingPath::PagingAddress));
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(DeviceContextBlock{}, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    for (size_t i = 0; i < results.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "id=" << inputs[i].textureId
                                        << " path=" << static_cast<int>(inputs[i].path));
        if (i < lookups) {
            EXPECT_EQ(results[i].resident, 1u);
            EXPECT_EQ(components(results[i].value), (std::array<float, 4>{0, 0, 0, 0}));
        } else {
            EXPECT_EQ(results[i].resident, 0u);
            EXPECT_EQ(pagingAddress(results[i]), 0u);
        }
    }
}

// The default color of the caller is for a texture that is registered and not resident yet: the lookup says
// "not resident" and records one request. When the texture is resident, the lookup returns its texels.
TEST_F(TextureSamplingTest, RegisteredTextureGivesTheDefaultColorUntilItIsResident) {
    const auto source = makeUniformSource();
    TextureDescriptor desc;
    const uint32_t handle = loader_->createTexture(source, desc);
    ASSERT_NE(handle, InvalidTextureId);

    DeviceContextBlock block;
    const DeviceContext& context = hip_demand::deviceContext(block);
    std::vector<SamplingResult> results;
    for (SamplingPath path : LookupPaths) {
        SCOPED_TRACE(testing::Message() << "path=" << static_cast<int>(path));
        // launchPrepare() sets the number of requests to 0.
        loader_->launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block, Backend::HardwareTextures));
        ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));
        ASSERT_EQ(harness_.sample(block, {lookupInput(handle, path)}, results), hipSuccess);
        ASSERT_EQ(results.size(), 1u);
        EXPECT_EQ(results[0].resident, 0u);
        // The templates have no default color of the caller: they return the color of the OptiX Toolkit.
        EXPECT_EQ(components(results[0].value),
                  isTemplatePath(path) ? (std::array<float, 4>{1, 0, 1, 0}) : CallerDefault);
        RequestState state;
        ASSERT_NO_FATAL_FAILURE(readRequestState(context, state));
        EXPECT_EQ(state.count, 1u);
        EXPECT_EQ(state.overflow, 0u);
        auto expected = RequestCanary;
        expected[0] = handle;
        EXPECT_EQ(state.requests, expected);
    }

    // In one launch with ids that no texture has: the request of the registered texture is the only one.
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));
    ASSERT_EQ(harness_.sample(block, {lookupInput(handle, SamplingPath::Cubic),
                                        lookupInput(handle + 1, SamplingPath::Cubic),
                                        lookupInput(InvalidTextureId, SamplingPath::LinearMip)},
                              results), hipSuccess);
    ASSERT_EQ(results.size(), 3u);
    EXPECT_EQ(results[0].resident, 0u);
    EXPECT_EQ(components(results[0].value), CallerDefault);
    for (size_t i = 1; i < results.size(); ++i) {
        EXPECT_EQ(results[i].resident, 1u);
        EXPECT_EQ(components(results[i].value), (std::array<float, 4>{0, 0, 0, 0}));
    }
    RequestState state;
    ASSERT_NO_FATAL_FAILURE(readRequestState(context, state));
    EXPECT_EQ(state.count, 1u);
    EXPECT_EQ(state.requests[0], handle);
    EXPECT_EQ(state.requests[1], RequestCanary[1]);

    ASSERT_EQ(loadedByPass(*loader_, nullptr, block), 1u);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));
    std::vector<SamplingInput> inputs;
    for (SamplingPath path : LookupPaths)
        inputs.push_back(lookupInput(handle, path));
    ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    for (size_t i = 0; i < results.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "path=" << static_cast<int>(inputs[i].path));
        expectSample(results[i], UniformColor);
    }
    ASSERT_NO_FATAL_FAILURE(expectNoRequest(context));
}

// pagingMapOrRequest() has no sample to return. For an id that no texture has it returns 0, sets *valid to
// false and records no request. That did not change with the rule of the lookups.
TEST_F(TextureSamplingTest, PagingMapOrRequestKeepsItsAnswerForAnIdThatNoTextureHas) {
    const auto source = makeUniformSource();
    TextureDescriptor desc;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    DeviceContextBlock block;
    const DeviceContext& context = hip_demand::deviceContext(block);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_EQ(context.maxTextures, 1u);
    ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));

    std::vector<SamplingInput> inputs{lookupInput(handle, SamplingPath::PagingAddress)};
    for (uint32_t id : {1u, 2u, 63u, 64u, InvalidTextureId - 1, InvalidTextureId})
        inputs.push_back(lookupInput(id, SamplingPath::PagingAddress));
    inputs.push_back(lookupInput(1, SamplingPath::PagingSampler));
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    // A resident texture: the address of its sampler record.
    EXPECT_EQ(results[0].resident, 1u);
    EXPECT_EQ(pagingAddress(results[0]), reinterpret_cast<uint64_t>(context.samplers + handle));
    for (size_t i = 1; i + 1 < results.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "id=" << inputs[i].textureId);
        EXPECT_EQ(results[i].resident, 0u);
        EXPECT_EQ(pagingAddress(results[i]), 0u);
    }
    // The kernel reads no sampler record for a page that is not valid: its start value stays.
    EXPECT_EQ(results.back().resident, 0u);
    EXPECT_EQ(components(results.back().value), CallerDefault);
    ASSERT_NO_FATAL_FAILURE(expectNoRequest(context));

    // A registered texture that is not resident: 0, not valid, and one request. As before.
    const uint32_t pending = loader_->createTexture(makeUniformSource(), desc);
    ASSERT_NE(pending, InvalidTextureId);
    ASSERT_EQ(pending, 1u);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_EQ(context.maxTextures, 2u);
    ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));
    ASSERT_EQ(harness_.sample(block, {lookupInput(pending, SamplingPath::PagingAddress),
                                        lookupInput(2, SamplingPath::PagingAddress)},
                              results), hipSuccess);
    ASSERT_EQ(results.size(), 2u);
    for (const auto& result : results) {
        EXPECT_EQ(result.resident, 0u);
        EXPECT_EQ(pagingAddress(result), 0u);
    }
    RequestState state;
    ASSERT_NO_FATAL_FAILURE(readRequestState(context, state));
    EXPECT_EQ(state.count, 1u);
    EXPECT_EQ(state.overflow, 0u);
    EXPECT_EQ(state.requests[0], pending);
    EXPECT_EQ(state.requests[1], RequestCanary[1]);
}

// The two ways of a client to give the context of a launch to its kernel. The kernel takes the block, and takes
// the typed context out of it on the device: each other test of this file does that. Or the host takes the typed
// context out of the block, and the kernel takes that type. Each lookup gives the same answer in both ways: the
// same texels, the same "resident", and the requests of the launch.
TEST_F(TextureSamplingTest, LookupsThroughTheBlockMatchTheTypedContext) {
    TextureSamplingHarness typedHarness;
    ASSERT_EQ(typedHarness.openTypedKernel(samplingModulePath()), hipSuccess);
    std::vector<SamplingResult> results;
    // Each harness gives its kernel only the type that the kernel takes.
    EXPECT_EQ(harness_.sample(DeviceContext{}, {SamplingInput{}}, results), hipErrorInvalidValue);
    EXPECT_EQ(typedHarness.sample(DeviceContextBlock{}, {SamplingInput{}}, results), hipErrorInvalidValue);

    // Texture 0: 4 x 4 texels that all differ, one level, point filter. Texture 1: 4 levels of one color
    // each, linear filters.
    const auto pattern = std::make_shared<TypedImageSource>(makeBoundaryPatternSource(true));
    TextureDescriptor patternDesc;
    patternDesc.filterMode = hipFilterModePoint;
    const auto levels = std::make_shared<TypedImageSource>(makeAuthoredMipSource(false));
    TextureDescriptor levelsDesc;
    levelsDesc.addressMode[0] = levelsDesc.addressMode[1] = hipAddressModeClamp;
    const uint32_t patternHandle = loader_->createTexture(pattern, patternDesc);
    const uint32_t levelsHandle = loader_->createTexture(levels, levelsDesc);
    ASSERT_NE(patternHandle, InvalidTextureId);
    ASSERT_NE(levelsHandle, InvalidTextureId);

    // Each lookup of TextureSampling.h, at three texel centers of texture 0, with two footprints.
    const std::array<std::array<unsigned int, 2>, 3> texels{{{0, 0}, {1, 3}, {2, 1}}};
    std::vector<SamplingInput> inputs;
    std::vector<size_t> patternPixel;  // The texel of texture 0 that the input reads, when it is a plain lookup.
    constexpr size_t NoPixel = SIZE_MAX;
    for (uint32_t id : {patternHandle, levelsHandle}) {
        for (SamplingPath path : LookupPaths) {
            for (const auto& texel : texels) {
                for (float footprint : {.125f, .5f}) {
                    SamplingInput input = lookupInput(id, path);
                    input.u = (texel[0] + .5f) / 4;
                    input.v = (texel[1] + .5f) / 4;
                    input.ddx = make_float2(footprint, 0);
                    input.ddy = make_float2(0, footprint);
                    if (path == SamplingPath::Lod || path == SamplingPath::OtkLod)
                        input.lod = footprint < .25f ? 0.f : 2.f;
                    inputs.push_back(input);
                    const bool plain = path == SamplingPath::Implicit || path == SamplingPath::Lod ||
                                       path == SamplingPath::Gradient;
                    patternPixel.push_back(id == patternHandle && plain ? texel[1] * 4 + texel[0] : NoPixel);
                }
            }
        }
    }
    ASSERT_LE(inputs.size(), size_t{TextureSamplingHarness::MaxSamples});

    // The first launch. No texture is resident: each lookup gives the default color and one request.
    DeviceContextBlock block;
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    for (size_t i = 0; i < results.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "input=" << i << " path=" << static_cast<int>(inputs[i].path));
        EXPECT_EQ(results[i].resident, 0u);
        EXPECT_EQ(components(results[i].value),
                  isTemplatePath(inputs[i].path) ? (std::array<float, 4>{1, 0, 1, 0}) : CallerDefault);
    }
    // The lookups recorded their requests through the context in the block. The lanes of one wave that ask
    // for one texture share one request, so the number of requests is not the number of lookups.
    const DeviceContext& blockContext = hip_demand::deviceContext(block);
    const uint32_t requestCount = readRequestCount(blockContext);
    ASSERT_GE(requestCount, 2u);
    ASSERT_LE(requestCount, inputs.size());
    std::vector<uint32_t> requests(requestCount);
    ASSERT_EQ(hipMemcpy(requests.data(), blockContext.requests, requests.size() * sizeof(uint32_t),
                        hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(std::set<uint32_t>(requests.begin(), requests.end()),
              (std::set<uint32_t>{patternHandle, levelsHandle}));

    // The loader reads the requests through the block, and loads both textures.
    ASSERT_EQ(loadedByPass(*loader_, nullptr, block), 2u);

    // The second launch: the block kernel, and the typed kernel with the context that the host takes out of
    // the block of the same launchPrepare().
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    std::vector<SamplingResult> typedResults;
    ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
    ASSERT_EQ(typedHarness.sample(hip_demand::deviceContext(block), inputs, typedResults), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    ASSERT_EQ(typedResults.size(), inputs.size());
    for (size_t i = 0; i < results.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "input=" << i << " id=" << inputs[i].textureId
                                        << " path=" << static_cast<int>(inputs[i].path));
        EXPECT_EQ(results[i].resident, 1u);
        EXPECT_EQ(typedResults[i].resident, 1u);
        // The same bits, not only the same value within a tolerance.
        EXPECT_EQ(std::memcmp(&results[i].value, &typedResults[i].value, sizeof(float4)), 0)
            << "block (" << results[i].value.x << ", " << results[i].value.y << ", " << results[i].value.z << ", "
            << results[i].value.w << ") typed (" << typedResults[i].value.x << ", " << typedResults[i].value.y
            << ", " << typedResults[i].value.z << ", " << typedResults[i].value.w << ")";
        // The texels are those of the image, where the lookup reads one texel.
        if (patternPixel[i] != NoPixel)
            expectSample(results[i], sourcePixel(*pattern, 0, patternPixel[i]));
    }
    EXPECT_EQ(readRequestCount(hip_demand::deviceContext(block)), 0u);
    // The linear lookups of texture 1 at the first level give its color: the block reads the right texture.
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].textureId == levelsHandle && inputs[i].path == SamplingPath::Lod && inputs[i].lod == 0)
            expectSample(results[i], sourcePixel(*levels, 0, 0));
    }
}

TEST_F(TextureSamplingTest, CubicSamplingMatchesBSplineReference) {
    constexpr int size = 8;
    auto source = std::make_shared<TypedImageSource>();
    source->info.width = source->info.height = size;
    source->info.numChannels = 4;
    source->info.numMipLevels = 1;
    source->info.format = HIP_AD_FORMAT_FLOAT;
    source->info.isValid = true;
    std::vector<float> texels(size * size * 4);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x)
            for (int c = 0; c < 4; ++c)
                texels[(y * size + x) * 4 + c] = ((x * 7 + y * 13 + c * 5) % 11) / 10.f;
    source->pixels.resize(texels.size() * sizeof(float));
    std::memcpy(source->pixels.data(), texels.data(), source->pixels.size());

    TextureDescriptor desc;
    desc.filterMode = hipFilterModeLinear;
    desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));

    // Cubic B-spline over the 4x4 neighbourhood, with clamped texel addresses.
    auto weights = [](float x) {
        return std::array<float, 4>{(1 - x) * (1 - x) * (1 - x) / 6, (3 * x * x * x - 6 * x * x + 4) / 6,
                                    (-3 * x * x * x + 3 * x * x + 3 * x + 1) / 6, x * x * x / 6};
    };
    auto reference = [&](float u, float v, int channel) {
        const float ts = u * size - .5f, tt = v * size - .5f;
        const int i = static_cast<int>(std::floor(ts)), j = static_cast<int>(std::floor(tt));
        const auto wx = weights(ts - i), wy = weights(tt - j);
        float sum = 0;
        for (int dy = 0; dy < 4; ++dy)
            for (int dx = 0; dx < 4; ++dx) {
                const int x = std::clamp(i - 1 + dx, 0, size - 1), y = std::clamp(j - 1 + dy, 0, size - 1);
                sum += wx[dx] * wy[dy] * texels[(y * size + x) * 4 + channel];
            }
        return sum;
    };

    const std::array<std::array<float, 2>, 5> coordinates{{{.4375f, .4375f}, {.5f, .5f}, {.3f, .71f},
                                                           {.02f, .93f}, {.8125f, .1f}}};
    std::vector<SamplingInput> inputs;
    // One texel gradients select level 0 for bicubic, and smart bicubic is fully cubic when magnified
    for (float filterMode : {2.f, 3.f}) {
        for (const auto& uv : coordinates) {
            auto input = inputFor(handle, SamplingPath::Cubic, uv[0], uv[1], filterMode);
            input.ddx = {1.f / size, 0};
            input.ddy = {0, 1.f / size};
            inputs.push_back(input);
        }
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    // The bilinear fetches use 8-bit weights
    const float tolerance = 1.f / 64;
    for (size_t index = 0; index < results.size(); ++index) {
        SCOPED_TRACE(::testing::Message() << "filter=" << inputs[index].lod << " u=" << inputs[index].u
                                        << " v=" << inputs[index].v);
        expectSample(results[index],
                     {reference(inputs[index].u, inputs[index].v, 0), reference(inputs[index].u, inputs[index].v, 1),
                      reference(inputs[index].u, inputs[index].v, 2), reference(inputs[index].u, inputs[index].v, 3)},
                     {tolerance, tolerance, tolerance, tolerance});
    }
}

TEST_F(TextureSamplingTest, LinearMipBlendIsLinearInTheFractionalLod) {
    auto source = std::make_shared<TypedImageSource>(makeAuthoredMipSource(true));
    TextureDescriptor desc;
    desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
    desc.mipmapFilterMode = hipFilterModeLinear;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));

    // The hardware blend is flat within 0.1 of a level and steeper than linear elsewhere.
    std::vector<SamplingInput> inputs;
    std::vector<std::array<float, 4>> expected;
    for (unsigned int level : {0u, 1u, 2u}) {
        for (float fraction : {0.f, .05f, .25f, .5f, .75f, .95f}) {
            const float footprint = std::exp2(level + fraction) / source->info.width;
            auto input = inputFor(handle, SamplingPath::LinearMip, .5f, .5f, 1.f);
            input.ddx = {footprint, 0};
            input.ddy = {0, footprint};
            inputs.push_back(input);
            const auto first = sourcePixel(*source, level, 0), second = sourcePixel(*source, level + 1, 0);
            std::array<float, 4> blend{};
            for (size_t channel = 0; channel < 4; ++channel)
                blend[channel] = first[channel] + fraction * (second[channel] - first[channel]);
            expected.push_back(blend);
        }
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    // The level colors differ by up to 10, so allow for the float precision of the LOD
    for (size_t index = 0; index < results.size(); ++index) {
        SCOPED_TRACE(index);
        expectSample(results[index], expected[index], {.01f, .01f, .01f, .01f});
    }
}

TEST_F(TextureSamplingTest, LinearMipAveragesAnisotropicTapsAlongTheMajorAxis) {
    constexpr int size = 8;
    auto source = std::make_shared<TypedImageSource>();
    source->info.width = source->info.height = size;
    source->info.numChannels = 4;
    source->info.numMipLevels = 1;
    source->info.format = HIP_AD_FORMAT_FLOAT;
    source->info.isValid = true;
    // Vertical stripes: even columns are 0, odd columns are 1
    std::vector<float> texels(size * size * 4);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x)
            for (int c = 0; c < 4; ++c)
                texels[(y * size + x) * 4 + c] = static_cast<float>(x % 2);
    source->pixels.resize(texels.size() * sizeof(float));
    std::memcpy(source->pixels.data(), texels.data(), source->pixels.size());

    // The taps need a mip chain: a texture without mips reads one sample (see below). The source has
    // one level, so the chain comes from a MipMapImageSource.
    TextureDescriptor desc;
    desc.filterMode = hipFilterModeLinear;
    desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(createMipMapImageSource(source), desc, handle, texture));
    uint32_t singleLevel = InvalidTextureId;
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(std::make_shared<TypedImageSource>(*source), desc,
                                           singleLevel, texture));

    // The centre of texel 4 (value 0)
    const float u = 4.5f / size, v = 4.5f / size;
    std::vector<SamplingInput> inputs;
    // A 4:1 footprint across the stripes: four taps on texels 3 to 6 average to 0.5
    auto anisotropic = inputFor(handle, SamplingPath::LinearMip, u, v, 16.f);
    anisotropic.ddx = {4.f / size, 0};
    anisotropic.ddy = {0, 1.f / size};
    inputs.push_back(anisotropic);
    // With maxAnisotropy 1 the level covers the major axis instead: one tap on level 2, where the
    // stripes have averaged out
    auto isotropicLimit = anisotropic;
    isotropicLimit.lod = 1.f;
    inputs.push_back(isotropicLimit);
    // A one-texel footprint takes one tap even with maxAnisotropy 16
    auto oneTexel = anisotropic;
    oneTexel.ddx = {1.f / size, 0};
    inputs.push_back(oneTexel);
    // A mildly anisotropic footprint (1.25:1) rounds to one tap
    auto mild = anisotropic;
    mild.ddx = {1.25f / size, 0};
    inputs.push_back(mild);
    // Without mips the 4:1 footprint takes one tap
    auto withoutMips = anisotropic;
    withoutMips.textureId = singleLevel;
    inputs.push_back(withoutMips);

    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), inputs.size());
    const float tolerance = 1.f / 64;
    expectSample(results[0], {.5f, .5f, .5f, .5f}, {tolerance, tolerance, tolerance, tolerance});
    expectSample(results[1], {.5f, .5f, .5f, .5f}, {tolerance, tolerance, tolerance, tolerance});
    expectSample(results[2], {0, 0, 0, 0}, {tolerance, tolerance, tolerance, tolerance});
    expectSample(results[3], {0, 0, 0, 0}, {tolerance, tolerance, tolerance, tolerance});
    expectSample(results[4], {0, 0, 0, 0}, {tolerance, tolerance, tolerance, tolerance});
}

// The sampler record has the maxAnisotropy of the descriptor: on the device, where a kernel reads it,
// and in the table of the context. The texture object has the same value. The implicit lookups, the
// lookups at a whole LOD, the cubic lookups and tex2DGradLinearMip() do not depend on it: the same
// image with 1 and with another value gives the same bits for each of them. The gradient lookups and
// the lookups at a fractional LOD can differ, and are not compared here.
TEST_F(TextureSamplingTest, SamplerRecordHasTheMaxAnisotropyOfTheDescriptor) {
    // 8 x 8 texels that all differ, in a MipMapImageSource: a chain of 4 levels.
    constexpr int size = 8;
    const auto makeImage = [&] {
        auto source = std::make_shared<TypedImageSource>();
        source->info.width = source->info.height = size;
        source->info.numChannels = 4;
        source->info.numMipLevels = 1;
        source->info.format = HIP_AD_FORMAT_FLOAT;
        source->info.isValid = true;
        std::vector<float> texels(size * size * 4);
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x)
                for (int c = 0; c < 4; ++c)
                    texels[(y * size + x) * 4 + c] = ((x * 7 + y * 13 + c * 5) % 11) / 10.f;
        source->pixels.resize(texels.size() * sizeof(float));
        std::memcpy(source->pixels.data(), texels.data(), source->pixels.size());
        return createMipMapImageSource(source);
    };

    const std::array<unsigned int, 4> values{1, 2, 7, 16};
    std::vector<uint32_t> handles;
    for (unsigned int value : values) {
        SCOPED_TRACE(testing::Message() << "maxAnisotropy=" << value);
        TextureDescriptor desc;
        desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
        desc.maxAnisotropy = value;
        uint32_t handle = InvalidTextureId;
        hipTextureObject_t texture{};
        ASSERT_NO_FATAL_FAILURE(requestAndLoad(makeImage(), desc, handle, texture));
        handles.push_back(handle);
        // The texture object has the value of the descriptor.
        hipTextureDesc returned{};
        ASSERT_EQ(hipGetTextureObjectTextureDesc(&returned, texture), hipSuccess);
        EXPECT_EQ(returned.maxAnisotropy, value);
    }
    DeviceContextBlock block;
    const DeviceContext& context = hip_demand::deviceContext(block);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));

    // The record: a kernel reads it, and the host reads the table of the context.
    std::vector<SamplingInput> inputs;
    for (uint32_t handle : handles)
        inputs.push_back(inputFor(handle, SamplingPath::PagingSamplerDesc, 0, 0));
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), handles.size());
    TextureSampler first{};
    for (size_t i = 0; i < handles.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "maxAnisotropy=" << values[i]);
        EXPECT_EQ(results[i].resident, 1u);
        EXPECT_EQ(components(results[i].value),
                  (std::array<float, 4>{static_cast<float>(values[i]), static_cast<float>(hipAddressModeClamp),
                                        1.f, 1.f}));
        TextureSampler record{};
        ASSERT_EQ(hipMemcpy(&record, context.samplers + handles[i], sizeof(record), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(record.desc.maxAnisotropy, values[i]);
        // No other field of the record changes with the value.
        if (i == 0)
            first = record;
        EXPECT_EQ(record.desc.isInitialized, 1u);
        EXPECT_EQ(record.desc.numMipLevels, 4u);
        EXPECT_EQ(record.desc.numMipLevels, first.desc.numMipLevels);
        EXPECT_EQ(record.desc.wrapMode0, first.desc.wrapMode0);
        EXPECT_EQ(record.desc.wrapMode1, first.desc.wrapMode1);
        EXPECT_EQ(record.desc.mipmapFilterMode, first.desc.mipmapFilterMode);
        EXPECT_EQ(record.width, first.width);
        EXPECT_EQ(record.height, first.height);
        EXPECT_EQ(record.mipTailFirstLevel, first.mipTailFirstLevel);
        EXPECT_EQ(record.filterMode, first.filterMode);
    }

    // Each lookup of TextureSampling.h but the two gradient lookups, with footprints of one texel, of four
    // texels, and with a long and a short axis. tex2DGradLinearMip() takes the anisotropy as an argument:
    // 1 and 16.
    struct Footprint { float2 ddx, ddy; };
    const std::array<Footprint, 4> footprints{{{{1.f / size, 0}, {0, 1.f / size}},
                                               {{4.f / size, 0}, {0, 4.f / size}},
                                               {{4.f / size, 0}, {0, 1.f / size}},
                                               {{1.f / size, 1.f / size}, {-3.f / size, 3.f / size}}}};
    const std::array<std::array<float, 2>, 3> coordinates{{{.4375f, .4375f}, {.3f, .71f}, {.02f, .93f}}};
    std::vector<std::vector<SamplingResult>> lookups;
    for (uint32_t handle : handles) {
        inputs.clear();
        for (SamplingPath path : LookupPaths) {
            if (path == SamplingPath::Gradient || path == SamplingPath::OtkGradient)
                continue;
            for (const Footprint& footprint : footprints) {
                for (const auto& uv : coordinates) {
                    SamplingInput input = lookupInput(handle, path);
                    input.u = uv[0];
                    input.v = uv[1];
                    input.ddx = footprint.ddx;
                    input.ddy = footprint.ddy;
                    if (path == SamplingPath::Lod || path == SamplingPath::OtkLod)
                        input.lod = 1.f;
                    inputs.push_back(input);
                    if (path == SamplingPath::LinearMip) {
                        input.lod = 16;
                        inputs.push_back(input);
                    }
                }
            }
        }
        ASSERT_LE(inputs.size(), size_t{TextureSamplingHarness::MaxSamples});
        ASSERT_EQ(harness_.sample(block, inputs, lookups.emplace_back()), hipSuccess);
        ASSERT_EQ(lookups.back().size(), inputs.size());
    }
    bool anyTexel = false;
    for (size_t i = 1; i < lookups.size(); ++i) {
        for (size_t sample = 0; sample < lookups[i].size(); ++sample) {
            SCOPED_TRACE(testing::Message() << "maxAnisotropy=" << values[i] << " path="
                                            << static_cast<int>(inputs[sample].path) << " sample=" << sample);
            EXPECT_EQ(lookups[i][sample].resident, 1u);
            EXPECT_EQ(lookups[0][sample].resident, 1u);
            EXPECT_EQ(std::memcmp(&lookups[i][sample].value, &lookups[0][sample].value, sizeof(float4)), 0)
                << "The lookup changed with the maxAnisotropy of the record";
            anyTexel = anyTexel || lookups[0][sample].value.x != 0;
        }
    }
    // The lookups read texels: they are not all zero.
    EXPECT_TRUE(anyTexel);
    EXPECT_EQ(readRequestCount(context), 0u);
}

// A 256 x 256 image with the full chain of 9 levels. Each channel of each texel of the level k is k, so a
// sample gives the level that the sampler read.
std::shared_ptr<TypedImageSource> makeLevelNumberSource() {
    auto source = std::make_shared<TypedImageSource>();
    source->info.width = source->info.height = 256;
    source->info.numChannels = 4;
    source->info.numMipLevels = 9;
    source->info.format = HIP_AD_FORMAT_FLOAT;
    source->info.isValid = true;
    for (unsigned int level = 0; level < 9; ++level) {
        const size_t side = size_t{256} >> level;
        const std::vector<float> texels(side * side * 4, static_cast<float>(level));
        source->mipPixels.emplace_back(texels.size() * sizeof(float));
        std::memcpy(source->mipPixels.back().data(), texels.data(), source->mipPixels.back().size());
    }
    source->pixels = source->mipPixels.front();
    return source;
}

// tex2DGrad() of the hardware loader filters with the maxAnisotropy of the descriptor. The footprint is 16
// texels long and 1 texel wide. The sampler takes its level from the long axis divided by the anisotropy, so
// with 1, 2, 4, 8 and 16 it reads the levels 4, 3, 2, 1 and 0. A default descriptor has 16. The loader makes
// 0 into 1, and a value above 16 into 16. Both forms of tex2DGrad() give this, with the long axis along x
// and along y, with the point filters and with the linear filters.
TEST_F(TextureSamplingTest, HardwareGradientLookupFollowsTheMaxAnisotropy) {
    struct Case {
        const char* name;
        bool setValue;
        unsigned int value, stored;
        float level;
    };
    const std::array<Case, 9> cases{{{"the default", false, 0, 16, 0.f},
                                     {"0", true, 0, 1, 4.f},
                                     {"1", true, 1, 1, 4.f},
                                     {"2", true, 2, 2, 3.f},
                                     {"4", true, 4, 4, 2.f},
                                     {"8", true, 8, 8, 1.f},
                                     {"16", true, 16, 16, 0.f},
                                     {"40", true, 40, 16, 0.f},
                                     {"UINT_MAX", true, UINT32_MAX, 16, 0.f}}};
    const float longAxis = 16.f / 256, shortAxis = 1.f / 256;
    for (hipTextureFilterMode filter : {hipFilterModePoint, hipFilterModeLinear}) {
        for (const Case& c : cases) {
            SCOPED_TRACE(testing::Message() << "maxAnisotropy " << c.name << ", filter " << filter);
            TextureDescriptor desc;
            desc.filterMode = desc.mipmapFilterMode = filter;
            desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
            if (c.setValue)
                desc.maxAnisotropy = c.value;
            uint32_t handle = InvalidTextureId;
            hipTextureObject_t texture{};
            ASSERT_NO_FATAL_FAILURE(requestAndLoad(makeLevelNumberSource(), desc, handle, texture));
            hipTextureDesc returned{};
            ASSERT_EQ(hipGetTextureObjectTextureDesc(&returned, texture), hipSuccess);
            EXPECT_EQ(returned.maxAnisotropy, c.stored);

            std::vector<SamplingInput> inputs;
            for (SamplingPath path : {SamplingPath::Gradient, SamplingPath::OtkGradient}) {
                auto input = inputFor(handle, path, .5f, .5f);
                input.ddx = {longAxis, 0};
                input.ddy = {0, shortAxis};
                inputs.push_back(input);
                input.ddx = {shortAxis, 0};
                input.ddy = {0, longAxis};
                inputs.push_back(input);
            }
            std::vector<SamplingResult> results;
            ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
            ASSERT_EQ(results.size(), inputs.size());
            // A level differs by 1 from the next one, so this is 1/64 of a level.
            const float tolerance = 1.f / 64;
            for (size_t i = 0; i < results.size(); ++i) {
                SCOPED_TRACE(testing::Message() << "lookup " << i);
                expectSample(results[i], {c.level, c.level, c.level, c.level},
                             {tolerance, tolerance, tolerance, tolerance});
            }
        }
    }
}

// A single-level image with coordinates in texels, the linear filter, the clamp mode and the default
// maxAnisotropy, 16: the texture loads, and tex2D() and both forms of tex2DGrad() read its texels. In the
// 16 x 16 image the red channel depends on the row only, and the green channel on the column only: red of the
// row r is r / 16, green of the column c is c / 16. So an expected value needs no model of the filter:
// - tex2D() and a footprint of one texel read the bilinear value at the point, in each channel.
// - Anisotropic taps of a 16:1 footprint lie along its long axis. With the long axis along x they do not
//   change the red channel, and with the long axis along y they do not change the green channel.
// The unit of the gradients of such a texture is not asserted: each footprint is given in texels and in
// parts of the image, and the expectation is the same.
TEST_F(TextureSamplingTest, UnnormalizedSingleLevelTextureSamplesWithTheDefaultAnisotropy) {
    constexpr int size = 16;
    auto source = std::make_shared<TypedImageSource>();
    source->info.width = source->info.height = size;
    source->info.numChannels = 4;
    source->info.numMipLevels = 1;
    source->info.format = HIP_AD_FORMAT_FLOAT;
    source->info.isValid = true;
    std::vector<float> texels(size * size * 4);
    for (int y = 0; y < size; ++y)
        for (int x = 0; x < size; ++x) {
            float* texel = &texels[(y * size + x) * 4];
            texel[0] = static_cast<float>(y) / size;
            texel[1] = static_cast<float>(x) / size;
            texel[2] = .25f;
            texel[3] = 1.f;
        }
    source->pixels.resize(texels.size() * sizeof(float));
    std::memcpy(source->pixels.data(), texels.data(), source->pixels.size());

    TextureDescriptor desc;
    desc.normalizedCoords = false;
    desc.filterMode = hipFilterModeLinear;
    desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(requestAndLoad(source, desc, handle, texture));
    ASSERT_NO_FATAL_FAILURE(verifyStorage(*source, texture, false));
    hipTextureDesc returned{};
    ASSERT_EQ(hipGetTextureObjectTextureDesc(&returned, texture), hipSuccess);
    EXPECT_EQ(returned.normalizedCoords, 0);
    EXPECT_EQ(returned.maxAnisotropy, 16u);

    // A point in texels, with the red and the green of the bilinear filter there: the center of the texel
    // (7, 5), a point half way between the rows 5 and 6 and the columns 7 and 8, and two points outside
    // the image, where the clamp mode reads the edge.
    struct Point { float u, v, red, green; };
    const std::array<Point, 4> points{{{7.5f, 5.5f, 5.f / size, 7.f / size},
                                       {8.f, 6.f, 5.5f / size, 7.5f / size},
                                       {-3.f, 20.f, 15.f / size, 0.f},
                                       {20.f, -3.f, 0.f, 15.f / size}}};
    enum class Checked { All, Red, Green };
    std::vector<SamplingInput> inputs;
    std::vector<std::pair<Point, Checked>> expected;
    for (const Point& point : points) {
        inputs.push_back(inputFor(handle, SamplingPath::Implicit, point.u, point.v));
        expected.push_back({point, Checked::All});
        for (SamplingPath path : {SamplingPath::Gradient, SamplingPath::OtkGradient}) {
            for (float unit : {1.f, 1.f / size}) {
                const auto add = [&](float x, float y, Checked checked) {
                    auto input = inputFor(handle, path, point.u, point.v);
                    input.ddx = {x * unit, 0};
                    input.ddy = {0, y * unit};
                    inputs.push_back(input);
                    expected.push_back({point, checked});
                };
                add(1.f, 1.f, Checked::All);
                add(16.f, 1.f, Checked::Red);
                add(1.f, 16.f, Checked::Green);
            }
        }
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block_, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), expected.size());
    // Neighbor texels differ by 1/16: the tolerance of the taps is 1/16 of that step.
    constexpr float TapTolerance = 1.f / 256;
    for (size_t i = 0; i < results.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "lookup " << i << " path=" << static_cast<int>(inputs[i].path)
                                        << " u=" << inputs[i].u << " v=" << inputs[i].v << " ddx=" << inputs[i].ddx.x
                                        << " ddy=" << inputs[i].ddy.y);
        const auto& [point, checked] = expected[i];
        const std::array<float, 4> value{point.red, point.green, .25f, 1.f};
        std::array<float, 4> tolerance{PixelTolerance, PixelTolerance, PixelTolerance, PixelTolerance};
        if (checked == Checked::Red)
            tolerance = {TapTolerance, 1.f, TapTolerance, TapTolerance};
        else if (checked == Checked::Green)
            tolerance = {1.f, TapTolerance, TapTolerance, TapTolerance};
        expectSample(results[i], value, tolerance);
    }
}

// The tests of a texture that is one texel of zero in place of an image: a texture of 1 x 1 texels from
// createTextureFromMemory(), and the texture that the loader makes for a read that failed. A client can give
// each descriptor of this list to such a texture.
struct ZeroTexelDescriptor {
    std::string name;
    TextureDescriptor desc;
};

std::vector<ZeroTexelDescriptor> zeroTexelDescriptors() {
    const auto modeName = [](hipTextureAddressMode mode) {
        return mode == hipAddressModeWrap ? "wrap" : mode == hipAddressModeClamp ? "clamp"
             : mode == hipAddressModeMirror ? "mirror" : "border";
    };
    std::vector<ZeroTexelDescriptor> list;
    const auto add = [&](hipTextureAddressMode mode0, hipTextureAddressMode mode1, hipTextureFilterMode filter,
                         hipTextureFilterMode mipFilter, bool sRGB, bool normalized) {
        ZeroTexelDescriptor entry;
        entry.desc.addressMode[0] = mode0;
        entry.desc.addressMode[1] = mode1;
        entry.desc.filterMode = filter;
        entry.desc.mipmapFilterMode = mipFilter;
        entry.desc.sRGB = sRGB;
        entry.desc.normalizedCoords = normalized;
        entry.name = std::string(modeName(mode0)) + "/" + modeName(mode1) +
                     (filter == hipFilterModePoint ? " point" : " linear") +
                     (mipFilter == hipFilterModePoint ? " mipPoint" : " mipLinear") + (sRGB ? " sRGB" : "") +
                     (normalized ? "" : " notNormalized");
        list.push_back(entry);
    };
    const std::array<hipTextureFilterMode, 2> filters{hipFilterModePoint, hipFilterModeLinear};
    // Each address mode, with each filter, each mip filter, and sRGB on and off.
    for (hipTextureAddressMode mode : {hipAddressModeWrap, hipAddressModeClamp, hipAddressModeMirror,
                                       hipAddressModeBorder})
        for (hipTextureFilterMode filter : filters)
            for (hipTextureFilterMode mipFilter : filters)
                for (bool sRGB : {false, true})
                    add(mode, mode, filter, mipFilter, sRGB, true);
    // Two different address modes on the two axes.
    for (hipTextureFilterMode filter : filters) {
        add(hipAddressModeWrap, hipAddressModeBorder, filter, filter, false, true);
        add(hipAddressModeClamp, hipAddressModeMirror, filter, filter, false, true);
    }
    // Coordinates that are not normalized: the clamp mode, the border mode, and one on each axis. Outside the
    // texel the border mode returns the border color, which is zero.
    for (hipTextureFilterMode filter : filters) {
        add(hipAddressModeClamp, hipAddressModeClamp, filter, filter, false, false);
        add(hipAddressModeBorder, hipAddressModeBorder, filter, filter, false, false);
        add(hipAddressModeClamp, hipAddressModeBorder, filter, filter, false, false);
    }
    return list;
}

// Each lookup of TextureSampling.h for one texture: the 9 paths, with coordinates inside the texel and outside
// it, LODs from -2 to 8, gradients of zero, small, large and 64 to 1, the cubic filters 2 (bicubic) and 3
// (smart bicubic), and the anisotropy 1 and 16 of tex2DGradLinearMip(). Arnold gives the anisotropy 16 and
// the filters 2 and 3.
// A texture of 1 x 1 texels has its texel from 0 to 1 with normalized coordinates and with coordinates that
// are not normalized. So one list of coordinates is inside and outside the texel for both.
std::vector<SamplingInput> zeroTexelLookups(uint32_t id) {
    const std::array<std::array<float, 2>, 6> coordinates{
        {{.5f, .5f}, {.25f, .75f}, {0, 1}, {-.75f, 1.5f}, {2.25f, -3.5f}, {17.375f, -9.625f}}};
    struct Gradient { float2 ddx, ddy; };
    const std::array<Gradient, 4> gradients{
        {{{0, 0}, {0, 0}}, {{1.f / 1024, 0}, {0, 1.f / 1024}}, {{4, 0}, {0, 4}}, {{64, 0}, {0, 1}}}};
    std::vector<SamplingInput> inputs;
    for (SamplingPath path : LookupPaths) {
        for (const auto& uv : coordinates) {
            SamplingInput input = lookupInput(id, path);
            input.u = uv[0];
            input.v = uv[1];
            if (path == SamplingPath::Implicit || path == SamplingPath::OtkImplicit) {
                inputs.push_back(input);
                continue;
            }
            if (path == SamplingPath::Lod || path == SamplingPath::OtkLod) {
                for (float lod : {-2.f, 0.f, .25f, .75f, 4.f, 8.f}) {
                    input.lod = lod;
                    inputs.push_back(input);
                }
                continue;
            }
            for (const Gradient& gradient : gradients) {
                input.ddx = gradient.ddx;
                input.ddy = gradient.ddy;
                if (path == SamplingPath::Gradient || path == SamplingPath::OtkGradient) {
                    inputs.push_back(input);
                    continue;
                }
                // lod is the filter mode of the cubic lookups, and the anisotropy of LinearMip.
                const bool cubic = path == SamplingPath::Cubic || path == SamplingPath::OtkCubic;
                for (float value : {cubic ? 2.f : 1.f, cubic ? 3.f : 16.f}) {
                    input.lod = value;
                    inputs.push_back(input);
                }
            }
        }
    }
    return inputs;
}

// Samples the lookups, in parts of the size that the harness takes. Each sample must be zero in each channel,
// and each lookup must say "resident". The default color of the lookups is CallerDefault, which has no channel
// of zero: a lookup that returns its default color fails here.
void expectZeroAndResident(TextureSamplingHarness& harness, const DeviceContextBlock& block,
                           const std::vector<SamplingInput>& inputs) {
    size_t notZero = 0;
    for (size_t begin = 0; begin < inputs.size(); begin += TextureSamplingHarness::MaxSamples) {
        const size_t end = std::min(inputs.size(), begin + size_t{TextureSamplingHarness::MaxSamples});
        const std::vector<SamplingInput> part(inputs.begin() + begin, inputs.begin() + end);
        std::vector<SamplingResult> results;
        ASSERT_EQ(harness.sample(block, part, results), hipSuccess);
        ASSERT_EQ(results.size(), part.size());
        for (size_t i = 0; i < results.size(); ++i) {
            const auto value = components(results[i].value);
            if (results[i].resident == 1u && value == std::array<float, 4>{0, 0, 0, 0})
                continue;
            // One line for each of the first lookups that fail, and the number of the others.
            if (++notZero > 8)
                continue;
            ADD_FAILURE() << "path=" << static_cast<int>(part[i].path) << " u=" << part[i].u << " v=" << part[i].v
                          << " lod=" << part[i].lod << " ddx=(" << part[i].ddx.x << ", " << part[i].ddx.y
                          << ") ddy=(" << part[i].ddy.x << ", " << part[i].ddy.y << "): resident="
                          << results[i].resident << " value=(" << value[0] << ", " << value[1] << ", " << value[2]
                          << ", " << value[3] << ")";
        }
    }
    EXPECT_EQ(notZero, 0u) << "lookups that are not zero and resident, of " << inputs.size();
}

// The hardware sampler samples a texture of 1 x 1 texels of zero through each lookup, with each descriptor:
// each sample is zero, and each lookup says "resident". The loader gives such a texture to an image whose
// read failed. This test has no such image: it shows what the sampler does with the texture object.
TEST_F(TextureSamplingTest, ATextureOfOneTexelOfZeroIsZeroThroughEachLookup) {
    const auto descriptors = zeroTexelDescriptors();
    ASSERT_EQ(descriptors.size(), 42u);
    const std::array<uint8_t, 4> texel{};
    std::vector<uint32_t> handles;
    for (const auto& entry : descriptors) {
        SCOPED_TRACE(entry.name);
        uint32_t handle = InvalidTextureId;
        ASSERT_NO_THROW(handle = hardware_->createTextureFromMemory(texel.data(), 1, 1, 4, entry.desc));
        ASSERT_EQ(handle, handles.size());
        handles.push_back(handle);
    }

    // The first launch requests each texture: the lookup returns the default color of the caller.
    DeviceContextBlock block;
    const DeviceContext& context = hip_demand::deviceContext(block);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    std::vector<SamplingInput> inputs;
    for (uint32_t handle : handles)
        inputs.push_back(lookupInput(handle, SamplingPath::Cubic));
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), handles.size());
    for (const SamplingResult& result : results) {
        EXPECT_EQ(result.resident, 0u);
        EXPECT_EQ(components(result.value), CallerDefault);
    }
    ASSERT_EQ(readRequestCount(context), handles.size());
    ASSERT_EQ(loadedByPass(*loader_, nullptr, block), handles.size());
    EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 4 * handles.size());

    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));
    for (size_t i = 0; i < handles.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "texture " << handles[i] << ": " << descriptors[i].name);
        // The texture object is an array of 1 x 1 texels with 4 channels of 8 bits, and its texel is zero.
        hipTextureObject_t texture{};
        ASSERT_EQ(hipMemcpy(&texture, context.textures + handles[i], sizeof(texture), hipMemcpyDeviceToHost),
                  hipSuccess);
        ASSERT_NE(texture, hipTextureObject_t{});
        hipResourceDesc resource{};
        ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, texture), hipSuccess);
        ASSERT_EQ(resource.resType, hipResourceTypeArray);
        hipChannelFormatDesc channel{};
        hipExtent extent{};
        unsigned int flags = 0;
        ASSERT_EQ(hipArrayGetInfo(&channel, &extent, &flags, resource.res.array.array), hipSuccess);
        EXPECT_EQ(extent.width, 1u);
        EXPECT_EQ(extent.height, 1u);
        EXPECT_EQ(channel.x, 8);
        EXPECT_EQ(channel.w, 8);
        std::array<uint8_t, 4> stored{1, 1, 1, 1};
        ASSERT_EQ(hipMemcpy2DFromArray(stored.data(), stored.size(), resource.res.array.array, 0, 0,
                                       stored.size(), 1, hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(stored, texel);
        hipTextureDesc returned{};
        ASSERT_EQ(hipGetTextureObjectTextureDesc(&returned, texture), hipSuccess);
        EXPECT_EQ(returned.sRGB, descriptors[i].desc.sRGB ? 1 : 0);
        EXPECT_EQ(returned.normalizedCoords, descriptors[i].desc.normalizedCoords ? 1 : 0);

        ASSERT_NO_FATAL_FAILURE(expectZeroAndResident(harness_, block, zeroTexelLookups(handles[i])));
    }
    // No lookup recorded a request: each one found its texture resident.
    ASSERT_NO_FATAL_FAILURE(expectNoRequest(context));
    EXPECT_EQ(loader_->processRequests(nullptr, block).numTasksTotal(), 0) << "the launch asked for nothing";
}

// The texture of an image whose read failed, through each lookup, with the descriptors and the lookups of the
// test above. The image is a float image with 3 channels and 3 mip levels, and none of its texels is zero. The
// loader gives the texture one texel of zero with 4 channels of 8 bits: each lookup returns zero in each
// channel, alpha too, and says "resident". No lookup returns the default color of the caller, and none
// records a request. The sampler record says what the texture object is: 1 x 1 texels and one mip level.
TEST_F(TextureSamplingTest, ATextureWhoseReadFailedIsZeroThroughEachLookup) {
    const auto descriptors = zeroTexelDescriptors();
    std::vector<uint32_t> handles;
    std::vector<TextureDescriptor> descs;
    for (size_t i = 0; i < descriptors.size(); ++i) {
        SCOPED_TRACE(descriptors[i].name);
        auto source = std::make_shared<TypedImageSource>();
        source->info.width = source->info.height = 4;
        source->info.numChannels = 3;
        source->info.numMipLevels = 3;
        source->info.format = HIP_AD_FORMAT_FLOAT;
        source->info.isValid = true;
        for (unsigned int level = 0; level < 3; ++level) {
            const size_t side = size_t{4} >> level;
            const std::vector<float> texels(side * side * 3, .75f);
            source->mipPixels.emplace_back(texels.size() * sizeof(float));
            std::memcpy(source->mipPixels.back().data(), texels.data(), source->mipPixels.back().size());
        }
        // The read of level 0 fails for one half of the textures, and the read of level 1 for the other half:
        // the load of these copied level 0 into a mipmapped array before.
        source->failReadLevel = static_cast<unsigned int>(i % 2);
        TextureDescriptor desc = descriptors[i].desc;
        desc.maxAnisotropy = 1 + static_cast<unsigned int>(i % 16);
        descs.push_back(desc);
        uint32_t handle = InvalidTextureId;
        ASSERT_NO_THROW(handle = loader_->createTexture(source, desc));
        ASSERT_EQ(handle, handles.size());
        handles.push_back(handle);
    }

    // The first launch requests each texture.
    DeviceContextBlock block;
    const DeviceContext& context = hip_demand::deviceContext(block);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    std::vector<SamplingInput> inputs;
    for (uint32_t handle : handles)
        inputs.push_back(lookupInput(handle, SamplingPath::LinearMip));
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness_.sample(block, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), handles.size());
    for (const SamplingResult& result : results) {
        EXPECT_EQ(result.resident, 0u);
        EXPECT_EQ(components(result.value), CallerDefault);
    }
    ASSERT_EQ(readRequestCount(context), handles.size());

    // The pass does not throw, and each texture is resident after it.
    Ticket ticket;
    ASSERT_NO_THROW(ticket = loader_->processRequests(nullptr, block));
    EXPECT_EQ(ticket.numTasksTotal(), static_cast<int>(handles.size()));
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ(stats.numResidentTextures, handles.size());
    EXPECT_EQ(stats.residentTextureBytes, 4 * handles.size());
    EXPECT_EQ(stats.numFailedReads, handles.size());
    EXPECT_EQ(stats.numFailedRequests, 0u);

    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    ASSERT_NO_FATAL_FAILURE(writeRequestCanary(context));
    for (size_t i = 0; i < handles.size(); ++i) {
        SCOPED_TRACE(testing::Message() << "texture " << handles[i] << ": " << descriptors[i].name);
        // The record, as a kernel reads it: the size and the levels of the texture object, the mip tail at
        // level 0, the anisotropy and the modes of the descriptor, and the handle of the table.
        ASSERT_EQ(harness_.sample(block, {inputFor(handles[i], SamplingPath::PagingSampler, 0, 0),
                                          inputFor(handles[i], SamplingPath::PagingSamplerDesc, 0, 0)},
                                  results), hipSuccess);
        ASSERT_EQ(results.size(), 2u);
        EXPECT_EQ(results[0].resident, 1u);
        EXPECT_EQ(components(results[0].value), (std::array<float, 4>{1, 1, 1, 0}));
        EXPECT_EQ(results[1].resident, 1u);
        EXPECT_EQ(components(results[1].value),
                  (std::array<float, 4>{static_cast<float>(descs[i].maxAnisotropy),
                                        static_cast<float>(descs[i].addressMode[0]),
                                        descs[i].mipmapFilterMode == hipFilterModeLinear ? 1.f : 0.f, 1.f}));
        // The texture object is a plain array of 1 x 1 texels with 8 bits for each channel.
        hipTextureObject_t texture{};
        ASSERT_EQ(hipMemcpy(&texture, context.textures + handles[i], sizeof(texture), hipMemcpyDeviceToHost),
                  hipSuccess);
        ASSERT_NE(texture, hipTextureObject_t{});
        hipResourceDesc resource{};
        ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, texture), hipSuccess);
        ASSERT_EQ(resource.resType, hipResourceTypeArray);
        hipChannelFormatDesc channel{};
        hipExtent extent{};
        unsigned int flags = 0;
        ASSERT_EQ(hipArrayGetInfo(&channel, &extent, &flags, resource.res.array.array), hipSuccess);
        EXPECT_EQ(extent.width, 1u);
        EXPECT_EQ(extent.height, 1u);
        EXPECT_EQ(channel.x, 8);

        ASSERT_NO_FATAL_FAILURE(expectZeroAndResident(harness_, block, zeroTexelLookups(handles[i])));
    }
    ASSERT_NO_FATAL_FAILURE(expectNoRequest(context));
    EXPECT_EQ(loader_->processRequests(nullptr, block).numTasksTotal(), 0) << "the launch asked for nothing";
    EXPECT_EQ(loader_->getStatistics().numFailedReads, handles.size()) << "no later pass read an image again";
}

TEST_F(SamplingHarnessDeviceTest, GetMipLevelMatchesOptixToolkitFootprint) {
    TextureSamplingHarness harness;
    std::filesystem::path module;
    ASSERT_NO_THROW(module = samplingModulePath());
    ASSERT_EQ(harness.open(module), hipSuccess);
    struct Case { float2 ddx, ddy; float invAnisotropy, expected; };
    // 8x8 texture: a one-texel footprint is level 0, a four-texel footprint is level 2, and a
    // 4:1 anisotropic footprint is level 2 isotropically but level 0 with anisotropy 4.
    const Case cases[]{{{1.f / 8, 0}, {0, 1.f / 8}, 1.f, 0.f},
                       {{.5f, 0}, {0, .5f}, 1.f, 2.f},
                       {{.5f, 0}, {0, 1.f / 8}, 1.f, 2.f},
                       {{.5f, 0}, {0, 1.f / 8}, .25f, 0.f},
                       {{1.f / 16, 0}, {0, 1.f / 16}, 1.f, -1.f}};
    std::vector<SamplingInput> inputs;
    for (const auto& c : cases) {
        SamplingInput input = inputFor(0, SamplingPath::MipLevel, 8, 8, c.invAnisotropy);
        input.ddx = c.ddx;
        input.ddy = c.ddy;
        inputs.push_back(input);
    }
    std::vector<SamplingResult> results;
    ASSERT_EQ(harness.sample(DeviceContextBlock{}, inputs, results), hipSuccess);
    ASSERT_EQ(results.size(), std::size(cases));
    for (size_t i = 0; i < std::size(cases); ++i)
        EXPECT_NEAR(results[i].value.x, cases[i].expected, 1e-5f) << "case=" << i;
    EXPECT_EQ(harness.close(), hipSuccess);
}

// An image of 8 x 8 texels with 4 levels. Each texel of each level has its own value.
TypedImageSource makeTexelPatternMipSource(bool floating) {
    TypedImageSource source;
    source.info.width = source.info.height = 8;
    source.info.numChannels = 4;
    source.info.numMipLevels = 4;
    source.info.format = floating ? HIP_AD_FORMAT_FLOAT : HIP_AD_FORMAT_UNSIGNED_INT8;
    source.info.isValid = true;
    for (unsigned int level = 0; level < 4; ++level) {
        const unsigned int side = 8u >> level;
        auto& pixels = source.mipPixels.emplace_back();
        for (unsigned int y = 0; y < side; ++y) {
            for (unsigned int x = 0; x < side; ++x) {
                const auto color = floating
                    ? packed<float>({-2 + .25f*x + .125f*y + level, .5f*x - .25f*y, 1 + level - .125f*x, .0625f*(x + 8*y)})
                    : packed<uint8_t>({static_cast<uint8_t>(17 + 29*x + 7*y + 61*level), static_cast<uint8_t>(13 + 11*x + 23*y + 3*level),
                                       static_cast<uint8_t>(200 - 9*x - 13*y - 31*level), static_cast<uint8_t>(251 - 5*x - 17*y)});
                pixels.insert(pixels.end(), color.begin(), color.end());
            }
        }
    }
    source.pixels = source.mipPixels.front();
    return source;
}

// Five ids of one image, 8-bit and float, each with another descriptor: wrap, clamp, mirror on one axis and
// border on the other, the linear filter, and the linear mip filter. One request makes each id resident. Each
// id samples with its own descriptor:
//  - The id with wrap and the id with clamp are equal to the host reference of their address mode, at centers
//    of texels outside 0 to 1, at the levels 0 and 1.
//  - Each id is bit-equal to the texture of a control loader that has this image with this descriptor alone,
//    through tex2DLod, tex2DGrad, tex2DCubic and tex2DGradLinearMip. The control does not depend on the mip
//    blend of the card.
//  - The ids differ from each other.
TEST_F(TextureSamplingTest, TwoIdsOfOneImageSampleWithTheirOwnDescriptor) {
    for (bool floating : {false, true}) {
        SCOPED_TRACE(floating ? "float texels" : "8-bit texels");
        const auto source = std::make_shared<TypedImageSource>(makeTexelPatternMipSource(floating));
        std::vector<TextureDescriptor> descs(5);
        for (auto& desc : descs)
            desc.filterMode = desc.mipmapFilterMode = hipFilterModePoint;
        descs[1].addressMode[0] = descs[1].addressMode[1] = hipAddressModeClamp;
        descs[2].addressMode[0] = hipAddressModeMirror;
        descs[2].addressMode[1] = hipAddressModeBorder;
        descs[3].filterMode = hipFilterModeLinear;
        descs[4].mipmapFilterMode = hipFilterModeLinear;

        // The lookups of an id: centers of texels on three widths of the levels 0 and 1, and then points between
        // texels at a level and between two levels, through the four lookups.
        size_t centers = 0;
        const auto lookups = [&](uint32_t id) {
            std::vector<SamplingInput> inputs;
            for (unsigned int level : {0u, 1u}) {
                const int side = 8 >> level;
                for (int i = -side; i < 2 * side; ++i) {
                    const int j = ((i + side) * 5 + 3) % (3 * side) - side;
                    inputs.push_back(inputFor(id, SamplingPath::Lod, (i + .5f) / side, (j + .5f) / side, float(level)));
                }
            }
            centers = inputs.size();
            const std::array<std::array<float, 2>, 3> points{{{.3125f, .4375f}, {1.1875f, -.3125f}, {-.5625f, 1.6875f}}};
            for (SamplingPath path : {SamplingPath::Lod, SamplingPath::Gradient, SamplingPath::Cubic, SamplingPath::LinearMip}) {
                for (float lod : {0.f, .5f, 1.25f}) {
                    for (const auto& uv : points) {
                        auto input = inputFor(id, path, uv[0], uv[1],
                                              path == SamplingPath::Cubic ? 2.f : path == SamplingPath::LinearMip ? 1.f : lod);
                        input.ddx = {std::exp2(lod) / 8, 0};
                        input.ddy = {0, std::exp2(lod) / 8};
                        inputs.push_back(input);
                    }
                }
            }
            return inputs;
        };
        // One launch that samples the id, the pass of its request, and the lookups of the id.
        const auto loadAndSample = [&](DemandTextureLoader& loader, uint32_t id, size_t loaded, DeviceContextBlock& block,
                                       std::vector<SamplingResult>& results) {
            loader.launchPrepare(nullptr, block);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            std::vector<SamplingResult> miss;
            ASSERT_EQ(harness_.sample(block, {inputFor(id, SamplingPath::Lod, .5f, .5f)}, miss), hipSuccess);
            ASSERT_EQ(miss[0].resident, 0u);
            ASSERT_EQ(loadedByPass(loader, nullptr, block), loaded);
            loader.launchPrepare(nullptr, block);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            ASSERT_EQ(harness_.sample(block, lookups(id), results), hipSuccess);
        };

        std::vector<uint32_t> ids;
        for (const auto& desc : descs)
            ids.push_back(loader_->createTexture(source, desc));
        std::vector<std::vector<SamplingResult>> shared(descs.size());
        ASSERT_NO_FATAL_FAILURE(loadAndSample(*loader_, ids[0], descs.size(), block_, shared[0]));
        EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0, 1, 2, 3})) << "one read of each level for the five ids";
        for (size_t i = 1; i < descs.size(); ++i)
            ASSERT_EQ(harness_.sample(block_, lookups(ids[i]), shared[i]), hipSuccess);

        // The host reference of the address mode, for the id with wrap and the id with clamp.
        for (size_t i : {size_t(0), size_t(1)}) {
            const auto inputs = lookups(ids[i]);
            for (size_t k = 0; k < centers; ++k) {
                SCOPED_TRACE(testing::Message() << "id " << ids[i] << " lookup " << k << " u=" << inputs[k].u << " v=" << inputs[k].v);
                expectSample(shared[i][k], spatialPixel(*source, static_cast<unsigned int>(inputs[k].lod), inputs[k].u,
                                                        inputs[k].v, descs[i]));
            }
        }
        // The ids differ.
        const auto different = [&](size_t a, size_t b) {
            size_t count = 0;
            for (size_t k = 0; k < shared[a].size(); ++k)
                count += std::memcmp(&shared[a][k].value, &shared[b][k].value, sizeof(float4)) != 0 ? 1 : 0;
            return count;
        };
        for (size_t i = 1; i < descs.size(); ++i)
            EXPECT_GT(different(0, i), 0u) << "the id " << ids[i] << " samples as the id " << ids[0];
        EXPECT_GT(different(1, 2), 0u);

        // The control: a loader that has this image with this descriptor alone.
        for (size_t i = 0; i < descs.size(); ++i) {
            SCOPED_TRACE(testing::Message() << "the id " << ids[i] << " against its control loader");
            Options options;
            options.maxTextures = 4;
            options.maxRequests = 16;
            options.maxThreads = 1;
            DemandTextureLoader control(options);
            const auto controlSource = std::make_shared<TypedImageSource>(makeTexelPatternMipSource(floating));
            const uint32_t controlId = control.createTexture(controlSource, descs[i]);
            DeviceContextBlock block;
            std::vector<SamplingResult> alone;
            ASSERT_NO_FATAL_FAILURE(loadAndSample(control, controlId, 1, block, alone));
            ASSERT_EQ(alone.size(), shared[i].size());
            size_t notEqual = 0;
            for (size_t k = 0; k < alone.size(); ++k)
                notEqual += alone[k].resident != 1 || shared[i][k].resident != 1 ||
                            std::memcmp(&alone[k].value, &shared[i][k].value, sizeof(float4)) != 0 ? 1 : 0;
            EXPECT_EQ(notEqual, 0u) << "of " << alone.size() << " lookups";
        }
        loader_->unloadTexture(ids[0]);
        EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
    }
}

} // namespace
} }
