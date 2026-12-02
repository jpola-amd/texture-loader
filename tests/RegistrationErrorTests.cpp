// SPDX-License-Identifier: MIT
#include "TestUtils.h"
#include "TextureSamplingHarness.h"
#include <DemandLoading/Internal/HipCalls.h>
#include <ImageSource/ImageSource.h>
#include <ImageSource/TextureInfo.h>
#include <array>
#include <atomic>
#include <climits>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace hip_demand {
namespace test {
namespace {
using internal::HipOperation;
using internal::HipFaultState;

class RegistrationSource : public ImageSource {
public:
    RegistrationSource() {
        info.width = info.height = 2;
        info.numChannels = 4;
        info.numMipLevels = 1;
        info.isValid = true;
        pixels.fill(63);
    }
    void open(TextureInfo* output) override {
        if (throwOpen) throw std::runtime_error("Injected source open failure");
        if (throwAllocation) throw std::bad_alloc();
        if (throwNonstandard) throw 7;
        opened = !failOpen;
        if (output) *output = info;
    }
    void close() override { opened = false; }
    bool isOpen() const override { return opened; }
    const TextureInfo& getInfo() const override { return info; }
    bool readMipLevel(char* dest, unsigned int mip, unsigned int width,
                      unsigned int height, hipStream_t = nullptr) override {
        ++reads;
        // 2 x 2 texels. With info.numMipLevels = 2 the image has the level 1 x 1 too.
        const unsigned int side = mip == 0 ? 2 : 1;
        if (failRead || mip >= info.numMipLevels || mip > 1 || width != side || height != side) return false;
        std::memcpy(dest, pixels.data(), side * side * 4);
        return true;
    }
    bool readTile(char*, unsigned int, const Tile&, hipStream_t) override { return false; }
    bool readBaseColor(float4&) override { return false; }
    unsigned long long getNumBytesRead() const override { return reads * pixels.size(); }
    double getTotalReadTime() const override { return 0; }
    unsigned long long getHash(hipStream_t = nullptr) const override {
        if (throwHash) throw std::runtime_error("Injected source hash failure");
        return hash;
    }
    TextureInfo info;
    std::array<unsigned char, 16> pixels;
    unsigned long long hash = 0;
    bool opened = false, failOpen = false, failRead = false;
    bool throwOpen = false, throwHash = false, throwAllocation = false, throwNonstandard = false;
    unsigned int reads = 0;
};

struct ScopedFaults {
    std::shared_ptr<HipFaultState> state = std::make_shared<HipFaultState>();
    ScopedFaults() { internal::setHipFaultState(state); }
    ~ScopedFaults() { internal::setHipFaultState(nullptr); }
};

Options smallOptions(size_t capacity = 4) {
    Options options;
    options.maxTextures = static_cast<uint32_t>(capacity);
    options.maxRequests = 8;
    options.maxThreads = 2;
    options.enableEviction = false;
    return options;
}

// The descriptor of the tests: the point filter. The image of RegistrationSource has one level, so its
// texture has one level.
TextureDescriptor singleLevel() {
    TextureDescriptor desc;
    desc.filterMode = hipFilterModePoint;
    return desc;
}

// An image source with the two levels of 2 x 2 texels (mipmapped), or with one level.
std::shared_ptr<RegistrationSource> sourceWithLevels(bool mipmapped) {
    auto source = std::make_shared<RegistrationSource>();
    source->info.numMipLevels = mipmapped ? 2 : 1;
    return source;
}

// Prepares a launch, and writes the requests on the device as the lookups of that launch record them. The block
// is that of the launch.
void recordRequests(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, DeviceContextBlock& block) {
    loader.launchPrepare(nullptr, block);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    const DeviceContext& context = deviceContext(block);
    const uint32_t count = static_cast<uint32_t>(ids.size());
    ASSERT_LE(count, context.maxRequests);
    ASSERT_EQ(hipMemcpy(context.requests, ids.data(), ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
}

// One launch with these requests, its request pass, and the launchPrepare() of the next launch. The block is
// then that of the next launch.
void request(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, size_t expected, DeviceContextBlock& block) {
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, ids, block));
    ASSERT_EQ(loadedByPass(loader, nullptr, block), expected);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
}

void request(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, size_t expected) {
    DeviceContextBlock block;
    request(loader, ids, expected, block);
}

hipTextureObject_t textureObject(const DeviceContextBlock& block, uint32_t id);

// request() for a pass that can evict. The resident count does not grow by the number of the loads then. So
// the function examines each texture of the requests: the pass loaded it when the device has its texture
// object after the next launchPrepare(). The block is then that of the next launch.
void requestWithEviction(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, DeviceContextBlock& block) {
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, ids, block));
    const Ticket ticket = loader.processRequests(nullptr, block);
    ASSERT_EQ(ticket.numTasksTotal(), static_cast<int>(ids.size()));
    ASSERT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    for (const uint32_t id : ids)
        ASSERT_NE(textureObject(block, id), hipTextureObject_t{}) << "the pass did not load the texture " << id;
}

// A request pass that must throw std::runtime_error. Gives the text of the exception, and the block of the
// next launch.
void requestThrows(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, std::string& text,
                   DeviceContextBlock& block) {
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, ids, block));
    text = thrownText<std::runtime_error>([&] { loader.processRequests(nullptr, block); });
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
}

// The texture object of an id in the table of the device, read through a block of the loader. The call makes
// no launchPrepare(): the table has what the last launchPrepare() of the loader uploaded.
hipTextureObject_t textureObject(const DeviceContextBlock& block, uint32_t id) {
    hipTextureObject_t object = 0;
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    EXPECT_EQ(hipMemcpy(&object, deviceContext(block).textures + id, sizeof(object), hipMemcpyDeviceToHost), hipSuccess);
    return object;
}

// createTexture() returns the id alone. No struct with a "valid" field and an error code exists.
TEST(RegistrationResult, CreateTextureReturnsTheId) {
    static_assert(std::is_same_v<
        decltype(std::declval<DemandTextureLoader&>().createTexture(std::shared_ptr<ImageSource>{}, TextureDescriptor{})),
        uint32_t>);
    // The two functions that only the hardware implementation has.
    static_assert(std::is_same_v<
        decltype(std::declval<hardware::DemandTextureLoaderImpl&>().createTexture(std::string{})), uint32_t>);
    static_assert(std::is_same_v<
        decltype(std::declval<hardware::DemandTextureLoaderImpl&>().createTextureFromMemory(nullptr, 0, 0, 0)), uint32_t>);
    EXPECT_EQ(InvalidTextureId, UINT32_MAX);
}

TEST(RegistrationResult, FaultRulesValidateAndCountEveryInvocation) {
    HipFaultState state;
    EXPECT_THROW(state.fail(HipOperation::Upload, hipSuccess), std::invalid_argument);
    EXPECT_THROW(state.fail(HipOperation::Upload, hipErrorUnknown, 0), std::invalid_argument);
    state.fail(HipOperation::Upload, hipErrorOutOfMemory, 2);
    state.fail(HipOperation::Upload, hipErrorInvalidValue, 3);
    EXPECT_EQ(state.before(HipOperation::Upload), hipSuccess);
    EXPECT_EQ(state.before(HipOperation::Upload), hipErrorOutOfMemory);
    EXPECT_EQ(state.before(HipOperation::Upload), hipErrorInvalidValue);
    EXPECT_EQ(state.before(HipOperation::Upload), hipSuccess);
}

class RegistrationCapacity : public HipTestFixture,
                             public testing::WithParamInterface<std::tuple<int, size_t>> {};

TEST_P(RegistrationCapacity, ExhaustionAndDeduplicationPreserveZero) {
    const auto [kind, capacity] = GetParam();
    DemandTextureLoader loader(smallOptions(capacity));
    std::vector<std::shared_ptr<RegistrationSource>> sources;
    std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    for (size_t i = 0; i < capacity; ++i) {
        SCOPED_TRACE(i + 1);
        uint32_t id = InvalidTextureId;
        if (kind == 0) {
            id = hardwareImpl(loader)->createTexture("registration-missing-" + std::to_string(i), singleLevel());
        } else if (kind == 1) {
            sources.push_back(std::make_shared<RegistrationSource>());
            id = loader.createTexture(sources.back(), singleLevel());
        } else {
            id = hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel());
        }
        ASSERT_EQ(id, i);
    }
    // The limit is std::runtime_error, and a call that throws uses no id: each next call throws too.
    for (int repeat = 0; repeat < 3; ++repeat) {
        if (kind == 0)
            EXPECT_THROW(hardwareImpl(loader)->createTexture("one-too-many"), std::runtime_error);
        else if (kind == 1)
            EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), TextureDescriptor{}), std::runtime_error);
        else
            EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4), std::runtime_error);
    }
    // A full loader still gives the id of a file name or of a source that it has.
    if (kind != 2) {
        uint32_t reused = InvalidTextureId;
        EXPECT_NO_THROW(reused = kind == 0 ? hardwareImpl(loader)->createTexture("registration-missing-0", singleLevel()) :
                                             loader.createTexture(sources.front(), singleLevel()));
        EXPECT_EQ(reused, 0u);
    }
    EXPECT_EQ(preparedContext(loader).maxTextures, capacity);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
}

INSTANTIATE_TEST_SUITE_P(AllOverloads, RegistrationCapacity,
    testing::Combine(testing::Values(0, 1, 2), testing::Values(size_t{1}, size_t{7}, size_t{4096})));

class RegistrationErrors : public HipTestFixture {};

TEST_F(RegistrationErrors, InvalidOptionsThrowBeforeHip) {
    ScopedFaults faults;
    // The two fields have 32 bits. A value above UINT32_MAX cannot be given, so 0 is the one
    // value that the constructor refuses.
    static_assert(std::is_same_v<decltype(Options::maxTextures), uint32_t>);
    static_assert(std::is_same_v<decltype(Options::maxRequests), uint32_t>);
    for (bool textures : {false, true}) {
        SCOPED_TRACE(textures ? "maxTextures=0" : "maxRequests=0");
        auto options = smallOptions();
        (textures ? options.maxTextures : options.maxRequests) = 0;
        const std::string text = thrownText<std::invalid_argument>([&] { DemandTextureLoader loader(options); });
        EXPECT_NE(text.find(textures ? "Options::maxTextures" : "Options::maxRequests"), std::string::npos) << text;
    }
    // The constructor refused each of them before its first HIP call.
    EXPECT_TRUE(faults.state->records().empty());
}

// The hardware implementation takes options with the tag of the hardware backend only. It refuses
// the tag of the VMM backend, no backend, and a value that names no backend, before its first HIP
// call. The one class selects the implementation by the tag, so it gives this implementation no
// other tag: the test makes the implementation alone. LoaderClassTest has the tags of the class.
TEST_F(RegistrationErrors, OptionsOfAnotherBackendThrowBeforeHip) {
    ScopedFaults faults;
    for (Backend backend : {Backend::Vmm, Backend::None, static_cast<Backend>(7)}) {
        SCOPED_TRACE(testing::Message() << "backend " << static_cast<uint32_t>(backend));
        auto options = smallOptions();
        options.backend = backend;
        const std::string text =
            thrownText<std::invalid_argument>([&] { hardware::DemandTextureLoaderImpl loader(options); });
        EXPECT_NE(text.find("Options::backend"), std::string::npos) << text;
        EXPECT_NE(text.find("Backend::HardwareTextures"), std::string::npos) << text;

        // The tag comes first: the text names the tag also when another field is wrong.
        options.maxTextures = 0;
        const std::string first =
            thrownText<std::invalid_argument>([&] { hardware::DemandTextureLoaderImpl loader(options); });
        EXPECT_NE(first.find("Options::backend"), std::string::npos) << first;
    }
    EXPECT_TRUE(faults.state->records().empty());

    // The control: the same options with the tag of the hardware backend make the implementation.
    auto options = smallOptions();
    ASSERT_EQ(options.backend, Backend::HardwareTextures);
    EXPECT_NO_THROW(hardware::DemandTextureLoaderImpl loader(options));
    EXPECT_FALSE(faults.state->records().empty());
}

// Three textures of 16 bytes each, loaded one after the other. With a budget the loader evicts for
// each load. With the budget 0 it evicts nothing: 0 is "no limit", and it is the default.
TEST_F(RegistrationErrors, ABudgetOfZeroBytesIsNoLimit) {
    EXPECT_EQ(Options{}.maxTextureBytes, 0u);
    struct Case { size_t budget; size_t resident; };
    for (const Case& expected : {Case{0, 3}, Case{16, 1}, Case{32, 2}, Case{SIZE_MAX, 3}}) {
        SCOPED_TRACE(testing::Message() << "maxTextureBytes " << expected.budget);
        auto options = smallOptions();
        options.enableEviction = true;
        options.hardware.minResidentFrames = 0;
        options.maxTextureBytes = expected.budget;
        DemandTextureLoader loader(options);
        EXPECT_EQ(hardwareImpl(loader)->getMaxTextureMemory(), expected.budget);
        for (int i = 0; i < 3; ++i) {
            const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
            DeviceContextBlock block;
            ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {id}, block));
        }
        EXPECT_EQ(loader.getStatistics().numResidentTextures, expected.resident);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u * expected.resident);
    }
}

// The hardware loader ignores Options::vmm. It does not examine the group: a value that the VMM
// loader refuses is no error. And no field of the group changes what the loader does: the eviction
// is the same with each field set to another value.
TEST_F(RegistrationErrors, TheHardwareLoaderIgnoresTheVmmOptions) {
    for (bool changed : {false, true}) {
        SCOPED_TRACE(changed ? "Options::vmm with other values" : "Options::vmm with its defaults");
        auto options = smallOptions();
        options.enableEviction = true;
        options.hardware.minResidentFrames = 0;
        options.maxTextureBytes = 16;  // One texture.
        if (changed) {
            options.vmm.maxVirtualPages = 0;         // The VMM loader refuses 0.
            options.vmm.strictPhysicalLimit = true;  // The VMM loader then maps nothing beyond the budget.
            options.vmm.maxEvictedPages = 0;         // In the VMM loader, 0 turns the eviction off.
            options.vmm.enableCascades = true;
            options.vmm.coalesceWhiteBlackTiles = true;
            options.vmm.preloadTextures = true;
        }
        std::unique_ptr<DemandTextureLoader> created;
        ASSERT_NO_THROW(created = std::make_unique<DemandTextureLoader>(options));
        DemandTextureLoader& loader = *created;
        const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
        const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
        // No lookup before the first launch finds a resident texture: nothing was preloaded.
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {a}, block));
        ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {b}, block));
        // The load of b evicted a.
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
        EXPECT_EQ(textureObject(block, a), hipTextureObject_t{});
        EXPECT_NE(textureObject(block, b), hipTextureObject_t{});
    }
}

TEST_F(RegistrationErrors, InitializationHipErrorThrowsRuntimeErrorWithTheHipError) {
    ScopedFaults faults;
    faults.state->fail(HipOperation::GetDevice, hipErrorInvalidDevice);
    const std::string text = thrownText<std::runtime_error>([] { DemandTextureLoader loader(smallOptions()); });
    EXPECT_TRUE(namesHipError(text, hipErrorInvalidDevice)) << text;
    ASSERT_EQ(faults.state->records().size(), 1u);
    EXPECT_EQ(faults.state->records().front().error, hipErrorInvalidDevice);
}

TEST_F(RegistrationErrors, InvalidDataMetadataAndDescriptorsDoNotConsumeCapacity) {
    DemandTextureLoader loader(smallOptions(1));
    unsigned char pixel[4]{};
    EXPECT_THROW(loader.createTexture(std::shared_ptr<ImageSource>{}, TextureDescriptor{}), std::invalid_argument);
    EXPECT_THROW(hardwareImpl(loader)->createTexture(""), std::invalid_argument);
    EXPECT_THROW(hardwareImpl(loader)->createTexture(std::string("bad\0name", 8)), std::invalid_argument);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(nullptr, 1, 1, 4), std::invalid_argument);
    for (const auto& dimensions : {std::array<int, 3>{0, 1, 1}, {-1, 1, 1}, {1, 0, 1},
                                  {1, -1, 1}, {1, 1, 0}, {1, 1, 5}, {INT32_MAX, INT32_MAX, 4}}) {
        SCOPED_TRACE(testing::Message() << dimensions[0] << "x" << dimensions[1] << "x" << dimensions[2]);
        EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel, dimensions[0], dimensions[1], dimensions[2]),
                     std::invalid_argument);
    }
    for (int invalid = 0; invalid < 7; ++invalid) {
        SCOPED_TRACE(testing::Message() << "metadata " << invalid);
        auto source = std::make_shared<RegistrationSource>();
        switch (invalid) {
        case 0: source->info.width = 0; break;
        case 1: source->info.height = UINT32_MAX; break;
        case 2: source->info.numChannels = 5; break;
        case 3: source->info.isValid = false; break;
        case 4: source->info.format = static_cast<hipArray_Format>(-1); break;
        case 5: source->info.width = source->info.height = INT32_MAX; break;
        case 6:
            source->info.width = source->info.height = INT32_MAX;
            source->info.format = HIP_AD_FORMAT_FLOAT;
            break;
        }
        EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), std::invalid_argument);
    }
    for (int invalid = 0; invalid < 5; ++invalid) {
        SCOPED_TRACE(testing::Message() << "descriptor " << invalid);
        TextureDescriptor desc;
        if (invalid == 0) desc.filterMode = static_cast<hipTextureFilterMode>(-1);
        if (invalid == 1) desc.mipmapFilterMode = static_cast<hipTextureFilterMode>(-1);
        if (invalid == 2) desc.addressMode[1] = static_cast<hipTextureAddressMode>(-1);
        if (invalid == 3) desc.maxAnisotropy = 0;
        if (invalid == 4) desc.maxAnisotropy = 17;
        EXPECT_THROW(hardwareImpl(loader)->createTexture("lazy", desc), std::invalid_argument);
        EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), desc), std::invalid_argument);
        EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4, desc), std::invalid_argument);
    }
    // No call above used the one id of this loader.
    EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
    EXPECT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4), 0u);
}

// A wrong descriptor: an address mode or a filter mode that HIP does not name, and a maxAnisotropy
// outside 1 to 16. Each function that takes a descriptor examines it first, and throws
// std::invalid_argument with the name of the field. The call registers nothing, uses no id, does
// not open the image, and makes no HIP call.
TEST_F(RegistrationErrors, WrongDescriptorIsRefusedFirstAndUsesNoId) {
    struct Wrong {
        const char* field;
        TextureDescriptor desc;
    };
    std::vector<Wrong> cases;
    const auto add = [&cases](const char* field, void (*change)(TextureDescriptor&)) {
        TextureDescriptor desc;
        change(desc);
        cases.push_back({field, desc});
    };
    // HIP names the address modes 0 to 3, and the filter modes 0 and 1.
    add("addressMode[0]", [](TextureDescriptor& d) { d.addressMode[0] = static_cast<hipTextureAddressMode>(4); });
    add("addressMode[0]", [](TextureDescriptor& d) { d.addressMode[0] = static_cast<hipTextureAddressMode>(-1); });
    add("addressMode[1]", [](TextureDescriptor& d) { d.addressMode[1] = static_cast<hipTextureAddressMode>(4); });
    add("filterMode", [](TextureDescriptor& d) { d.filterMode = static_cast<hipTextureFilterMode>(2); });
    add("filterMode", [](TextureDescriptor& d) { d.filterMode = static_cast<hipTextureFilterMode>(-1); });
    add("mipmapFilterMode", [](TextureDescriptor& d) { d.mipmapFilterMode = static_cast<hipTextureFilterMode>(2); });
    add("maxAnisotropy", [](TextureDescriptor& d) { d.maxAnisotropy = 0; });
    add("maxAnisotropy", [](TextureDescriptor& d) { d.maxAnisotropy = 17; });
    // The sampler record has 5 bits for the value: 32 and 33 would be 0 and 1 there.
    add("maxAnisotropy", [](TextureDescriptor& d) { d.maxAnisotropy = 32; });
    add("maxAnisotropy", [](TextureDescriptor& d) { d.maxAnisotropy = 33; });
    add("maxAnisotropy", [](TextureDescriptor& d) { d.maxAnisotropy = UINT_MAX; });

    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(2));
    const size_t hipCalls = faults.state->records().size();
    unsigned char pixel[4]{};
    for (const Wrong& wrong : cases) {
        SCOPED_TRACE(testing::Message() << wrong.field << ", maxAnisotropy " << wrong.desc.maxAnisotropy);
        const std::string field = std::string("TextureDescriptor::") + wrong.field;
        auto source = std::make_shared<RegistrationSource>();
        std::string text = thrownText<std::invalid_argument>([&] { loader.createTexture(source, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        // The loader did not open the image and kept no reference to it.
        EXPECT_FALSE(source->opened);
        EXPECT_EQ(source->reads, 0u);
        EXPECT_EQ(source.use_count(), 1);
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTexture("lazy", wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;

        // The descriptor comes first: with a wrong first argument too, the exception names the descriptor.
        text = thrownText<std::invalid_argument>(
            [&] { loader.createTexture(std::shared_ptr<ImageSource>{}, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTexture("", wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTextureFromMemory(nullptr, 0, 0, 0, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
    }
    // No refused call made a HIP call or came to a step of the registration.
    EXPECT_EQ(faults.state->records().size(), hipCalls);
    // No refused call used an id or a place of maxTextures: the loader has its two ids, 0 and 1.
    EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
    EXPECT_EQ(loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel()), 0u);
    EXPECT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4), 1u);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4), std::runtime_error);
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);
}

// Each value that HIP names, and the two ends of maxAnisotropy, are accepted.
TEST_F(RegistrationErrors, EachValidDescriptorValueIsAccepted) {
    DemandTextureLoader loader(smallOptions(16));
    uint32_t next = 0;
    const auto accepted = [&](const TextureDescriptor& desc) {
        EXPECT_EQ(loader.createTexture(std::make_shared<RegistrationSource>(), desc), next);
        ++next;
    };
    for (auto mode : {hipAddressModeWrap, hipAddressModeClamp, hipAddressModeMirror, hipAddressModeBorder}) {
        TextureDescriptor desc;
        desc.addressMode[0] = mode;
        accepted(desc);
        desc = TextureDescriptor{};
        desc.addressMode[1] = mode;
        accepted(desc);
    }
    for (auto mode : {hipFilterModePoint, hipFilterModeLinear}) {
        TextureDescriptor desc;
        desc.filterMode = mode;
        accepted(desc);
        desc = TextureDescriptor{};
        desc.mipmapFilterMode = mode;
        accepted(desc);
    }
    for (unsigned int anisotropy : {1u, 2u, 15u, 16u}) {
        TextureDescriptor desc;
        desc.maxAnisotropy = anisotropy;
        accepted(desc);
    }
    EXPECT_EQ(next, 16u);
}

TEST_F(RegistrationErrors, SourceExceptionsAndClosedSourcesRollBack) {
    DemandTextureLoader loader(smallOptions(1));
    auto source = std::make_shared<RegistrationSource>();
    source->hash = 123;
    source->throwHash = true;
    std::string text = thrownText<std::runtime_error>([&] { loader.createTexture(source, TextureDescriptor{}); });
    EXPECT_NE(text.find("Injected source hash failure"), std::string::npos) << text;
    source->throwHash = false;
    source->throwOpen = true;
    text = thrownText<std::runtime_error>([&] { loader.createTexture(source, TextureDescriptor{}); });
    EXPECT_NE(text.find("Injected source open failure"), std::string::npos) << text;
    source->throwOpen = false;
    source->throwAllocation = true;
    EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), std::bad_alloc);
    source->throwAllocation = false;
    source->throwNonstandard = true;
    EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), int);
    source->throwNonstandard = false;
    source->failOpen = true;
    EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), std::runtime_error);
    source->failOpen = false;
    // No call above used the one id of this loader, and none left the source or its hash in a map.
    EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
    EXPECT_EQ(loader.createTexture(source, TextureDescriptor{}), 0u);
    EXPECT_EQ(source->reads, 0u);
}

TEST_F(RegistrationErrors, LazyFilenameFailureIsNotRegistrationFailure) {
    DemandTextureLoader loader(smallOptions(1));
    uint32_t id = InvalidTextureId;
    ASSERT_NO_THROW(id = hardwareImpl(loader)->createTexture("registration-deliberately-missing-file.exr"));
    EXPECT_EQ(id, 0u);
    // The file cannot be read. That is no exception of the pass: the texture stays not resident, and
    // the loader logs the read that failed one time, also when the next launch requests it again.
    LoaderLogCapture log;
    request(loader, {id}, 0);
    request(loader, {id}, 0);
    const std::string text = log.stop();
    EXPECT_EQ(countLines(text, "texture 0 did not load"), 1u) << text;
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(hardwareImpl(loader)->createTexture("registration-deliberately-missing-file.exr"), id);
}

TEST_F(RegistrationErrors, LaterSourceReadFailurePreservesRegistrationAndRetry) {
    DemandTextureLoader loader(smallOptions(1));
    auto source = std::make_shared<RegistrationSource>();
    source->failRead = true;
    const uint32_t id = loader.createTexture(source, singleLevel());
    ASSERT_EQ(id, 0u);
    EXPECT_EQ(source->reads, 0u);
    LoaderLogCapture log;
    request(loader, {id}, 0);
    request(loader, {id}, 0);
    const std::string text = log.stop();
    EXPECT_EQ(countLines(text, "texture 0 did not load"), 1u) << text;
    EXPECT_EQ(source->reads, 2u);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    source->failRead = false;
    EXPECT_EQ(loader.createTexture(source, singleLevel()), id);
    request(loader, {id}, 1);
}

TEST_F(RegistrationErrors, PointerAndContentNamespacesAndUnretainedAliases) {
    alignas(RegistrationSource) unsigned char storage[sizeof(RegistrationSource)];
    DemandTextureLoader loader(smallOptions(4));
    const std::string filename = "registration-hash-namespace";
    const uint32_t file = hardwareImpl(loader)->createTexture(filename);
    auto source = std::make_shared<RegistrationSource>();
    source->hash = std::hash<std::string>{}(filename);
    const uint32_t image = loader.createTexture(source, TextureDescriptor{});
    EXPECT_NE(image, file);
    auto alias = std::make_shared<RegistrationSource>();
    alias->hash = source->hash;
    EXPECT_EQ(loader.createTexture(alias, TextureDescriptor{}), image);
    std::weak_ptr<RegistrationSource> weak = alias;
    alias.reset();
    EXPECT_TRUE(weak.expired());
    EXPECT_EQ(hardwareImpl(loader)->createTexture(filename), file);
    EXPECT_EQ(loader.createTexture(source, TextureDescriptor{}), image);

    const auto recycleSource = [&] {
        return std::shared_ptr<RegistrationSource>(new (storage) RegistrationSource,
            [](RegistrationSource* p) { p->~RegistrationSource(); });
    };
    auto reusedAddress = recycleSource();
    reusedAddress->hash = source->hash;
    EXPECT_EQ(loader.createTexture(reusedAddress, TextureDescriptor{}), image);
    reusedAddress.reset();
    reusedAddress = recycleSource();
    const uint32_t distinct = loader.createTexture(reusedAddress, TextureDescriptor{});
    EXPECT_NE(distinct, image);
    EXPECT_NE(distinct, file);
}

// unloadTexture() and updateEvictionPriority() with an id that no texture has: the call does nothing
// and makes no HIP call, and the loader logs the first such id of each function.
TEST_F(RegistrationErrors, InvalidIdOperationsPreserveResidentAndColdZero) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(1));
    auto source = std::make_shared<RegistrationSource>();
    const uint32_t zero = loader.createTexture(source, singleLevel());
    ASSERT_EQ(zero, 0u);
    EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), TextureDescriptor{}), std::runtime_error);
    // The block of a launch. The test reads the texture table of the device through it.
    DeviceContextBlock block;
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    LoaderLogCapture log;
    for (bool resident : {false, true}) {
        if (resident) request(loader, {zero}, 1, block);
        const auto object = textureObject(block, 0);
        const auto memory = loader.getStatistics().residentTextureBytes;
        // The hook records each HIP call of an unload.
        const size_t hipCalls = faults.state->records().size();
        for (uint32_t id : {InvalidTextureId, 1u, 32u, UINT32_MAX - 1}) {
            EXPECT_NO_THROW(loader.unloadTexture(id));
            EXPECT_NO_THROW(hardwareImpl(loader)->updateEvictionPriority(id, EvictionPriority::KeepResident));
        }
        EXPECT_EQ(faults.state->records().size(), hipCalls);
        request(loader, {InvalidTextureId, 1u, UINT32_MAX - 1}, 0, block);
        EXPECT_EQ(textureObject(block, 0), object);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, resident ? 1u : 0u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, memory);
        EXPECT_EQ(source->reads, resident ? 1u : 0u);
    }
    const std::string text = log.stop();
    // Eight calls of each function. The log has the first id of each function, and no other.
    EXPECT_EQ(countLines(text, "unloadTexture: no texture has the id"), 1u) << text;
    EXPECT_EQ(countLines(text, "unloadTexture: no texture has the id 4294967295"), 1u) << text;
    EXPECT_EQ(countLines(text, "updateEvictionPriority: no texture has the id"), 1u) << text;
    EXPECT_EQ(countLines(text, "updateEvictionPriority: no texture has the id 4294967295"), 1u) << text;

    // The control: the unload of the one texture makes HIP calls, and the hook has them.
    const size_t hipCalls = faults.state->records().size();
    loader.unloadTexture(zero);
    EXPECT_GT(faults.state->records().size(), hipCalls);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
}

// A registration that throws gives no id. A lookup with InvalidTextureId, or with another id that
// no texture has, does not sample and does not request texture zero.
TEST_F(RegistrationErrors, FailedRegistrationsNeverSampleOrRequestTextureZeroOnDevice) {
    DemandTextureLoader loader(smallOptions(1));
    const std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    const uint32_t zero = hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel());
    ASSERT_EQ(zero, 0u);
    EXPECT_THROW(hardwareImpl(loader)->createTexture("capacity-failed-file"), std::runtime_error);
    EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), TextureDescriptor{}), std::runtime_error);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4), std::runtime_error);
    // What a client has after a registration that threw, and the two ids beside the one texture.
    const std::array<uint32_t, 3> noTexture{InvalidTextureId, 1u, InvalidTextureId - 1};
    TextureSamplingHarness harness;
    ASSERT_EQ(harness.open(samplingModulePath()), hipSuccess);
    for (bool resident : {false, true}) {
        if (resident) request(loader, {zero}, 1);
        DeviceContextBlock block;
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block, Backend::HardwareTextures));
        const DeviceContext& context = deviceContext(block);
        const std::array<uint32_t, 8> canary{17, 18, 19, 20, 21, 22, 23, 24};
        ASSERT_EQ(hipMemcpy(context.requests, canary.data(), sizeof(canary), hipMemcpyHostToDevice), hipSuccess);
        std::vector<SamplingInput> inputs;
        for (uint32_t id : noTexture) {
            // Each lookup of the sampler, and recordTextureRequest(). For the cubic lookups lod is the filter
            // mode, and for LinearMip it is the anisotropy.
            for (SamplingPath path : {SamplingPath::Implicit, SamplingPath::Lod,
                                      SamplingPath::Gradient, SamplingPath::Cubic, SamplingPath::LinearMip,
                                      SamplingPath::OtkImplicit, SamplingPath::OtkLod, SamplingPath::OtkGradient,
                                      SamplingPath::OtkCubic, SamplingPath::RecordRequest}) {
                SamplingInput input;
                input.textureId = id;
                input.path = path;
                input.lod = 2;
                input.ddx = {.5f, 0};
                input.ddy = {0, .5f};
                input.defaultColor = {-2, .125f, 9, .5f};
                inputs.push_back(input);
            }
        }
        std::vector<SamplingResult> results;
        ASSERT_EQ(harness.sample(block, inputs, results), hipSuccess);
        ASSERT_EQ(results.size(), inputs.size());
        for (size_t i = 0; i < results.size(); ++i) {
            SCOPED_TRACE(testing::Message() << "path=" << static_cast<int>(inputs[i].path));
            const auto& result = results[i];
            if (inputs[i].path == SamplingPath::RecordRequest) {
                // No lookup: the kernel returns its start values.
                EXPECT_EQ(result.resident, 0u);
                EXPECT_FLOAT_EQ(result.value.x, -2);
                EXPECT_FLOAT_EQ(result.value.y, .125f);
                EXPECT_FLOAT_EQ(result.value.z, 9);
                EXPECT_FLOAT_EQ(result.value.w, .5f);
                continue;
            }
            // An id that no texture has gives zero and resident, not the default color.
            EXPECT_EQ(result.resident, 1u);
            EXPECT_EQ(result.value.x, 0);
            EXPECT_EQ(result.value.y, 0);
            EXPECT_EQ(result.value.z, 0);
            EXPECT_EQ(result.value.w, 0);
        }
        uint32_t count = UINT32_MAX, overflow = UINT32_MAX;
        std::array<uint32_t, 8> requests{};
        ASSERT_EQ(hipMemcpy(&count, context.requestCount, sizeof(count), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(&overflow, context.requestOverflow, sizeof(overflow), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(requests.data(), context.requests, sizeof(requests), hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(count, 0u);
        EXPECT_EQ(overflow, 0u);
        EXPECT_EQ(requests, canary);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, resident ? 1u : 0u);
        if (resident) {
            inputs.clear();
            for (SamplingPath path : {SamplingPath::Implicit, SamplingPath::Lod, SamplingPath::Gradient}) {
                SamplingInput input;
                input.textureId = zero;
                input.path = path;
                inputs.push_back(input);
            }
            ASSERT_EQ(harness.sample(block, inputs, results), hipSuccess);
            for (const auto& result : results) {
                EXPECT_EQ(result.resident, 1u);
                EXPECT_NEAR(result.value.x, 63.f / 255, 1e-6f);
                EXPECT_NEAR(result.value.y, 127.f / 255, 1e-6f);
                EXPECT_NEAR(result.value.z, 191.f / 255, 1e-6f);
                EXPECT_NEAR(result.value.w, 1, 1e-6f);
            }
        }
    }
}

// The limit of the ids in the context of a block is the number of registered textures at the launchPrepare()
// that filled the block.
TEST_F(RegistrationErrors, DeviceContextLimitIsTheNumberOfRegisteredTextures) {
    DemandTextureLoader loader(smallOptions(3));
    DeviceContextBlock first;
    loader.launchPrepare(nullptr, first);
    ASSERT_TRUE(matches(first, Backend::HardwareTextures));
    EXPECT_EQ(deviceContext(first).maxTextures, 0u);

    // The block of the next launchPrepare() has each registration of before. The loader does not change a block
    // that it filled before: the first block keeps its limit.
    const std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    const auto source = std::make_shared<RegistrationSource>();
    ASSERT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel()), 0u);
    EXPECT_EQ(preparedContext(loader).maxTextures, 1u);
    ASSERT_EQ(loader.createTexture(source, singleLevel()), 1u);
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);
    EXPECT_EQ(deviceContext(first).maxTextures, 0u);

    // A registration that failed, and a registration that returns an id of before, add no id.
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 0, 1, 4), std::invalid_argument);
    EXPECT_EQ(loader.createTexture(source, singleLevel()), 1u);
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);

    // The loader does not use an id again, so an unload does not move the limit.
    request(loader, {0u}, 1);
    loader.unloadTexture(0);
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);
    loader.unloadAll();
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);

    // With each id of the capacity registered, the limit is the capacity.
    ASSERT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel()), 2u);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4), std::runtime_error);
    const DeviceContext full = preparedContext(loader);
    EXPECT_EQ(full.maxTextures, 3u);
    EXPECT_EQ(full.maxRequests, 8u);
}

TEST_F(RegistrationErrors, ConcurrentRegistrationDeduplicatesAndExhaustsExactly) {
    DemandTextureLoader loader(smallOptions(7));
    auto source = std::make_shared<RegistrationSource>();
    // The id of each call, or InvalidTextureId for a call that threw std::runtime_error.
    std::array<uint32_t, 16> results;
    results.fill(InvalidTextureId);
    std::vector<std::thread> workers;
    for (size_t i = 0; i < results.size(); ++i)
        workers.emplace_back([&, i] { results[i] = loader.createTexture(source, singleLevel()); });
    for (auto& worker : workers) worker.join();
    for (uint32_t id : results)
        EXPECT_EQ(id, 0u);
    workers.clear();
    results.fill(InvalidTextureId);
    const unsigned char pixel = 7;
    std::atomic<size_t> otherExceptions{0};
    for (size_t i = 0; i < results.size(); ++i)
        workers.emplace_back([&, i] {
            try {
                results[i] = hardwareImpl(loader)->createTextureFromMemory(&pixel, 1, 1, 1);
            } catch (const std::runtime_error&) {
                // The limit: this call got no id.
            } catch (...) {
                ++otherExceptions;
            }
        });
    for (auto& worker : workers) worker.join();
    EXPECT_EQ(otherExceptions.load(), 0u);
    size_t successes = 0;
    std::set<uint32_t> ids;
    for (uint32_t id : results) {
        if (id != InvalidTextureId) { ++successes; ids.insert(id); }
    }
    EXPECT_EQ(successes, 6u);
    EXPECT_EQ(ids.size(), 6u);
    // The six ids are the six that were free: 1 to 6.
    ASSERT_FALSE(ids.empty());
    EXPECT_EQ(*ids.begin(), 1u);
    EXPECT_EQ(*ids.rbegin(), 6u);
}

class RegistrationInitialization : public HipTestFixture,
    public testing::WithParamInterface<std::tuple<HipOperation, size_t>> {};

TEST_P(RegistrationInitialization, PartialFailureThrowsAndTheNextLoaderWorks) {
    const auto [operation, invocation] = GetParam();
    {
        ScopedFaults faults;
        faults.state->fail(operation, hipErrorOutOfMemory, invocation);
        const std::string text = thrownText<std::runtime_error>([] { DemandTextureLoader loader(smallOptions()); });
        EXPECT_TRUE(namesHipError(text, hipErrorOutOfMemory)) << text;
        // The constructor stopped at the call that failed: that call is the last one of the hook
        // before the calls of the cleanup. A constructor that throws frees what it made, and the
        // hook has each of these calls too.
        auto records = faults.state->records();
        while (!records.empty() && records.back().operation == HipOperation::Teardown)
            records.pop_back();
        ASSERT_FALSE(records.empty());
        EXPECT_EQ(records.back().operation, operation);
        EXPECT_EQ(records.back().error, hipErrorOutOfMemory);
        EXPECT_TRUE(records.back().injected);
        // The cleanup made no call before the fault.
        for (const auto& record : records)
            EXPECT_NE(record.operation, HipOperation::Teardown);
    }
    // The constructor that threw left the device in a state that works: the next loader loads a texture.
    DemandTextureLoader loader(smallOptions());
    const unsigned char pixel[4]{63, 127, 191, 255};
    hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4, singleLevel());
    DeviceContextBlock block;
    request(loader, {0u}, 1, block);
    EXPECT_NE(textureObject(block, 0), hipTextureObject_t{});
}

INSTANTIATE_TEST_SUITE_P(Faults, RegistrationInitialization, testing::Values(
    std::make_tuple(HipOperation::GetDevice, 1u),
    std::make_tuple(HipOperation::DeviceAllocation, 1u),
    std::make_tuple(HipOperation::DeviceAllocation, 2u),
    std::make_tuple(HipOperation::DeviceAllocation, 3u),
    std::make_tuple(HipOperation::DeviceAllocation, 4u),
    std::make_tuple(HipOperation::DeviceAllocation, 5u),
    std::make_tuple(HipOperation::HostAllocation, 1u),
    std::make_tuple(HipOperation::HostAllocation, 2u),
    std::make_tuple(HipOperation::HostAllocation, 3u),
    std::make_tuple(HipOperation::HostAllocation, 4u),
    std::make_tuple(HipOperation::HostAllocation, 5u),
    std::make_tuple(HipOperation::Initialize, 1u),
    std::make_tuple(HipOperation::Initialize, 2u),
    std::make_tuple(HipOperation::Initialize, 3u),
    std::make_tuple(HipOperation::Initialize, 4u)));

// A constructor that throws frees the device memory that it allocated. Each try here allocates a
// request list of 64 MiB on the device before its fault. Without the cleanup, the 16 tries keep
// 1 GiB of device memory.
TEST_F(RegistrationErrors, AConstructorThatThrowsLeavesNoDeviceMemory) {
    auto options = smallOptions();
    options.maxRequests = 16u << 20;
    const size_t listBytes = options.maxRequests * sizeof(uint32_t);
    const auto freeDeviceMemory = [] {
        size_t free = 0, total = 0;
        EXPECT_EQ(hipMemGetInfo(&free, &total), hipSuccess);
        return free;
    };
    const size_t freeAtStart = freeDeviceMemory();
    ASSERT_GT(freeAtStart, 32 * listBytes) << "the device has too little free memory for this test";

    // The control: the free memory of the device shows the request list of a loader that lives.
    {
        DemandTextureLoader loader(options);
        const size_t freeWithLoader = freeDeviceMemory();
        ASSERT_LT(freeWithLoader + listBytes / 2, freeAtStart)
            << "hipMemGetInfo() does not show the request list, so this test can show no leak";
    }
    const size_t freeBefore = freeDeviceMemory();

    // The last device call of the constructor, and its last pinned allocation: each device buffer
    // exists at the fault, and for the second one each pinned buffer but one.
    for (const auto& fault : {std::pair<HipOperation, size_t>{HipOperation::Initialize, 4},
                              {HipOperation::HostAllocation, 5}}) {
        for (int i = 0; i < 8; ++i) {
            ScopedFaults faults;
            faults.state->fail(fault.first, hipErrorOutOfMemory, fault.second);
            EXPECT_THROW(DemandTextureLoader loader(options), std::runtime_error);
        }
    }
    const size_t freeAfter = freeDeviceMemory();
    EXPECT_GT(freeAfter + listBytes, freeBefore)
        << "the constructors that threw keep " << (freeBefore - freeAfter) / (1024 * 1024) << " MiB of device memory";
}

TEST_F(RegistrationErrors, RegistrationAllocationFailuresLeaveMapsAndIdsUnchanged) {
    for (auto operation : {HipOperation::CacheData, HipOperation::FilenameMap,
                           HipOperation::SourceMap, HipOperation::ContentMap}) {
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(1));
        faults.state->fail(operation, hipErrorOutOfMemory);
        auto source = std::make_shared<RegistrationSource>();
        source->hash = 9876;
        const unsigned char pixel = 7;
        const auto create = [&] {
            if (operation == HipOperation::CacheData)
                return hardwareImpl(loader)->createTextureFromMemory(&pixel, 1, 1, 1);
            if (operation == HipOperation::FilenameMap)
                return hardwareImpl(loader)->createTexture("transaction-lazy-file");
            return loader.createTexture(source, TextureDescriptor{});
        };
        // The hook fails the allocation of the step. It leaves the call as std::bad_alloc.
        EXPECT_THROW(create(), std::bad_alloc);
        EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        // The call that threw left no name, no source and no hash in a map: the same call registers id 0.
        EXPECT_EQ(create(), 0u);
        EXPECT_EQ(preparedContext(loader).maxTextures, 1u);
    }
}

#ifdef USE_OIIO
TEST_F(RegistrationErrors, FilenameMapRollsBackWhenSourceMapAllocationFails) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(1));
    faults.state->fail(HipOperation::SourceMap, hipErrorOutOfMemory);
    const auto path = (std::filesystem::path(getTestImagesPath()) / "checker.exr").string();
    ASSERT_TRUE(std::filesystem::exists(path));
    EXPECT_THROW(hardwareImpl(loader)->createTexture(path), std::bad_alloc);
    const uint32_t success = hardwareImpl(loader)->createTexture(path);
    EXPECT_EQ(success, 0u);
    EXPECT_EQ(hardwareImpl(loader)->createTexture(path), success);
}
#endif

TEST_F(RegistrationErrors, FaultStateIsIsolatedResetAndRetainsRawErrors) {
    std::unique_ptr<DemandTextureLoader> first;
    std::shared_ptr<HipFaultState> state;
    {
        ScopedFaults faults;
        state = faults.state;
        first = std::make_unique<DemandTextureLoader>(smallOptions());
    }
    DemandTextureLoader second(smallOptions());
    state->fail(HipOperation::AllocateArray, hipErrorInvalidValue);
    auto a = first->createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    auto b = second.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    request(second, {b}, 1);
    // The pass has one texture. It loads on the thread of the caller, so its HIP error throws.
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(recordRequests(*first, {a}, block));
    const std::string text = thrownText<std::runtime_error>([&] { first->processRequests(nullptr, block); });
    EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
    EXPECT_EQ(first->getStatistics().numResidentTextures, 0u);
    // The load stopped at the call that failed: that call is the last one of the fault state.
    const auto records = state->records();
    ASSERT_FALSE(records.empty());
    EXPECT_EQ(records.back().operation, HipOperation::AllocateArray);
    EXPECT_EQ(records.back().error, hipErrorInvalidValue);
    EXPECT_TRUE(records.back().injected);
    request(*first, {a}, 1);
    EXPECT_EQ(first->getStatistics().numResidentTextures, 1u);
}

TEST_F(RegistrationErrors, FaultStateFollowsParallelWorkerLoads) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const auto a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const auto b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    faults.state->fail(HipOperation::Upload, hipErrorOutOfMemory);
    // Two textures load on the threads of the loader. The error of one load does not throw.
    request(loader, {a, b}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 1u);
    size_t injected = 0;
    for (const auto& record : faults.state->records())
        if (record.operation == HipOperation::Upload && record.injected) ++injected;
    EXPECT_EQ(injected, 1u);
    request(loader, {a, b}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 1u);
}

// The error rule of a request pass, case 1: the pass has one texture. It loads on the thread of the
// caller, so a HIP error of the load throws std::runtime_error.
TEST_F(RegistrationErrors, APassWithOneTextureThrowsTheHipErrorOfItsLoad) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory);

    LoaderLogCapture log;
    std::string text;
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {id}, text, block));
    const std::string logged = log.stop();
    EXPECT_TRUE(namesHipError(text, hipErrorOutOfMemory)) << text;
    EXPECT_NE(text.find("texture 0"), std::string::npos) << text;
    // The caller has the exception. The log of the loader has no line for it.
    EXPECT_EQ(countLines(logged, "did not load"), 0u) << logged;
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
    EXPECT_EQ(textureObject(block, id), hipTextureObject_t{});
    // A failure on the thread of the caller does not count: the caller has the exception.
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u);

    // The texture is not resident, so the next launch requests it again. With no fault it loads.
    request(loader, {id}, 1, block);
    EXPECT_NE(textureObject(block, id), hipTextureObject_t{});
}

// The error rule of a request pass, case 2: the pass has two textures or more. They load on the
// threads of the loader. A HIP error there cannot reach the caller: the pass returns, the process
// lives, and the log of the loader has the error one time for each texture.
TEST_F(RegistrationErrors, APassWithTwoTexturesLogsTheHipErrorOfAPoolThreadOneTime) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t c = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const auto line = [](uint32_t id) { return "texture " + std::to_string(id) + " did not load"; };

    // Pass 1: the first allocation fails. One of the two loads fails, and the other one loads.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory);
    LoaderLogCapture log;
    DeviceContextBlock block;
    request(loader, {a, b}, 1, block);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 1u);
    const uint32_t failed = textureObject(block, a) == hipTextureObject_t{} ? a : b;
    const uint32_t loaded = failed == a ? b : a;
    EXPECT_NE(textureObject(block, loaded), hipTextureObject_t{});
    EXPECT_EQ(textureObject(block, failed), hipTextureObject_t{});

    // Pass 2: the texture that failed and a new one. Both allocations fail.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 1);
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 2);
    request(loader, {failed, c}, 0);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 3u);

    // Pass 3: the same two textures, and both allocations fail again.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 1);
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 2);
    request(loader, {failed, c}, 0);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    const std::string logged = log.stop();

    // Five loads failed, and each one counts: 1 for each texture and pass. The log has one line for
    // each of the two textures, with the HIP error.
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 5u);
    size_t injected = 0;
    for (const auto& record : faults.state->records())
        if (record.operation == HipOperation::AllocateArray && record.injected) ++injected;
    EXPECT_EQ(injected, 5u);
    EXPECT_EQ(countLines(logged, line(failed)), 1u) << logged;
    EXPECT_EQ(countLines(logged, line(c)), 1u) << logged;
    EXPECT_EQ(countLines(logged, line(loaded)), 0u) << logged;
    EXPECT_EQ(countLines(logged, "did not load"), 2u) << logged;
    EXPECT_EQ(countLines(logged, hipGetErrorString(hipErrorOutOfMemory)), 2u) << logged;

    // The textures are not resident, so the next launch requests them again. With no fault they load.
    request(loader, {failed, c}, 2);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 3u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 5u) << "a pass with no failure adds no count";
}

// The resident flag of a texture on the device, read through a block of the loader. A lookup of a launch
// records a request for a texture whose flag is not set.
bool residentFlag(const DeviceContextBlock& block, uint32_t id) {
    uint32_t word = 0;
    EXPECT_EQ(hipMemcpy(&word, deviceContext(block).residentFlags + id / 32, sizeof(word), hipMemcpyDeviceToHost),
              hipSuccess);
    return (word >> (id % 32)) & 1u;
}

// The ends of a pass, the load on a pool thread. The task of the pass owns the failure of its load: the
// pass waits for the pool, and the call returns the complete ticket. A request that fails there, and is
// not a failed read, is not resident after the pass, and the next launch requests it again. The log has
// it one time.
TEST_F(RegistrationErrors, ALoadThatFailsOnAPoolThreadLeavesACompleteTicket) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const auto line = [](uint32_t id) { return "texture " + std::to_string(id) + " did not load"; };

    LoaderLogCapture log;
    DeviceContextBlock block;
    for (int pass = 1; pass <= 2; ++pass) {
        SCOPED_TRACE(testing::Message() << "pass " << pass);
        // Both loads fail, each one on a thread of the pool.
        faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 1);
        faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 2);
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {a, b}, block));
        Ticket ticket;
        EXPECT_NO_THROW(ticket = loader.processRequests(nullptr, block));
        EXPECT_EQ(ticket.numTasksTotal(), 2);
        EXPECT_EQ(ticket.numTasksRemaining(), 0);
        ticket.wait();
        // 1 for each texture of a load that failed on a pool thread. A request that fails with each
        // launch counts with each launch.
        EXPECT_EQ(loader.getStatistics().numFailedRequests, 2u * pass);

        // Neither texture is resident. The device of the next launch has no flag and no texture object
        // for them, so that launch requests them again.
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        for (const uint32_t id : {a, b}) {
            EXPECT_FALSE(residentFlag(block, id)) << "texture " << id;
            EXPECT_EQ(textureObject(block, id), hipTextureObject_t{}) << "texture " << id;
        }
    }
    const std::string logged = log.stop();
    EXPECT_EQ(countLines(logged, line(a)), 1u) << logged;
    EXPECT_EQ(countLines(logged, line(b)), 1u) << logged;

    // The next pass completes. With no fault it loads both textures.
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {a, b}, block));
    Ticket ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 2);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    for (const uint32_t id : {a, b}) {
        EXPECT_TRUE(residentFlag(block, id)) << "texture " << id;
        EXPECT_NE(textureObject(block, id), hipTextureObject_t{}) << "texture " << id;
    }
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 4u) << "a pass with no failure adds no count";
}

// The ends of a pass, the thread of the caller. The call throws and returns no ticket. The next pass
// completes.
TEST_F(RegistrationErrors, APassThatThrowsOnTheThreadOfTheCallerReturnsNoTicket) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    DeviceContextBlock block;

    // The pass has one texture, so its load runs on the thread of the caller.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory);
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
    Ticket ticket;
    const std::string text =
        thrownText<std::runtime_error>([&] { ticket = loader.processRequests(nullptr, block); });
    EXPECT_TRUE(namesHipError(text, hipErrorOutOfMemory)) << text;
    EXPECT_EQ(ticket.numTasksTotal(), 0) << "the call returned no ticket";
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    // A failure on the thread of the caller throws and does not count.
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_FALSE(residentFlag(block, id));

    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
    ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 1);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_TRUE(residentFlag(block, id));
    EXPECT_NE(textureObject(block, id), hipTextureObject_t{});
}

// The eviction of a request pass runs on the thread of the caller. A HIP error of its cleanup throws
// std::runtime_error, as each HIP error of the pass on that thread.
TEST_F(RegistrationErrors, AnEvictionThatFailsThrowsOnTheThreadOfTheCaller) {
    ScopedFaults faults;
    auto options = smallOptions();
    options.enableEviction = true;
    options.hardware.minResidentFrames = 0;
    options.maxTextureBytes = 16;  // One texture of 2 x 2 texels with four bytes each.
    DemandTextureLoader loader(options);
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    request(loader, {a}, 1);
    ASSERT_EQ(loader.getStatistics().residentTextureBytes, 16u);

    // The pass for b must evict a. The first HIP call of that cleanup fails.
    faults.state->fail(HipOperation::DestroySampler, hipErrorUnknown);
    LoaderLogCapture log;
    std::string text;
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {b}, text, block));
    const std::string logged = log.stop();
    EXPECT_TRUE(namesHipError(text, hipErrorUnknown)) << text;
    EXPECT_NE(text.find("the eviction of texture 0"), std::string::npos) << text;
    // The caller has the exception, and the log has no line for it.
    EXPECT_EQ(countLines(logged, "keeps device memory"), 0u) << logged;
    // The pass loaded nothing. Texture a is not resident on the host and on the device, and the
    // loader still counts its device memory.
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(textureObject(block, a), hipTextureObject_t{});
    EXPECT_EQ(textureObject(block, b), hipTextureObject_t{});
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u) << "a failure on the thread of the caller does not count";

    // With no fault the next pass loads b. An unload of a then frees what the eviction did not.
    request(loader, {b}, 1, block);
    EXPECT_NE(textureObject(block, b), hipTextureObject_t{});
    loader.unloadTexture(a);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
}

// A HIP call of launchPrepare() that fails throws std::runtime_error. The next call uploads what
// the call that threw did not.
TEST_F(RegistrationErrors, LaunchPrepareThrowsTheHipErrorOfItsUploads) {
    // The four HIP calls of a launchPrepare() that has state to upload: the resident flags, the
    // texture objects, the sampler records, and the reset of the request count.
    for (size_t invocation = 1; invocation <= 4; ++invocation) {
        SCOPED_TRACE(testing::Message() << "HIP call " << invocation);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
        const DeviceContext& context = deviceContext(block);
        ASSERT_EQ(loadedByPass(loader, nullptr, block), 1u);
        // The texture is resident on the host. The device does not have it yet.
        ASSERT_EQ(textureObject(block, id), hipTextureObject_t{});

        const size_t callsBefore = faults.state->records().size();
        faults.state->fail(HipOperation::PrepareLaunch, hipErrorInvalidValue, invocation);
        const DeviceContextBlock blockBefore = block;
        const std::string text = thrownText<std::runtime_error>([&] { loader.launchPrepare(nullptr, block); });
        EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
        // The call stopped at the HIP call that failed.
        const auto records = faults.state->records();
        ASSERT_EQ(records.size(), callsBefore + invocation);
        EXPECT_EQ(records.back().operation, HipOperation::PrepareLaunch);
        EXPECT_TRUE(records.back().injected);
        // The call that threw left the block of the caller as it was.
        EXPECT_EQ(std::memcmp(&block, &blockBefore, sizeof(block)), 0);

        // A second call that throws, with a block that no loader filled: that block stays as the caller gave it.
        faults.state->fail(HipOperation::PrepareLaunch, hipErrorInvalidValue, 1);
        DeviceContextBlock marked;
        marked.reserved = 77;
        EXPECT_THROW(loader.launchPrepare(nullptr, marked), std::runtime_error);
        EXPECT_EQ(marked.reserved, 77u);
        EXPECT_EQ(marked.layoutVersion, 0u);
        EXPECT_EQ(deviceContext(marked).textures, nullptr);

        // With no fault the next call uploads the state: the device has the texture and no request.
        ASSERT_NO_THROW(loader.launchPrepare(nullptr, block));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(textureObject(block, id), hipTextureObject_t{});
        uint32_t resident = 0, count = UINT32_MAX;
        ASSERT_EQ(hipMemcpy(&resident, context.residentFlags, sizeof(resident), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(&count, context.requestCount, sizeof(count), hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(resident, 1u);
        EXPECT_EQ(count, 0u);
    }
}

// A HIP call of processRequests() that reads the requests of the launch and fails throws
// std::runtime_error. The pass loads nothing, and the next pass reads the same requests.
TEST_F(RegistrationErrors, ProcessRequestsThrowsTheHipErrorOfItsReadback) {
    // The four HIP calls: three copies from the device, and the wait for the stream.
    for (size_t invocation = 1; invocation <= 4; ++invocation) {
        SCOPED_TRACE(testing::Message() << "HIP call " << invocation);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        auto source = std::make_shared<RegistrationSource>();
        const uint32_t id = loader.createTexture(source, singleLevel());
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));

        faults.state->fail(HipOperation::ReadRequests, hipErrorInvalidValue, invocation);
        const std::string text = thrownText<std::runtime_error>([&] { loader.processRequests(nullptr, block); });
        EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(source->reads, 0u);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        EXPECT_EQ(loader.getStatistics().numRequests, 0u);

        // The requests are still on the device. With no fault the pass loads the texture.
        EXPECT_EQ(loadedByPass(loader, nullptr, block), 1u);
        EXPECT_EQ(loader.getStatistics().numRequests, 1u);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    }
}

class RegistrationUploadFailure : public HipTestFixture,
    public testing::WithParamInterface<std::tuple<bool, HipOperation>> {};

TEST_P(RegistrationUploadFailure, FailureRollbackCleanupAndRetry) {
    const auto [mipmapped, operation] = GetParam();
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    // mipmapped: the image has two levels, so the load allocates a mipmapped array.
    const TextureDescriptor desc = singleLevel();
    const auto texture = loader.createTexture(sourceWithLevels(mipmapped), desc);
    ASSERT_NE(texture, InvalidTextureId);
    const auto allocation = mipmapped ? HipOperation::AllocateMipmapped : HipOperation::AllocateArray;
    const auto cleanup = mipmapped ? HipOperation::FreeMipmapped : HipOperation::FreeArray;
    const auto failureOperation = operation == HipOperation::AllocateArray ? allocation : operation;
    faults.state->fail(failureOperation, hipErrorInvalidValue);
    if (failureOperation != allocation)
        faults.state->fail(cleanup, hipErrorUnknown);
    // One texture: the load is on the thread of the caller, and its HIP error throws. The text has
    // the HIP error of the load, and that of the cleanup when the cleanup failed too.
    std::string text;
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {texture}, text, block));
    EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
    EXPECT_EQ(namesHipError(text, hipErrorUnknown), failureOperation != allocation) << text;
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
    EXPECT_EQ(textureObject(block, texture), hipTextureObject_t{});
    bool primary = false, secondary = false;
    for (const auto& record : faults.state->records()) {
        if (record.operation == failureOperation && record.injected)
            primary = record.error == hipErrorInvalidValue;
        if (record.operation == cleanup && record.injected)
            secondary = record.error == hipErrorUnknown;
    }
    EXPECT_TRUE(primary) << "Required multilevel allocation must execute, not silently fall back";
    EXPECT_EQ(secondary, failureOperation != allocation);
    request(loader, {texture}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    loader.unloadTexture(texture);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
}

INSTANTIATE_TEST_SUITE_P(Faults, RegistrationUploadFailure,
    testing::Combine(testing::Bool(),
                     testing::Values(HipOperation::AllocateArray, HipOperation::Upload, HipOperation::CreateSampler)));

TEST_F(RegistrationErrors, CleanupFailureRetainsBackingUntilRetry) {
    for (auto operation : {HipOperation::DestroySampler, HipOperation::FreeArray, HipOperation::FreeMipmapped}) {
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        // The image of the FreeMipmapped case has two levels: its texture is a mipmapped array.
        const auto desc = singleLevel();
        auto handle = loader.createTexture(sourceWithLevels(operation == HipOperation::FreeMipmapped), desc);
        request(loader, {handle}, 1);
        const auto memory = loader.getStatistics().residentTextureBytes;
        faults.state->fail(operation, hipErrorUnknown);
        // unloadTexture() does not throw. The cleanup that failed goes to the log of the loader, with
        // the HIP error.
        LoaderLogCapture log;
        EXPECT_NO_THROW(loader.unloadTexture(handle));
        const std::string text = log.stop();
        EXPECT_EQ(countLines(text, "texture 0 keeps device memory"), 1u) << text;
        EXPECT_TRUE(namesHipError(text, hipErrorUnknown)) << text;
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, memory);
        loader.unloadTexture(handle);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
    }
}

// The statistics of the hardware loader: Statistics of DemandTextureLoader.h. Each test shows what
// the loader gives for a group of fields. The failure tests above show numFailedRequests.
class HardwareStatisticsTest : public HipTestFixture {};

// The 12 fields that only the VMM backend fills.
void expectNoVmmCount(const Statistics& stats) {
    EXPECT_EQ(stats.numTilesRead, 0u);
    EXPECT_EQ(stats.numBytesRead, 0u);
    EXPECT_EQ(stats.readTime, 0.0);
    EXPECT_EQ(stats.virtualTextureBytes, 0u);
    EXPECT_EQ(stats.deviceMemoryUsed, 0u);
    EXPECT_EQ(stats.bytesTransferredToDevice, 0u);
    EXPECT_EQ(stats.numEvictions, 0u);
    EXPECT_EQ(stats.residentTileBytes, 0u);
    EXPECT_EQ(stats.peakResidentTileBytes, 0u);
    EXPECT_EQ(stats.numDeniedRequests, 0u);
    EXPECT_FALSE(stats.budgetExhausted);
    EXPECT_EQ(stats.numUnloadedPages, 0u);
}

TEST_F(HardwareStatisticsTest, AFreshLoaderHasEachFieldAtZero) {
    DemandTextureLoader loader(smallOptions());
    const Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 0u);
    EXPECT_EQ(stats.numImageSources, 0u);
    EXPECT_EQ(stats.numFailedOpens, 0u);
    EXPECT_EQ(stats.numFailedReads, 0u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
    EXPECT_EQ(stats.numRequests, 0u);
    EXPECT_FALSE(stats.requestOverflow);
    expectNoVmmCount(stats);
}

// numTextures is the number of ids. Each id has an image of its own, so numImageSources is the
// same number: an image source that is registered gets the id of its first call.
TEST_F(HardwareStatisticsTest, TexturesAndImageSourcesAreTheRegisteredIds) {
    DemandTextureLoader loader(smallOptions());
    const auto source = std::make_shared<RegistrationSource>();
    const uint32_t first = loader.createTexture(source, singleLevel());
    EXPECT_EQ(loader.createTexture(source, singleLevel()), first);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 1u);
    EXPECT_EQ(stats.numImageSources, 1u);

    loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const std::array<unsigned char, 16> pixels{};
    hardwareImpl(loader)->createTextureFromMemory(pixels.data(), 2, 2, 4, singleLevel());
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 3u);
    EXPECT_EQ(stats.numImageSources, 3u);
    // A texture is registered before it is resident.
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
}

// numResidentTextures and residentTextureBytes follow the loads and the unloads. A texture of the
// tests has 2 x 2 texels of four bytes.
TEST_F(HardwareStatisticsTest, ResidentTexturesAndTheirBytesFollowLoadsAndUnloads) {
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t c = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());

    request(loader, {a, b}, 2);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 3u);
    EXPECT_EQ(stats.numResidentTextures, 2u);
    EXPECT_EQ(stats.residentTextureBytes, 32u);

    loader.unloadTexture(a);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 3u) << "an unload does not remove the texture";
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);

    request(loader, {c}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
    loader.unloadAll();
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
    expectNoVmmCount(stats);
}

// numRequests is the number of requests that the device counted for the last launch, and
// requestOverflow says that the launch had more than Options::maxRequests. Both are of the last
// pass: the next pass writes them again.
TEST_F(HardwareStatisticsTest, RequestsAndOverflowAreOfTheLastPass) {
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());

    // Two requests for one texture are two requests.
    request(loader, {a, a}, 1);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numRequests, 2u);
    EXPECT_FALSE(stats.requestOverflow);

    // A launch with three requests more than the list has room for. The device counts each request,
    // keeps the first Options::maxRequests of them and sets its overflow flag.
    DeviceContextBlock block;
    loader.launchPrepare(nullptr, block);
    const DeviceContext& context = deviceContext(block);
    ASSERT_EQ(context.maxRequests, smallOptions().maxRequests);
    const std::vector<uint32_t> ids(context.maxRequests, b);
    const uint32_t counted = context.maxRequests + 3;
    const uint32_t overflow = 1;
    ASSERT_EQ(hipMemcpy(context.requests, ids.data(), ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(context.requestCount, &counted, sizeof(counted), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(context.requestOverflow, &overflow, sizeof(overflow), hipMemcpyHostToDevice), hipSuccess);
    Ticket ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), static_cast<int>(smallOptions().maxRequests));
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numRequests, smallOptions().maxRequests + 3u) << "more than Options::maxRequests";
    EXPECT_TRUE(stats.requestOverflow);
    EXPECT_EQ(stats.numResidentTextures, 2u);

    // The next launch requests nothing.
    loader.launchPrepare(nullptr, block);
    ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 0);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numRequests, 0u);
    EXPECT_FALSE(stats.requestOverflow);
}

// The hardware loader does not fill numFailedOpens and numFailedReads. An image source that does
// not open makes createTexture() throw. A read that the image source failed leaves the texture not
// resident, with one line in the log: it is no failed request either.
TEST_F(HardwareStatisticsTest, AFailedOpenAndAFailedReadHaveNoCount) {
    DemandTextureLoader loader(smallOptions());
    auto closed = std::make_shared<RegistrationSource>();
    closed->throwOpen = true;
    EXPECT_THROW(loader.createTexture(closed, singleLevel()), std::runtime_error);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 0u);
    EXPECT_EQ(stats.numFailedOpens, 0u);

    auto source = std::make_shared<RegistrationSource>();
    source->failRead = true;
    const uint32_t id = loader.createTexture(source, singleLevel());
    request(loader, {id}, 0);
    request(loader, {id}, 0);
    EXPECT_EQ(source->reads, 2u);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 1u);
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.numFailedOpens, 0u);
    EXPECT_EQ(stats.numFailedReads, 0u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
}

// The fields of the VMM backend stay 0 and false, also after reads, an eviction and an unload.
// The image sources count the bytes that they read, and the hardware loader does not collect them.
TEST_F(HardwareStatisticsTest, TheFieldsOfTheVmmBackendStayZero) {
    auto options = smallOptions();
    options.enableEviction = true;
    options.hardware.minResidentFrames = 0;
    options.maxTextureBytes = 16;  // One texture of 2 x 2 texels with four bytes each.
    DemandTextureLoader loader(options);
    const auto first = std::make_shared<RegistrationSource>();
    const uint32_t a = loader.createTexture(first, singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {a}, block));
    // The pass for b evicts a.
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {b}, block));
    EXPECT_EQ(textureObject(block, a), hipTextureObject_t{});
    EXPECT_GT(first->getNumBytesRead(), 0u);

    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);
    expectNoVmmCount(stats);

    loader.unloadTexture(b);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    expectNoVmmCount(stats);
}

// getStatistics() makes no HIP call. The loader makes each of its HIP calls that can fail through
// its hook, and the hook records each one. The count of the records does not change with the call.
TEST_F(HardwareStatisticsTest, GetStatisticsMakesNoHipCall) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    request(loader, {a}, 1);

    const size_t before = faults.state->records().size();
    ASSERT_GT(before, 0u) << "the hook records the HIP calls of the loader";
    Statistics stats;
    for (int i = 0; i < 3; ++i)
        stats = loader.getStatistics();
    EXPECT_EQ(faults.state->records().size(), before) << "getStatistics() made a HIP call";
    EXPECT_EQ(stats.numTextures, 2u);
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.numRequests, 1u);

    // The hook still records: the next pass adds its calls.
    request(loader, {b}, 1);
    EXPECT_GT(faults.state->records().size(), before);
}

// Each HIP call of the hardware loader goes through the hook, also the calls that no test makes
// fail: hipSetDevice() of a load, the test of the mip support, hipGetMipmappedArrayLevel(), and
// the calls of the destructor. A test that says "no HIP call" counts the records, so it depends on
// that. A place that makes no HIP call leaves a record that hipCallCount() does not count.
TEST_F(RegistrationErrors, TheHookHasEachHipCallOfALoadAndOfTheDestructor) {
    ScopedFaults faults;
    const auto countOf = [&](HipOperation operation) {
        size_t count = 0;
        for (const auto& record : faults.state->records())
            count += record.operation == operation ? 1 : 0;
        return count;
    };
    {
        DemandTextureLoader loader(smallOptions());
        // A registration makes no HIP call. Its checkpoints leave records that are no HIP call.
        const size_t hipCalls = faults.state->hipCallCount();
        const size_t records = faults.state->records().size();
        ASSERT_EQ(hipCalls, records) << "each record of the constructor is a HIP call";
        const uint32_t id = loader.createTexture(sourceWithLevels(true), TextureDescriptor{});
        EXPECT_EQ(faults.state->hipCallCount(), hipCalls);
        EXPECT_GT(faults.state->records().size(), records);

        // The load of a texture with two levels, on the thread of the caller.
        request(loader, {id}, 1);
        EXPECT_GT(faults.state->hipCallCount(), hipCalls);
        EXPECT_EQ(countOf(HipOperation::SetDevice), 1u);
        // The test of the mip support: an allocation and its free. A device with no mip support
        // fails the allocation, and the load then asks for no level.
        const size_t supportCalls = countOf(HipOperation::MipmapSupport);
        EXPECT_TRUE(supportCalls == 1 || supportCalls == 2) << supportCalls;
        EXPECT_EQ(countOf(HipOperation::MipLevel), supportCalls == 2 ? 2u : 0u) << "one for each level";
        EXPECT_EQ(countOf(HipOperation::Teardown), 0u);
    }
    // The destructor: hipSetDevice(), and the free of five pinned buffers and of five device buffers.
    EXPECT_EQ(countOf(HipOperation::Teardown), 11u);
}
} // namespace
} // namespace test
} // namespace hip_demand
