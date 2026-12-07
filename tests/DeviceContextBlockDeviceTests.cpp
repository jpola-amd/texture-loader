// SPDX-License-Identifier: MIT
// Device tests of DeviceContextBlock: a kernel takes the typed context of each backend out of a block.
// The suite does not start with "Vmm", so it is a part of the run of the hardware tests.

#include "DeviceContextBlockTestData.h"
#include "TestUtils.h"

#include <cstring>

namespace {

using hip_demand::Backend;
using hip_demand::DeviceContextBlock;
using hip_demand::test::BlockDeviceResult;
using hip_demand::test::BlockFieldCount;

// A pointer value for a context field. No kernel reads through it.
template <typename T>
T* fakePointer( uintptr_t value )
{
    return reinterpret_cast<T*>( value );
}

class DeviceContextBlockDevice : public hip_demand::test::HipTestFixture
{
  protected:
    void SetUp() override
    {
        HipTestFixture::SetUp();
        if( HasFatalFailure() )
            return;
        ASSERT_EQ( hipModuleLoad( &module_, DEVICE_CONTEXT_BLOCK_KERNEL_PATH ), hipSuccess );
        ASSERT_EQ( hipMalloc( &blockInMemory_, sizeof( DeviceContextBlock ) ), hipSuccess );
        ASSERT_EQ( hipMalloc( &result_, sizeof( BlockDeviceResult ) ), hipSuccess );
    }

    void TearDown() override
    {
        if( result_ )
            EXPECT_EQ( hipFree( result_ ), hipSuccess );
        if( blockInMemory_ )
            EXPECT_EQ( hipFree( blockInMemory_ ), hipSuccess );
        if( module_ )
            EXPECT_EQ( hipModuleUnload( module_ ), hipSuccess );
        HipTestFixture::TearDown();
    }

    // Launches one thread of the kernel with the block as its argument and with a copy of the block in device memory.
    void run( const char* kernel, const DeviceContextBlock& block, BlockDeviceResult& result )
    {
        hipFunction_t function = nullptr;
        ASSERT_EQ( hipModuleGetFunction( &function, module_, kernel ), hipSuccess );
        ASSERT_EQ( hipMemcpy( blockInMemory_, &block, sizeof( block ), hipMemcpyHostToDevice ), hipSuccess );
        ASSERT_EQ( hipMemset( result_, 0xEE, sizeof( BlockDeviceResult ) ), hipSuccess );

        DeviceContextBlock argument = block;
        void*              args[]   = { &argument, &blockInMemory_, &result_ };
        ASSERT_EQ( hipModuleLaunchKernel( function, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr ), hipSuccess );
        ASSERT_EQ( hipDeviceSynchronize(), hipSuccess );
        ASSERT_EQ( hipMemcpy( &result, result_, sizeof( result ), hipMemcpyDeviceToHost ), hipSuccess );
    }

    // What each kernel must give for a block, with no regard to its backend.
    void expectBlock( const DeviceContextBlock& block, const BlockDeviceResult& result, size_t contextBytes )
    {
        EXPECT_EQ( result.argumentContextOffset, 16u );
        EXPECT_EQ( result.memoryContextOffset, 16u );
        EXPECT_EQ( result.blockBytes, sizeof( DeviceContextBlock ) );
        EXPECT_EQ( result.contextBytes, contextBytes );
        const uint32_t header[4] = { block.layoutVersion, static_cast<uint32_t>( block.backend ), block.contextBytes,
                                     block.reserved };
        for( int i = 0; i < 4; ++i )
        {
            EXPECT_EQ( result.argumentHeader[i], header[i] ) << "header field " << i;
            EXPECT_EQ( result.memoryHeader[i], header[i] ) << "header field " << i;
        }
    }

    hipModule_t         module_        = nullptr;
    DeviceContextBlock* blockInMemory_ = nullptr;
    BlockDeviceResult*  result_        = nullptr;
};

TEST_F( DeviceContextBlockDevice, AKernelReadsTheHardwareContextAtOffset16 )
{
    hip_demand::DeviceContext stored{};
    stored.residentFlags   = fakePointer<uint32_t>( 0x1010101010101010ull );
    stored.textures        = fakePointer<hip_demand::TextureObject>( 0x2020202020202020ull );
    stored.requests        = fakePointer<uint32_t>( 0x3030303030303030ull );
    stored.requestCount    = fakePointer<uint32_t>( 0x4040404040404040ull );
    stored.requestOverflow = fakePointer<uint32_t>( 0x5050505050505050ull );
    stored.maxTextures     = 0x60606060u;
    stored.maxRequests     = 0x70707070u;
    stored.samplers        = fakePointer<hip_demand::TextureSampler>( 0x8080808080808080ull );

    DeviceContextBlock block;
    block.layoutVersion = hip_demand::DeviceContextBlockLayoutVersion;
    block.backend       = Backend::HardwareTextures;
    block.contextBytes  = sizeof( stored );
    block.reserved      = 0x0BADF00Du;  // The kernel must see the field at offset 12, and not a part of the context.
    std::memcpy( block.context, &stored, sizeof( stored ) );
    ASSERT_TRUE( hip_demand::matches( block, Backend::HardwareTextures ) );

    BlockDeviceResult result;
    ASSERT_NO_FATAL_FAILURE( run( "readHardwareBlock", block, result ) );
    expectBlock( block, result, sizeof( hip_demand::DeviceContext ) );

    const uint64_t expected[8] = { 0x1010101010101010ull, 0x2020202020202020ull, 0x3030303030303030ull,
                                   0x4040404040404040ull, 0x5050505050505050ull, 0x60606060u,
                                   0x70707070u,           0x8080808080808080ull };
    for( int i = 0; i < 8; ++i )
    {
        EXPECT_EQ( result.argumentFields[i], expected[i] ) << "field " << i;
        EXPECT_EQ( result.memoryFields[i], expected[i] ) << "field " << i;
    }
}

TEST_F( DeviceContextBlockDevice, AKernelReadsTheVmmContextAtOffset16 )
{
    namespace vmm = hip_demand::vmm;
    using hip_demand::DeviceSpan;

    // Field i of the context gets the value base + i. A pointer and a length are two fields.
    const uint64_t base = 0x0101010101010100ull;
    uint64_t       expected[BlockFieldCount];
    for( uint32_t i = 0; i < BlockFieldCount; ++i )
        expected[i] = base + i;
    for( uint32_t i = 0; i < 6; ++i )  // The resource table has fields of 32 bits.
        expected[i] = 0xA0A0A000u + i;
    expected[25] = 1;  // requestIfResident

    vmm::DeviceContext stored{};
    stored.resourceTable.textureTiles = vmm::ResourceTable::Range( 0xA0A0A000u, 0xA0A0A001u );
    stored.resourceTable.textureInfos = vmm::ResourceTable::Range( 0xA0A0A002u, 0xA0A0A003u );
    stored.resourceTable.cascades     = vmm::ResourceTable::Range( 0xA0A0A004u, 0xA0A0A005u );
    stored.pageMemory                 = DeviceSpan<uint8_t>( fakePointer<uint8_t>( base + 6 ), base + 7 );
    stored.residenceBits              = DeviceSpan<uint32_t>( fakePointer<uint32_t>( base + 8 ), base + 9 );
    stored.textureInfos = DeviceSpan<vmm::DeviceTextureInfo>( fakePointer<vmm::DeviceTextureInfo>( base + 10 ), base + 11 );
    stored.referenceBits      = DeviceSpan<uint32_t>( fakePointer<uint32_t>( base + 12 ), base + 13 );
    stored.requestedResources = DeviceSpan<uint32_t>( fakePointer<uint32_t>( base + 14 ), base + 15 );
    stored.evictionCandidates = DeviceSpan<vmm::EvictionCandidate>( fakePointer<vmm::EvictionCandidate>( base + 16 ), base + 17 );
    stored.processedResources = DeviceSpan<uint32_t>( fakePointer<uint32_t>( base + 18 ), base + 19 );
    stored.lru                = DeviceSpan<uint32_t>( fakePointer<uint32_t>( base + 20 ), base + 21 );
    stored.counters           = DeviceSpan<uint32_t>( fakePointer<uint32_t>( base + 22 ), base + 23 );
    stored.pageSize           = base + 24;
    stored.requestIfResident  = true;

    DeviceContextBlock block;
    block.layoutVersion = hip_demand::DeviceContextBlockLayoutVersion;
    block.backend       = Backend::Vmm;
    block.contextBytes  = sizeof( stored );
    block.reserved      = 0x0BADF00Du;
    std::memcpy( block.context, &stored, sizeof( stored ) );
    ASSERT_TRUE( hip_demand::matches( block, Backend::Vmm ) );

    BlockDeviceResult result;
    ASSERT_NO_FATAL_FAILURE( run( "readVmmBlock", block, result ) );
    expectBlock( block, result, sizeof( vmm::DeviceContext ) );

    for( uint32_t i = 0; i < BlockFieldCount; ++i )
    {
        EXPECT_EQ( result.argumentFields[i], expected[i] ) << "field " << i;
        EXPECT_EQ( result.memoryFields[i], expected[i] ) << "field " << i;
    }
}

}  // namespace
