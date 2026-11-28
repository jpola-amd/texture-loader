// SPDX-License-Identifier: MIT
// Tests for the VMM loader's page system: shared physical pages, the remapping of virtual pages, and runs of pages
// that share one mapping.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <DemandLoading/vmm/PageSystem.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace hip_demand::vmm::test {

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

class VmmPageSystemTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        int deviceCount = 0;
        if( hipGetDeviceCount( &deviceCount ) != hipSuccess || deviceCount == 0 )
            GTEST_SKIP() << "No HIP device";
        ASSERT_EQ( hipSetDevice( 0 ), hipSuccess );
        int vmmSupported = 0;
        ASSERT_EQ( hipDeviceGetAttribute( &vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, 0 ), hipSuccess );
        if( !vmmSupported )
            GTEST_SKIP() << "No virtual memory management";
    }
};

void fillPage( const DeviceSpan<uint8_t>& page, uint8_t value )
{
    ASSERT_EQ( hipMemset( page.ptr, value, page.len ), hipSuccess );
    ASSERT_EQ( hipDeviceSynchronize(), hipSuccess );
}

// The value the page holds, or -1 when it holds more than one.
int pageValue( const DeviceSpan<uint8_t>& page )
{
    std::vector<uint8_t> host( page.len );
    if( hipMemcpy( host.data(), page.ptr, page.len, hipMemcpyDeviceToHost ) != hipSuccess )
        return -2;
    for( uint8_t byte : host )
    {
        if( byte != host[0] )
            return -1;
    }
    return host[0];
}

void evict( PageSystem& pages, std::vector<uint32_t> pageIds, uint32_t reusablePageCount )
{
    std::vector<EvictionCandidate> candidates;
    for( uint32_t pageId : pageIds )
        candidates.push_back( { pageId, 0 } );
    pages.enqueueEvictedPages( HostSpan<EvictionCandidate>( candidates.data(), candidates.size() ), reusablePageCount );
}

}  // namespace

// --- the reservation of addresses ---

// No fixture: the check and the text need no device.
TEST( VmmPageSystemReservation, PageCountIsValidatedWithoutHip )
{
    EXPECT_NO_THROW( PageSystem::validateVirtualPageCount( 1 ) );
    EXPECT_NO_THROW( PageSystem::validateVirtualPageCount( PageSystem::MAX_VIRTUAL_PAGES ) );
    EXPECT_EQ( size_t( PageSystem::MAX_VIRTUAL_PAGES ) * pageBytes, size_t( 1 ) << 40 );

    EXPECT_THROW( PageSystem::validateVirtualPageCount( 0 ), std::invalid_argument );
    EXPECT_THROW( PageSystem::validateVirtualPageCount( PageSystem::MAX_VIRTUAL_PAGES + 1 ), std::invalid_argument );
    EXPECT_THROW( PageSystem::validateVirtualPageCount( ~0u ), std::invalid_argument );

    // 4 TiB, the default the loader had. HIP 7.18 on Windows crashes when it is asked for it.
    try
    {
        PageSystem::validateVirtualPageCount( 64u * 1024u * 1024u );
        ADD_FAILURE() << "4 TiB was accepted";
    }
    catch( const std::invalid_argument& error )
    {
        const std::string text = error.what();
        EXPECT_NE( text.find( "maxVirtualPages" ), std::string::npos ) << text;
        EXPECT_NE( text.find( "67108864 (4096 GiB)" ), std::string::npos ) << text;
        EXPECT_NE( text.find( "16777216 pages of 64 KiB (1024 GiB of addresses)" ), std::string::npos ) << text;
    }
}

TEST( VmmPageSystemReservation, ErrorNamesTheSizeTheOptionAndTheHipError )
{
    const std::string text = PageSystem::reservationError( 4u * 1024u * 1024u, hipErrorOutOfMemory );
    EXPECT_NE( text.find( "256 GiB" ), std::string::npos ) << text;
    EXPECT_NE( text.find( "4194304 pages" ), std::string::npos ) << text;
    EXPECT_NE( text.find( "Options::maxVirtualPages" ), std::string::npos ) << text;
    EXPECT_NE( text.find( "hipMemAddressReserve" ), std::string::npos ) << text;
    EXPECT_NE( text.find( hipGetErrorString( hipErrorOutOfMemory ) ), std::string::npos ) << text;
    EXPECT_NE( text.find( "(code " + std::to_string( static_cast<int>( hipErrorOutOfMemory ) ) + ")" ), std::string::npos ) << text;

    // A size that is no whole number of GiB.
    const std::string small = PageSystem::reservationError( 4096, hipErrorInvalidValue );
    EXPECT_NE( small.find( "0.25 GiB" ), std::string::npos ) << small;
}

TEST_F( VmmPageSystemTest, AliasesShareOnePhysicalPage )
{
    PageSystem     pages( 16, 16 );
    const uint32_t shared = pages.map( 0 );
    pages.mapAlias( 1, shared );
    pages.mapAlias( 2, shared );
    EXPECT_EQ( pages.physicalPageCount(), 1u );
    EXPECT_EQ( pages.mappedPageCount(), 3u );

    fillPage( pages.page( 0 ), 0xAB );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xAB );
    EXPECT_EQ( pageValue( pages.page( 2 ) ), 0xAB );

    // Mapping a mapped page again, as an alias or on its own, changes nothing.
    pages.mapAlias( 0, shared );
    EXPECT_EQ( pages.map( 1 ), shared );
    EXPECT_EQ( pages.physicalPageCount(), 1u );
    EXPECT_EQ( pages.mappedPageCount(), 3u );
}

TEST_F( VmmPageSystemTest, EvictedAliasLeavesThePageToItsOtherUsers )
{
    PageSystem     pages( 16, 16 );
    const uint32_t shared = pages.map( 0 );
    pages.mapAlias( 1, shared );
    pages.mapAlias( 2, shared );
    fillPage( pages.page( 0 ), 0xAB );

    // Evicting an alias frees no physical page, so the next page is a new one, whatever the eviction asked to reuse.
    evict( pages, { 1 }, 1 );
    const uint32_t own = pages.map( 3 );
    EXPECT_NE( own, shared );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    EXPECT_EQ( pages.mappedPageCount(), 3u );
    fillPage( pages.page( 3 ), 0x11 );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0xAB );
    EXPECT_EQ( pageValue( pages.page( 2 ) ), 0xAB );

    // The evicted alias gets a page of its own next and no longer follows the shared page.
    EXPECT_NE( pages.map( 1 ), shared );
    fillPage( pages.page( 1 ), 0x22 );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0xAB );
    EXPECT_EQ( pageValue( pages.page( 3 ) ), 0x11 );

    // The last user releases it.
    evict( pages, { 0, 2 }, 0 );
    pages.map( 4 );
    EXPECT_EQ( pages.physicalPageCount(), 3u );
    EXPECT_EQ( pages.mappedPageCount(), 3u );
}

TEST_F( VmmPageSystemTest, RetainedPageOutlivesItsMappings )
{
    PageSystem     pages( 16, 16 );
    const uint32_t shared = pages.map( 0 );
    pages.retain( shared );
    pages.retain( shared );  // Idempotent.
    fillPage( pages.page( 0 ), 0xAB );

    evict( pages, { 0 }, 0 );
    pages.map( 1 );  // Processes the eviction; the retained page is not released or reused.
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    EXPECT_EQ( pages.mappedPageCount(), 1u );

    pages.mapAlias( 2, shared );
    EXPECT_EQ( pageValue( pages.page( 2 ) ), 0xAB );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
}

TEST_F( VmmPageSystemTest, UnusedPageCannotBeAliased )
{
    PageSystem     pages( 16, 16 );
    const uint32_t released = pages.map( 0 );
    evict( pages, { 0 }, 0 );
    EXPECT_THROW( pages.mapAlias( 2, released ), std::logic_error );
    EXPECT_THROW( pages.mapAlias( 2, 7 ), std::out_of_range );
}

TEST_F( VmmPageSystemTest, EvictedPagesAreRemappedToOtherPhysicalPages )
{
    // The content a page shows after it is unmapped and mapped to another physical page: ROCm's hipMemMap() leaves
    // stale translations in the device TLB, which PageSystem::invalidateDeviceTlb() clears after unmapping.
    PageSystem pages( 16, 16 );
    pages.map( 0 );
    pages.map( 1 );
    fillPage( pages.page( 0 ), 0xAA );
    fillPage( pages.page( 1 ), 0xBB );

    // Both physical pages stay reusable; page 2 and 3 get them in reverse order of eviction.
    evict( pages, { 0, 1 }, 2 );
    pages.map( 2 );
    pages.map( 3 );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    EXPECT_EQ( pages.unmappedPageCount(), 2u );
    EXPECT_EQ( pageValue( pages.page( 2 ) ), 0xBB );
    EXPECT_EQ( pageValue( pages.page( 3 ) ), 0xAA );

    // Pages 0 and 1 get their physical pages back, swapped. A write through page 0 must land in its new physical
    // page, not in the one a stale translation would still point to, which is now behind page 1.
    evict( pages, { 3, 2 }, 2 );
    pages.map( 0 );
    pages.map( 1 );
    EXPECT_EQ( pages.unmappedPageCount(), 4u );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0xBB );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xAA );
    fillPage( pages.page( 0 ), 0x01 );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0x01 );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xAA );
}

TEST_F( VmmPageSystemTest, RemappedPagesShowTheirNewPhysicalPageAfterInvalidation )
{
    // Documents the driver behaviour the page system works around, with raw VMM calls.
    int dev = 0;
    ASSERT_EQ( hipGetDevice( &dev ), hipSuccess );
    hipMemAllocationProp prop{};
    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id   = dev;
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id   = dev;
    access.flags         = hipMemAccessFlagsProtReadWrite;

    uint8_t* va = nullptr;
    ASSERT_EQ( hipMemAddressReserve( reinterpret_cast<void**>( &va ), 2 * pageBytes, pageBytes, nullptr, 0 ), hipSuccess );
    hipMemGenericAllocationHandle_t a = nullptr, b = nullptr;
    ASSERT_EQ( hipMemCreate( &a, pageBytes, &prop, 0 ), hipSuccess );
    ASSERT_EQ( hipMemCreate( &b, pageBytes, &prop, 0 ), hipSuccess );
    const auto mapAt = [&]( uint32_t page, hipMemGenericAllocationHandle_t handle ) {
        ASSERT_EQ( hipMemMap( va + page * pageBytes, pageBytes, 0, handle, 0 ), hipSuccess );
        ASSERT_EQ( hipMemSetAccess( va + page * pageBytes, pageBytes, &access, 1 ), hipSuccess );
    };
    const DeviceSpan<uint8_t> page0( va, pageBytes ), page1( va + pageBytes, pageBytes );

    mapAt( 0, a );
    mapAt( 1, b );
    fillPage( page0, 0xAA );
    fillPage( page1, 0xBB );
    ASSERT_EQ( hipMemUnmap( va, pageBytes ), hipSuccess );
    ASSERT_EQ( hipMemUnmap( va + pageBytes, pageBytes ), hipSuccess );
    mapAt( 0, b );
    mapAt( 1, a );
    PageSystem::invalidateDeviceTlb();
    EXPECT_EQ( pageValue( page0 ), 0xBB );
    EXPECT_EQ( pageValue( page1 ), 0xAA );

    ASSERT_EQ( hipMemUnmap( va, 2 * pageBytes ), hipSuccess );
    PageSystem::invalidateDeviceTlb();  // Or the next user of the address range reads these pages.
    ASSERT_EQ( hipMemRelease( a ), hipSuccess );
    ASSERT_EQ( hipMemRelease( b ), hipSuccess );
    ASSERT_EQ( hipMemAddressFree( va, 2 * pageBytes ), hipSuccess );
}

TEST_F( VmmPageSystemTest, PhysicalPagesAreLimited )
{
    PageSystem pages( 16, 2 );
    pages.map( 0 );
    pages.map( 1 );
    EXPECT_THROW( pages.map( 2 ), std::runtime_error );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    EXPECT_EQ( pages.mappedPageCount(), 2u );

    // An alias costs no physical page, and a released page makes room again.
    pages.mapAlias( 2, pages.map( 0 ) );
    EXPECT_EQ( pages.mappedPageCount(), 3u );
    evict( pages, { 1 }, 0 );
    EXPECT_NO_THROW( pages.map( 3 ) );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
}

TEST_F( VmmPageSystemTest, VirtualPagesOutsideTheAddressSpaceAreRejected )
{
    PageSystem pages( 16, 16 );
    EXPECT_THROW( pages.map( 16 ), std::out_of_range );
    EXPECT_THROW( pages.map( ~0u ), std::out_of_range );
    const uint32_t physical = pages.map( 0 );
    EXPECT_THROW( pages.mapAlias( 16, physical ), std::out_of_range );
    EXPECT_EQ( pages.mappedPageCount(), 1u );
    EXPECT_EQ( pages.page( 15 ).ptr, pages.virtualAddressSpace().ptr + 15 * pageBytes );
}

TEST_F( VmmPageSystemTest, PagesBeyondTheReusableCountAreReleased )
{
    PageSystem pages( 16, 16 );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
        pages.map( pageId );
    ASSERT_EQ( pages.physicalPageCount(), 4u );

    // One of the four is kept for reuse, the other three are released; the next mapping reuses it.
    evict( pages, { 0, 1, 2, 3 }, 1 );
    pages.map( 4 );
    EXPECT_EQ( pages.physicalPageCount(), 1u );
    EXPECT_EQ( pages.mappedPageCount(), 1u );
    EXPECT_EQ( pages.unmappedPageCount(), 4u );

    // Released pages get allocated again under their old ids.
    const uint32_t reallocated = pages.map( 5 );
    EXPECT_LT( reallocated, 4u );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    fillPage( pages.page( 5 ), 0x55 );
    EXPECT_EQ( pageValue( pages.page( 5 ) ), 0x55 );

    // Asking to reuse more pages than are evicted keeps them all.
    evict( pages, { 4, 5 }, 8 );
    pages.map( 6 );
    pages.map( 7 );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    EXPECT_EQ( pages.unmappedPageCount(), 6u );
}

TEST_F( VmmPageSystemTest, EvictingAnUnmappedPageChangesNothing )
{
    PageSystem pages( 16, 16 );
    pages.map( 0 );
    evict( pages, { 5, 0, 5 }, 2 );
    pages.map( 1 );
    EXPECT_EQ( pages.physicalPageCount(), 1u );
    EXPECT_EQ( pages.mappedPageCount(), 1u );
    EXPECT_EQ( pages.unmappedPageCount(), 1u );

    // Nothing was reserved for the pages that were not mapped.
    pages.map( 2 );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
}

TEST_F( VmmPageSystemTest, RetainedPageIsReleasedWithTheSystem )
{
    // A page retained and never mapped again is freed by the destructor, not leaked: a second system of the same
    // size can allocate its maximum afterwards.
    {
        PageSystem pages( 16, 4 );
        pages.retain( pages.map( 0 ) );
        evict( pages, { 0 }, 0 );
        pages.map( 1 );
        EXPECT_EQ( pages.physicalPageCount(), 2u );
    }
    PageSystem pages( 16, 4 );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
        EXPECT_NO_THROW( pages.map( pageId ) );
}

TEST_F( VmmPageSystemTest, AnnouncedNeighboursShareOneMapping )
{
    PageSystem pages( 64, 64 );
    pages.planRuns( { 4, 5, 6, 7, 9, 20, 21 } );
    EXPECT_EQ( pages.mappedPageCount(), 0u ) << "an announcement maps nothing";
    EXPECT_EQ( pages.allocationCount(), 0u );

    // The first page asked for brings the memory of its run; the others take their place in it.
    const uint32_t run = pages.map( 5 );
    EXPECT_EQ( pages.allocationCount(), 1u );
    EXPECT_EQ( pages.physicalPageCount(), 4u );
    EXPECT_EQ( pages.mappedPageCount(), 1u );
    EXPECT_EQ( pages.map( 4 ), run );
    EXPECT_EQ( pages.map( 6 ), run );
    EXPECT_EQ( pages.map( 7 ), run );
    EXPECT_EQ( pages.map( 6 ), run ) << "mapping a mapped page again changes nothing";
    EXPECT_EQ( pages.allocationCount(), 1u );
    EXPECT_EQ( pages.physicalPageCount(), 4u );
    EXPECT_EQ( pages.mappedPageCount(), 4u );

    // A page without an announced neighbour, and a page that was not announced, get a mapping each.
    EXPECT_NE( pages.map( 9 ), run );
    EXPECT_NE( pages.map( 12 ), run );
    EXPECT_EQ( pages.allocationCount(), 3u );
    const uint32_t secondRun = pages.map( 21 );
    EXPECT_NE( secondRun, run );
    EXPECT_EQ( pages.map( 20 ), secondRun );
    EXPECT_EQ( pages.allocationCount(), 4u );
    EXPECT_EQ( pages.physicalPageCount(), 8u );
    EXPECT_EQ( pages.mappedPageCount(), 8u );
    EXPECT_EQ( pages.pagesInUse(), 8u );

    // Every page has memory of its own.
    const std::vector<uint32_t> pageIds{ 4, 5, 6, 7, 9, 12, 20, 21 };
    for( uint32_t pageId : pageIds )
        fillPage( pages.page( pageId ), static_cast<uint8_t>( 0x40 + pageId ) );
    for( uint32_t pageId : pageIds )
        EXPECT_EQ( pageValue( pages.page( pageId ) ), 0x40 + static_cast<int>( pageId ) ) << "page " << pageId;
}

TEST_F( VmmPageSystemTest, RunsHaveAPowerOfTwoPages )
{
    // The device rounds the memory of an allocation up to a power of two pages: one run of these 7 neighbours would
    // take the memory of 8 pages.
    PageSystem pages( 64, 64 );
    pages.planRuns( { 10, 11, 12, 13, 14, 15, 16 } );
    const uint32_t four = pages.map( 10 );
    EXPECT_EQ( pages.physicalPageCount(), 4u );
    EXPECT_EQ( pages.map( 13 ), four );
    const uint32_t two = pages.map( 15 );
    EXPECT_NE( two, four );
    EXPECT_EQ( pages.map( 14 ), two );
    const uint32_t one = pages.map( 16 );
    EXPECT_NE( one, four );
    EXPECT_NE( one, two );
    EXPECT_EQ( pages.allocationCount(), 3u );
    EXPECT_EQ( pages.physicalPageCount(), 7u );
    EXPECT_EQ( pages.mappedPageCount(), 5u );
}

TEST_F( VmmPageSystemTest, RunsStopAtMappedPagesAndAtTheLongestRun )
{
    PageSystem pages( 256, 256 );
    pages.map( 10 );
    // Page 10 divides its neighbours; a page twice, and a page outside the address space, change nothing.
    pages.planRuns( { 12, 8, 9, 10, 11, 12, 1000 } );
    for( uint32_t pageId = 8; pageId <= 12; ++pageId )
        pages.map( pageId );
    EXPECT_EQ( pages.allocationCount(), 3u ) << "page 10, pages 8 to 9, pages 11 to 12";
    EXPECT_EQ( pages.physicalPageCount(), 5u );
    EXPECT_EQ( pages.mappedPageCount(), 5u );
    EXPECT_THROW( pages.map( 1000 ), std::out_of_range );

    std::vector<uint32_t> longRun;
    for( uint32_t pageId = 100; pageId < 100 + PageSystem::MAX_RUN_PAGES + 8; ++pageId )
        longRun.push_back( pageId );
    pages.planRuns( longRun );
    for( uint32_t pageId : longRun )
        pages.map( pageId );
    EXPECT_EQ( pages.allocationCount(), 5u ) << "a run of the longest size and one of the 8 pages left";
    EXPECT_EQ( pages.physicalPageCount(), 5u + PageSystem::MAX_RUN_PAGES + 8 );
    fillPage( pages.page( 100 + PageSystem::MAX_RUN_PAGES - 1 ), 0x3F );
    fillPage( pages.page( 100 + PageSystem::MAX_RUN_PAGES ), 0x40 );
    EXPECT_EQ( pageValue( pages.page( 100 + PageSystem::MAX_RUN_PAGES - 1 ) ), 0x3F );
    EXPECT_EQ( pageValue( pages.page( 100 + PageSystem::MAX_RUN_PAGES ) ), 0x40 );
}

TEST_F( VmmPageSystemTest, ANewAnnouncementReplacesTheLastOne )
{
    PageSystem pages( 64, 64 );
    pages.planRuns( { 0, 1, 2 } );
    pages.planRuns( { 5, 6 } );
    EXPECT_NE( pages.map( 0 ), pages.map( 1 ) );
    EXPECT_EQ( pages.allocationCount(), 2u );
    pages.map( 5 );
    EXPECT_EQ( pages.allocationCount(), 3u );
    EXPECT_EQ( pages.physicalPageCount(), 4u );

    // Page 6 has its place in the run of page 5, although nothing asked for it yet, so it starts no run with page 7.
    pages.planRuns( { 6, 7 } );
    EXPECT_EQ( pages.map( 6 ), pages.map( 5 ) );
    EXPECT_NE( pages.map( 7 ), pages.map( 5 ) );
    EXPECT_EQ( pages.allocationCount(), 4u );
    EXPECT_EQ( pages.physicalPageCount(), 5u );
}

TEST_F( VmmPageSystemTest, EvictedPageOfARunKeepsItsMemoryUntilTheRunGoes )
{
    PageSystem pages( 64, 64 );
    pages.planRuns( { 0, 1, 2, 3 } );
    const uint32_t run = pages.map( 0 );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
    {
        EXPECT_EQ( pages.map( pageId ), run );
        fillPage( pages.page( pageId ), static_cast<uint8_t>( 0xA0 + pageId ) );
    }

    // Evicting one page of the run frees nothing, and the other pages keep their content.
    evict( pages, { 1 }, 0 );
    EXPECT_EQ( pages.pagesInUseAfterEvictions(), 4u );
    EXPECT_NE( pages.map( 10 ), run );
    EXPECT_EQ( pages.mappedPageCount(), 4u );
    EXPECT_EQ( pages.unmappedPageCount(), 1u );
    EXPECT_EQ( pages.physicalPageCount(), 5u );
    EXPECT_EQ( pages.allocationCount(), 2u );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0xA0 );
    EXPECT_EQ( pageValue( pages.page( 2 ) ), 0xA2 );
    EXPECT_EQ( pageValue( pages.page( 3 ) ), 0xA3 );

    // The evicted page gets its place back, with no new memory.
    EXPECT_EQ( pages.map( 1 ), run );
    EXPECT_EQ( pages.mappedPageCount(), 5u );
    EXPECT_EQ( pages.physicalPageCount(), 5u );
    EXPECT_EQ( pages.allocationCount(), 2u );
    fillPage( pages.page( 1 ), 0x55 );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0xA0 );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0x55 );
    EXPECT_EQ( pageValue( pages.page( 2 ) ), 0xA2 );

    // Three of four pages evicted: the run stays for the last one.
    evict( pages, { 0, 1, 2 }, 0 );
    EXPECT_EQ( pages.pagesInUseAfterEvictions(), 5u );
    pages.map( 11 );
    EXPECT_EQ( pages.physicalPageCount(), 6u );
    EXPECT_EQ( pages.mappedPageCount(), 3u );
    EXPECT_EQ( pageValue( pages.page( 3 ) ), 0xA3 );

    // The run goes with its last page. It is released, whatever number of pages the eviction asked to keep for reuse.
    evict( pages, { 3 }, 4 );
    EXPECT_EQ( pages.pagesInUseAfterEvictions(), 2u );
    pages.map( 12 );
    EXPECT_EQ( pages.physicalPageCount(), 3u );
    EXPECT_EQ( pages.allocationCount(), 3u );
    EXPECT_EQ( pages.mappedPageCount(), 3u );
    EXPECT_EQ( pages.unmappedPageCount(), 5u );
}

TEST_F( VmmPageSystemTest, PagesOfAReleasedRunAreMappedToOtherMemory )
{
    // As EvictedPagesAreRemappedToOtherPhysicalPages, for addresses that a run had: they must show their new physical
    // pages, not the memory of the run.
    PageSystem pages( 16, 16 );
    pages.planRuns( { 0, 1 } );
    pages.map( 0 );
    pages.map( 1 );
    pages.map( 8 );
    pages.map( 9 );
    fillPage( pages.page( 0 ), 0xAA );
    fillPage( pages.page( 1 ), 0xBB );
    fillPage( pages.page( 8 ), 0xC8 );
    fillPage( pages.page( 9 ), 0xC9 );

    // The run is released; the two single pages stay reusable and go to the addresses of the run, last evicted first.
    evict( pages, { 0, 1, 8, 9 }, 2 );
    pages.map( 0 );
    pages.map( 1 );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    EXPECT_EQ( pages.allocationCount(), 2u );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0xC9 );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xC8 );
    fillPage( pages.page( 0 ), 0x01 );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0x01 );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xC8 );

    // And the other way: a run at addresses that single pages had. The announcement applies the eviction.
    evict( pages, { 0, 1 }, 0 );
    pages.planRuns( { 0, 1, 2, 3 } );
    EXPECT_EQ( pages.mappedPageCount(), 0u );
    const uint32_t run = pages.map( 2 );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
        EXPECT_EQ( pages.map( pageId ), run );
    EXPECT_EQ( pages.physicalPageCount(), 4u );
    EXPECT_EQ( pages.allocationCount(), 1u );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
        fillPage( pages.page( pageId ), static_cast<uint8_t>( 0x70 + pageId ) );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
        EXPECT_EQ( pageValue( pages.page( pageId ) ), 0x70 + static_cast<int>( pageId ) );
}

TEST_F( VmmPageSystemTest, APageOfARunCannotBeAliased )
{
    PageSystem pages( 64, 64 );
    pages.planRuns( { 0, 1 } );
    const uint32_t run    = pages.map( 0 );
    const uint32_t single = pages.map( 8 );
    fillPage( pages.page( 8 ), 0x77 );

    // The memory of a run is mapped once, from its start. Page 1 has its place in the run, mapped or not.
    EXPECT_THROW( pages.mapAlias( 5, run ), std::logic_error );
    EXPECT_THROW( pages.mapAlias( 1, single ), std::logic_error );
    EXPECT_EQ( pages.mappedPageCount(), 2u );

    // An alias inside an announced run leaves the run's other pages to be mapped one by one.
    pages.planRuns( { 20, 21, 22, 23 } );
    pages.mapAlias( 21, single );
    EXPECT_NE( pages.map( 20 ), pages.map( 22 ) );
    EXPECT_NE( pages.map( 22 ), pages.map( 23 ) );
    EXPECT_EQ( pages.map( 21 ), single );
    EXPECT_EQ( pages.allocationCount(), 5u );
    EXPECT_EQ( pageValue( pages.page( 21 ) ), 0x77 );
}

TEST_F( VmmPageSystemTest, RetainedRunOutlivesItsPages )
{
    {
        PageSystem pages( 16, 16 );
        pages.planRuns( { 0, 1 } );
        const uint32_t run = pages.map( 0 );
        pages.map( 1 );
        pages.retain( run );
        fillPage( pages.page( 1 ), 0x5A );

        evict( pages, { 0, 1 }, 0 );
        pages.map( 5 );
        EXPECT_EQ( pages.physicalPageCount(), 3u );
        EXPECT_EQ( pages.mappedPageCount(), 1u );
        EXPECT_EQ( pages.map( 1 ), run );
        EXPECT_EQ( pages.allocationCount(), 2u );
        EXPECT_EQ( pageValue( pages.page( 1 ) ), 0x5A );
        evict( pages, { 1 }, 0 );
        pages.map( 6 );
        EXPECT_EQ( pages.mappedPageCount(), 2u );
    }
    // The destructor unmapped the run, which had no mapped page, and released it: its addresses and the physical
    // pages are free for the next system.
    PageSystem pages( 16, 4 );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
        EXPECT_NO_THROW( pages.map( pageId ) );
}

TEST_F( VmmPageSystemTest, ARunBeyondThePhysicalPagesIsMappedPageByPage )
{
    {
        PageSystem pages( 16, 4 );
        pages.planRuns( { 0, 1, 2, 3 } );
        const uint32_t run = pages.map( 0 );
        EXPECT_EQ( pages.map( 3 ), run );
        EXPECT_EQ( pages.allocationCount(), 1u );
        EXPECT_EQ( pages.physicalPageCount(), 4u );
        EXPECT_THROW( pages.map( 8 ), std::runtime_error );
    }

    PageSystem pages( 16, 3 );
    pages.planRuns( { 0, 1, 2, 3 } );
    EXPECT_NE( pages.map( 0 ), pages.map( 1 ) );
    pages.map( 2 );
    EXPECT_THROW( pages.map( 3 ), std::runtime_error );
    EXPECT_EQ( pages.allocationCount(), 3u );
    EXPECT_EQ( pages.physicalPageCount(), 3u );
    EXPECT_EQ( pages.mappedPageCount(), 3u );
}

TEST_F( VmmPageSystemTest, UnmapPagesFreesTheirMemoryAtOnce )
{
    PageSystem pages( 16, 16 );
    for( uint32_t pageId = 0; pageId < 3; ++pageId )
    {
        pages.map( pageId );
        fillPage( pages.page( pageId ), static_cast<uint8_t>( 0xA0 + pageId ) );
    }

    // Page 5 is not mapped, and a page named twice is unmapped once.
    EXPECT_EQ( pages.unmapPages( { 0, 5, 2, 0 } ), 2u );
    EXPECT_EQ( pages.mappedPageCount(), 1u );
    EXPECT_EQ( pages.physicalPageCount(), 1u ) << "nothing is kept for reuse";
    EXPECT_EQ( pages.pagesInUse(), 1u );
    EXPECT_EQ( pages.unmappedPageCount(), 0u ) << "these are not evictions";
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xA1 );

    // An unmapped page is mapped again like a new one.
    pages.map( 0 );
    fillPage( pages.page( 0 ), 0x33 );
    EXPECT_EQ( pageValue( pages.page( 0 ) ), 0x33 );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xA1 );
    EXPECT_EQ( pages.physicalPageCount(), 2u );

    EXPECT_EQ( pages.unmapPages( {} ), 0u );
    EXPECT_EQ( pages.unmapPages( { 0, 1 } ), 2u );
    EXPECT_EQ( pages.physicalPageCount(), 0u );
    EXPECT_EQ( pages.allocationCount(), 0u );
}

TEST_F( VmmPageSystemTest, UnmapPagesLeavesSharedAndRetainedPagesToTheirOtherUsers )
{
    PageSystem     pages( 16, 16 );
    const uint32_t shared = pages.map( 0 );
    pages.mapAlias( 1, shared );
    fillPage( pages.page( 0 ), 0xAB );
    const uint32_t retained = pages.map( 4 );
    pages.retain( retained );
    fillPage( pages.page( 4 ), 0xCD );

    EXPECT_EQ( pages.unmapPages( { 0, 4 } ), 2u );
    EXPECT_EQ( pages.mappedPageCount(), 1u );
    EXPECT_EQ( pages.physicalPageCount(), 2u );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0xAB );
    pages.mapAlias( 5, retained );
    EXPECT_EQ( pageValue( pages.page( 5 ) ), 0xCD );

    // The shared page goes with its last user. The retained page stays.
    EXPECT_EQ( pages.unmapPages( { 1, 5 } ), 2u );
    EXPECT_EQ( pages.mappedPageCount(), 0u );
    EXPECT_EQ( pages.physicalPageCount(), 1u );
}

TEST_F( VmmPageSystemTest, UnmapPagesFreesARunWithItsLastPage )
{
    PageSystem pages( 16, 16 );
    pages.planRuns( { 0, 1, 2, 3 } );
    for( uint32_t pageId = 0; pageId < 4; ++pageId )
    {
        pages.map( pageId );
        fillPage( pages.page( pageId ), static_cast<uint8_t>( 0xA0 + pageId ) );
    }
    ASSERT_EQ( pages.allocationCount(), 1u );

    EXPECT_EQ( pages.unmapPages( { 0, 1 } ), 2u );
    EXPECT_EQ( pages.allocationCount(), 1u );
    EXPECT_EQ( pages.physicalPageCount(), 4u ) << "the run keeps its memory for its other pages";
    EXPECT_EQ( pages.mappedPageCount(), 2u );
    EXPECT_EQ( pageValue( pages.page( 2 ) ), 0xA2 );
    EXPECT_EQ( pageValue( pages.page( 3 ) ), 0xA3 );

    EXPECT_EQ( pages.unmapPages( { 2, 3 } ), 2u );
    EXPECT_EQ( pages.allocationCount(), 0u );
    EXPECT_EQ( pages.physicalPageCount(), 0u );

    // The addresses of the run take single pages afterwards.
    pages.map( 1 );
    fillPage( pages.page( 1 ), 0x44 );
    EXPECT_EQ( pageValue( pages.page( 1 ) ), 0x44 );
    EXPECT_EQ( pages.physicalPageCount(), 1u );
}

TEST_F( VmmPageSystemTest, UnmapPagesAppliesTheEvictionsThatWait )
{
    PageSystem pages( 16, 16 );
    for( uint32_t pageId = 0; pageId < 3; ++pageId )
        pages.map( pageId );

    // Page 0 is evicted and its memory is kept for reuse. Page 1 is evicted and unmapped: it counts once, as an
    // eviction.
    evict( pages, { 0, 1 }, 1 );
    EXPECT_EQ( pages.unmapPages( { 1, 2 } ), 1u );
    EXPECT_EQ( pages.mappedPageCount(), 0u );
    EXPECT_EQ( pages.unmappedPageCount(), 2u );
    EXPECT_EQ( pages.physicalPageCount(), 1u );
    EXPECT_EQ( pages.pagesInUse(), 0u );
    EXPECT_EQ( pages.pagesInUseAfterEvictions(), 0u );
}

}  // namespace hip_demand::vmm::test
