#include "PageSystem.h"
#include "../Internal/HipCheck.h"
#include <algorithm>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>

namespace hip_demand::vmm {

namespace {

// The addresses of a number of pages, in GiB: "256", "0.25".
std::string addressGiB( uint32_t pageCount )
{
    std::ostringstream text;
    text << static_cast<double>( pageCount ) * PageSystem::PAGE_BYTES / ( 1024.0 * 1024.0 * 1024.0 );
    return text.str();
}

}  // namespace

void PageSystem::validateVirtualPageCount( uint32_t maxVirtualPages )
{
    if( maxVirtualPages == 0 || maxVirtualPages > MAX_VIRTUAL_PAGES )
        throw std::invalid_argument( "maxVirtualPages must be between 1 and " + std::to_string( MAX_VIRTUAL_PAGES )
                                     + " pages of 64 KiB (" + addressGiB( MAX_VIRTUAL_PAGES )
                                     + " GiB of addresses), got " + std::to_string( maxVirtualPages ) + " ("
                                     + addressGiB( maxVirtualPages ) + " GiB)" );
}

std::string PageSystem::reservationError( uint32_t maxVirtualPages, hipError_t error )
{
    std::ostringstream message;
    message << "Cannot reserve " << addressGiB( maxVirtualPages ) << " GiB of virtual addresses for " << maxVirtualPages
            << " pages of 64 KiB (VmmOptions::maxVirtualPages): hipMemAddressReserve returned "
            << hipGetErrorString( error ) << " (code " << static_cast<int>( error ) << ")";
    return message.str();
}

PageSystem::PageSystem( uint32_t maxVirtualPages, uint32_t maxPhysicalPages )
{
    // Before the first call to HIP.
    validateVirtualPageCount( maxVirtualPages );

    virtual_.maxPages  = maxVirtualPages;
    physical_.maxPages = maxPhysicalPages;

    HIP_CHECK( hipGetDevice( &device_ ) );
    int vmmSupported = 0;
    HIP_CHECK( hipDeviceGetAttribute( &vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, device_ ) );
    if( vmmSupported == 0 )
        throw std::runtime_error( "The active HIP device does not support virtual memory management" );

    allocationProp_.type          = hipMemAllocationTypePinned;
    allocationProp_.location.type = hipMemLocationTypeDevice;
    allocationProp_.location.id   = device_;
    
    size_t granularity = 0;
    HIP_CHECK( hipMemGetAllocationGranularity( &granularity, &allocationProp_, hipMemAllocationGranularityMinimum ) );
    // Each page is backed by its own physical allocation, so the page size must be a multiple of the granularity.
    if( granularity == 0 || PAGE_BYTES % granularity != 0 )
        throw std::runtime_error( "Page size is not a multiple of hipMemAllocationGranularityMinimum" );

    pageBytes_                = PAGE_BYTES;
    virtual_.addressSpace.len = static_cast<size_t>( virtual_.maxPages ) * pageBytes_;
    const hipError_t reserved = hipMemAddressReserve( reinterpret_cast<void**>( &virtual_.addressSpace.ptr ),
                                                      virtual_.addressSpace.len, pageBytes_, nullptr, 0 );
    if( reserved != hipSuccess )
        throw std::runtime_error( reservationError( virtual_.maxPages, reserved ) );
}

PageSystem::~PageSystem()
{
    bool unmappedPages = false;
    for( const auto& [virtualPageId, physicalPageId] : virtualIdToPhysicalId_ )
    {
        // The pages of a run have one mapping, which is unmapped below.
        if( physical_.pages[physicalPageId].pageCount > 1 )
            continue;
        DeviceSpan<uint8_t> virtualPage = page( virtualPageId );
        HIP_WARN( hipMemUnmap( virtualPage.ptr, virtualPage.len ) );
        unmappedPages = true;
    }
    for( const auto& [firstPageId, physicalPageId] : mappedRuns_ )
    {
        HIP_WARN( hipMemUnmap( page( firstPageId ).ptr, physical_.pages[physicalPageId].pageCount * pageBytes_ ) );
        unmappedPages = true;
    }
    // The address space may be reserved again, by another page system, while the device still holds translations of
    // these mappings. A destructor throws nothing: a failure goes to the log.
    if( unmappedPages )
    {
        try
        {
            invalidateDeviceTlb();
        }
        catch( const std::exception& e )
        {
            std::cerr << "WARN the page system did not invalidate the device TLB: " << e.what() << std::endl;
        }
        catch( ... )
        {
        }
    }

    for( PhysicalPage& physicalPage : physical_.pages )
    {
        if( physicalPage.handle )
            HIP_WARN( hipMemRelease( physicalPage.handle ) );
    }

    if( virtual_.addressSpace.ptr )
        HIP_WARN( hipMemAddressFree( virtual_.addressSpace.ptr, virtual_.addressSpace.len ) );
}

uint32_t PageSystem::map( uint32_t pageId )
{
    if( pageId >= virtual_.maxPages )
        throw std::out_of_range( "Virtual page id " + std::to_string( pageId ) + " is outside the reserved address space" );

    std::lock_guard<std::mutex> lock( mutex_ );

    processPendingEvictedPages();

    const auto mapping = virtualIdToPhysicalId_.find( pageId );
    if( mapping != virtualIdToPhysicalId_.end() )
        return mapping->second;

    // The page may have its place in a run that is mapped already, or in one that was announced.
    uint32_t physicalPageId = findMappedRun( pageId );
    if( physicalPageId == INVALID_PAGE )
    {
        const auto next = plannedRuns_.upper_bound( pageId );
        if( next != plannedRuns_.begin() && pageId - std::prev( next )->first < std::prev( next )->second )
        {
            const uint32_t firstPageId = std::prev( next )->first;
            const uint32_t pageCount   = std::prev( next )->second;
            plannedRuns_.erase( std::prev( next ) );
            physicalPageId = mapRun( firstPageId, pageCount );
        }
    }

    if( physicalPageId == INVALID_PAGE )
    {
        if( !physical_.reusablePages.empty() )
        {
            physicalPageId = physical_.reusablePages.back();
            physical_.reusablePages.pop_back();
        }
        else
        {
            physicalPageId = createAllocation( 1 );
        }
        mapAllocation( pageId, physicalPageId );
    }

    virtualIdToPhysicalId_[pageId] = physicalPageId;
    physical_.pages.at( physicalPageId ).useCount++;
    return physicalPageId;
}

void PageSystem::planRuns( std::vector<uint32_t> pageIds )
{
    std::sort( pageIds.begin(), pageIds.end() );
    pageIds.erase( std::unique( pageIds.begin(), pageIds.end() ), pageIds.end() );

    std::lock_guard<std::mutex> lock( mutex_ );

    processPendingEvictedPages();

    plannedRuns_.clear();
    // Divides neighbours into runs of a power of two pages, the largest first. A page left over is mapped by itself.
    const auto addRuns = [this]( uint32_t firstPageId, uint32_t pageCount ) {
        while( pageCount > 1 )
        {
            uint32_t runPages = MAX_RUN_PAGES;
            while( runPages > pageCount )
                runPages /= 2;
            plannedRuns_[firstPageId] = runPages;
            firstPageId += runPages;
            pageCount -= runPages;
        }
    };

    uint32_t firstPageId = INVALID_PAGE;
    uint32_t pageCount   = 0;
    for( const uint32_t pageId : pageIds )
    {
        // A page outside the address space is left to map(), which rejects it.
        const bool isFree = pageId < virtual_.maxPages
                            && virtualIdToPhysicalId_.find( pageId ) == virtualIdToPhysicalId_.end()
                            && findMappedRun( pageId ) == INVALID_PAGE;
        if( pageCount > 0 && ( !isFree || pageId != firstPageId + pageCount ) )
        {
            addRuns( firstPageId, pageCount );
            pageCount = 0;
        }
        if( !isFree )
            continue;
        if( pageCount == 0 )
            firstPageId = pageId;
        pageCount++;
    }
    addRuns( firstPageId, pageCount );
}

// Returns the physical page of a new allocation of pageCount pages.
uint32_t PageSystem::createAllocation( uint32_t pageCount )
{
    if( static_cast<uint64_t>( physical_.allocatedCount ) + pageCount > physical_.maxPages )
        throw std::runtime_error( "Maximum demand physical page count exceeded" );

    uint32_t physicalPageId = INVALID_PAGE;
    if( !physical_.unallocatedPages.empty() )
    {
        physicalPageId = physical_.unallocatedPages.back();
        physical_.unallocatedPages.pop_back();
    }
    else
    {
        physicalPageId = static_cast<uint32_t>( physical_.pages.size() );
        physical_.pages.push_back( {} );
    }

    PhysicalPage&    physicalPage = physical_.pages.at( physicalPageId );
    const hipError_t status       = hipMemCreate( &physicalPage.handle, pageCount * pageBytes_, &allocationProp_, 0 );
    if( status != hipSuccess )
    {
        physicalPage.handle = nullptr;
        physical_.unallocatedPages.push_back( physicalPageId );
        HIP_CHECK( status );
    }
    physicalPage.pageCount = pageCount;
    physical_.allocatedCount += pageCount;
    physical_.allocationCount++;
    return physicalPageId;
}

void PageSystem::releaseAllocation( uint32_t physicalPageId )
{
    PhysicalPage& physicalPage = physical_.pages.at( physicalPageId );
    HIP_CHECK( hipMemRelease( physicalPage.handle ) );
    physical_.allocatedCount -= physicalPage.pageCount;
    physical_.allocationCount--;
    physicalPage = {};
    physical_.unallocatedPages.push_back( physicalPageId );
}

// Maps the whole allocation at the virtual page.
void PageSystem::mapAllocation( uint32_t firstPageId, uint32_t physicalPageId )
{
    const PhysicalPage& physicalPage = physical_.pages.at( physicalPageId );
    uint8_t* const      address      = page( firstPageId ).ptr;
    const size_t        bytes        = physicalPage.pageCount * pageBytes_;
    HIP_CHECK( hipMemMap( address, bytes, 0, physicalPage.handle, 0 ) );

    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id   = device_;
    access.flags         = hipMemAccessFlagsProtReadWrite;
    HIP_CHECK( hipMemSetAccess( address, bytes, &access, 1 ) );
}

// Maps pageCount pages from firstPageId with one allocation and returns its physical page, or INVALID_PAGE when the
// pages have to be mapped one by one: one of them got a mapping since the run was announced, or the run does not fit
// in the physical pages left.
uint32_t PageSystem::mapRun( uint32_t firstPageId, uint32_t pageCount )
{
    for( uint32_t pageId = firstPageId; pageId < firstPageId + pageCount; ++pageId )
    {
        if( virtualIdToPhysicalId_.find( pageId ) != virtualIdToPhysicalId_.end() )
            return INVALID_PAGE;
    }
    if( static_cast<uint64_t>( physical_.allocatedCount ) + pageCount > physical_.maxPages )
        return INVALID_PAGE;

    const uint32_t physicalPageId = createAllocation( pageCount );
    try
    {
        mapAllocation( firstPageId, physicalPageId );
    }
    catch( ... )
    {
        releaseAllocation( physicalPageId );
        throw;
    }
    physical_.pages.at( physicalPageId ).firstVirtualPage = firstPageId;
    mappedRuns_[firstPageId]                              = physicalPageId;
    return physicalPageId;
}

// Returns the physical page of the mapped run that has the page, or INVALID_PAGE.
uint32_t PageSystem::findMappedRun( uint32_t pageId ) const
{
    const auto next = mappedRuns_.upper_bound( pageId );
    if( next == mappedRuns_.begin() )
        return INVALID_PAGE;
    const auto run = std::prev( next );
    return pageId - run->first < physical_.pages.at( run->second ).pageCount ? run->second : INVALID_PAGE;
}

void PageSystem::mapAlias( uint32_t pageId, uint32_t physicalPageId )
{
    if( pageId >= virtual_.maxPages )
        throw std::out_of_range( "Virtual page id " + std::to_string( pageId ) + " is outside the reserved address space" );

    std::lock_guard<std::mutex> lock( mutex_ );

    processPendingEvictedPages();

    if( virtualIdToPhysicalId_.find( pageId ) != virtualIdToPhysicalId_.end() )
        return;

    PhysicalPage& physicalPage = physical_.pages.at( physicalPageId );
    if( !physicalPage.handle || physicalPage.useCount == 0 )
        throw std::logic_error( "Physical page " + std::to_string( physicalPageId ) + " is not in use and cannot be aliased" );
    // hipMemMap() maps an allocation from its start, so a page inside a run cannot be mapped a second time, and a
    // virtual page inside a mapped run cannot get another mapping.
    if( physicalPage.pageCount > 1 )
        throw std::logic_error( "Physical page " + std::to_string( physicalPageId )
                                + " is a run of pages and cannot be aliased" );
    if( findMappedRun( pageId ) != INVALID_PAGE )
        throw std::logic_error( "Virtual page " + std::to_string( pageId )
                                + " is in a mapped run and cannot be an alias" );

    mapAllocation( pageId, physicalPageId );

    virtualIdToPhysicalId_[pageId] = physicalPageId;
    physicalPage.useCount++;
}

void PageSystem::retain( uint32_t physicalPageId )
{
    std::lock_guard<std::mutex> lock( mutex_ );

    PhysicalPage& physicalPage = physical_.pages.at( physicalPageId );
    if( !physicalPage.handle || physicalPage.useCount == 0 )
        throw std::logic_error( "Physical page " + std::to_string( physicalPageId ) + " is not in use and cannot be retained" );
    if( physicalPage.retained )
        return;

    physicalPage.retained = true;
    physicalPage.useCount++;
}

void PageSystem::enqueueEvictedPages( const HostSpan<EvictionCandidate>& pages, uint32_t reusablePageCount )
{
    std::lock_guard<std::mutex> lock( mutex_ );

    virtual_.pendingReusableEvictedPageCount += std::min( static_cast<uint32_t>( pages.len ), reusablePageCount );
    for( size_t i = 0; i < pages.len; i++ )
        virtual_.pendingEvictedPages.push_back( pages.ptr[i].pageId );
}

uint32_t PageSystem::physicalPageCount() const
{
    std::lock_guard<std::mutex> lock( mutex_ );
    return physical_.allocatedCount;
}

uint32_t PageSystem::allocationCount() const
{
    std::lock_guard<std::mutex> lock( mutex_ );
    return physical_.allocationCount;
}

uint32_t PageSystem::mappedPageCount() const
{
    std::lock_guard<std::mutex> lock( mutex_ );
    return static_cast<uint32_t>( virtualIdToPhysicalId_.size() );
}

uint32_t PageSystem::unmappedPageCount() const
{
    std::lock_guard<std::mutex> lock( mutex_ );
    return virtual_.unmappedCount;
}

uint32_t PageSystem::pagesInUse() const
{
    std::lock_guard<std::mutex> lock( mutex_ );
    return physical_.allocatedCount - static_cast<uint32_t>( physical_.reusablePages.size() );
}

uint32_t PageSystem::pagesInUseAfterEvictions() const
{
    std::lock_guard<std::mutex> lock( mutex_ );

    // A physical page, or a run, is freed when every virtual page mapped to it is evicted and it is not retained.
    std::unordered_map<uint32_t, uint32_t> evictedUses;
    std::unordered_map<uint32_t, bool>     seenPages;
    uint32_t                               freedPages = 0;
    for( const uint32_t virtualPageId : virtual_.pendingEvictedPages )
    {
        const auto mapping = virtualIdToPhysicalId_.find( virtualPageId );
        if( mapping == virtualIdToPhysicalId_.end() || !seenPages.emplace( virtualPageId, true ).second )
            continue;
        const PhysicalPage& physicalPage = physical_.pages.at( mapping->second );
        if( ++evictedUses[mapping->second] == physicalPage.useCount )
            freedPages += physicalPage.pageCount;
    }
    return physical_.allocatedCount - static_cast<uint32_t>( physical_.reusablePages.size() ) - freedPages;
}

// TODO_BS: remove this workaround (and its calls) once ROCm/rocm-systems#13106 is fixed and hipMemUnmap() invalidates the GPU TLB itself.
void PageSystem::invalidateDeviceTlb()
{
#ifdef __linux__
    void* hostMemory = nullptr;
    HIP_CHECK( hipHostMalloc( &hostMemory, 4096 ) );
    HIP_CHECK( hipHostFree( hostMemory ) );
#endif
}

void PageSystem::processPendingEvictedPages()
{
    if( virtual_.pendingEvictedPages.empty() )
        return;

    const size_t requestedReusablePages = virtual_.pendingReusableEvictedPageCount;
    const size_t availableReusablePages = physical_.reusablePages.size();
    const size_t pagesToReuse =
        virtual_.pendingReusableEvictedPageCount - std::min( requestedReusablePages, availableReusablePages );
    size_t freedPages    = 0;
    bool   unmappedPages = false;
    for( const uint32_t virtualPageId : virtual_.pendingEvictedPages )
    {
        const RemovedMapping removed = removeMapping( virtualPageId );
        if( !removed.wasMapped )
            continue;
        virtual_.unmappedCount++;
        unmappedPages = unmappedPages || removed.unmapped;
        if( removed.freePhysicalPage == INVALID_PAGE )
            continue;

        if( freedPages < pagesToReuse )
            physical_.reusablePages.push_back( removed.freePhysicalPage );
        else
            releaseAllocation( removed.freePhysicalPage );
        freedPages++;
    }

    virtual_.pendingReusableEvictedPageCount = 0;
    virtual_.pendingEvictedPages.clear();

    // The unmapped pages are mapped again, to other physical pages, before the device touches them next.
    if( unmappedPages )
        invalidateDeviceTlb();
}

// Takes the mapping of a virtual page away. The memory of a run goes with the last of its mapped pages. A single
// physical page that is left without a user is given to the caller.
PageSystem::RemovedMapping PageSystem::removeMapping( uint32_t virtualPageId )
{
    RemovedMapping removed{};
    const auto     mapping = virtualIdToPhysicalId_.find( virtualPageId );
    if( mapping == virtualIdToPhysicalId_.end() )
        return removed;
    removed.wasMapped = true;

    const uint32_t physicalPageId = mapping->second;
    PhysicalPage&  physicalPage   = physical_.pages.at( physicalPageId );
    const bool     isRun          = physicalPage.pageCount > 1;

    // The mapping of a run stays for its other pages.
    if( !isRun )
    {
        const DeviceSpan<uint8_t> virtualPage = page( virtualPageId );
        HIP_CHECK( hipMemUnmap( virtualPage.ptr, virtualPage.len ) );
        removed.unmapped = true;
    }
    virtualIdToPhysicalId_.erase( mapping );

    physicalPage.useCount--;
    // Shared and retained pages, and runs with other mapped pages, stay allocated for their other users.
    if( physicalPage.useCount > 0 )
        return removed;

    if( isRun )
    {
        // A run is not kept for reuse: the pages mapped next are not a run of its size.
        HIP_CHECK( hipMemUnmap( page( physicalPage.firstVirtualPage ).ptr, physicalPage.pageCount * pageBytes_ ) );
        removed.unmapped = true;
        mappedRuns_.erase( physicalPage.firstVirtualPage );
        releaseAllocation( physicalPageId );
        return removed;
    }

    removed.freePhysicalPage = physicalPageId;
    return removed;
}

uint32_t PageSystem::unmapPages( const std::vector<uint32_t>& pageIds )
{
    std::lock_guard<std::mutex> lock( mutex_ );

    // The evictions asked for before come first, with the pages that they keep for reuse.
    processPendingEvictedPages();

    uint32_t pageCount     = 0;
    bool     unmappedPages = false;
    for( const uint32_t pageId : pageIds )
    {
        const RemovedMapping removed = removeMapping( pageId );
        if( !removed.wasMapped )
            continue;
        pageCount++;
        unmappedPages = unmappedPages || removed.unmapped;
        if( removed.freePhysicalPage != INVALID_PAGE )
            releaseAllocation( removed.freePhysicalPage );
    }

    if( unmappedPages )
        invalidateDeviceTlb();
    return pageCount;
}

}  // namespace hip_demand::vmm
