#pragma once

#include "../Internal/Utils.h"
#include <DemandLoading/VmmDeviceContext.h>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace hip_demand::vmm {

struct PageTable
{
    struct Range
    {
        uint32_t startPage         = 0;
        uint32_t pageCount         = 0;
        uint32_t nextAvailablePage = 0;

        Range() {}
        Range( uint32_t start, uint32_t count )
            : startPage( start )
            , pageCount( count )
            , nextAvailablePage( start )
        {
        }
    };

    Range textureTiles{};
};

class PageSystem : NonCopyble
{
  public:
    // Fixed page size, matching the OptiX Toolkit tile size. Must be a power of two:
    // the sampler computes page addresses with shifts.
    static constexpr size_t PAGE_BYTES = 64 * 1024;
    static_assert( ( PAGE_BYTES & ( PAGE_BYTES - 1 ) ) == 0, "PAGE_BYTES must be a power of two" );

    // The most pages one run takes. hipMemMap() takes about as long for 64 pages as for one.
    static constexpr uint32_t MAX_RUN_PAGES = 64;
    static_assert( ( MAX_RUN_PAGES & ( MAX_RUN_PAGES - 1 ) ) == 0, "MAX_RUN_PAGES must be a power of two" );

    // The most pages a page system reserves addresses for: 1 TiB. A size that the HIP runtime cannot reserve crashes
    // the process inside hipMemAddressReserve() and returns no error, and that size differs between runtimes (see
    // VmmOptions::maxVirtualPages). So a larger size is refused before the call.
    static constexpr uint32_t MAX_VIRTUAL_PAGES = 16 * 1024 * 1024;

    /// Throws std::invalid_argument when the page count is zero or more than MAX_VIRTUAL_PAGES. Makes no HIP call.
    static void validateVirtualPageCount( uint32_t maxVirtualPages );
    /// The text of the exception for a reservation of addresses that HIP refused with an error.
    static std::string reservationError( uint32_t maxVirtualPages, hipError_t error );

    explicit PageSystem( uint32_t maxVirtualPages, uint32_t maxPhysicalPages );
    ~PageSystem();

    uint32_t map( uint32_t pageId );
    /// Announces the pages that map() is asked for next; they replace the pages announced before. hipMemMap() takes
    /// as long for many pages as for one, but it maps one allocation, and from its start. So map() gives announced
    /// pages that are next to each other one allocation and one mapping, a run, when it is asked for the first of
    /// them, and it gives the others their part of the run when it is asked for them, with no call to HIP.
    /// The device rounds the memory of an allocation up to a power of two pages, so a run has such a number of
    /// pages and takes the memory of its pages only; 7 neighbours make runs of 4 and 2 pages and a page by itself.
    /// The pages of a run are evicted one by one, like other pages. The memory of the run is freed when the last of
    /// its mapped pages is evicted; until then map() gives an evicted page its old part of the run back. A page of
    /// a run cannot be aliased, and every page of a run has the physical page id of the run.
    void planRuns( std::vector<uint32_t> pageIds );
    void mapAlias( uint32_t pageId, uint32_t physicalPageId );
    void retain( uint32_t physicalPageId );
    void enqueueEvictedPages( const HostSpan<EvictionCandidate>& pages, uint32_t reusablePageCount );
    /// Unmaps the pages now, after the evicted pages that wait, and frees the memory that no mapped page uses any
    /// more. None of it is kept for reuse. A page that is not mapped is skipped. The pages are not counted as
    /// evictions (unmappedPageCount()). Returns the number of pages that were mapped.
    /// The caller makes sure that no kernel reads the pages and that no copy to them is queued on a stream.
    uint32_t unmapPages( const std::vector<uint32_t>& pageIds );

    DeviceSpan<uint8_t> page( uint32_t pageId ) const
    {
        return DeviceSpan<uint8_t>( virtual_.addressSpace.ptr + pageId * pageBytes_, pageBytes_ );
    }
    DeviceSpan<uint8_t> virtualAddressSpace() const { return virtual_.addressSpace; }
    size_t              pageBytes() const { return pageBytes_; }
    int                 device() const { return device_; }
    /// Allocated physical pages: those in use and those kept for reuse.
    uint32_t physicalPageCount() const;
    /// Physical allocations. A run of pages is one allocation; any other page has its own.
    uint32_t allocationCount() const;
    uint32_t mappedPageCount() const;
    uint32_t unmappedPageCount() const;
    /// Physical pages that back a mapping: the allocated ones without those kept free for reuse.
    uint32_t pagesInUse() const;
    /// pagesInUse() as it will be once the enqueued evictions are applied, which happens with the next mapping.
    uint32_t pagesInUseAfterEvictions() const;

    /// Makes the device pick up changed page mappings. On Linux, ROCm's hipMemMap()/hipMemUnmap() do not invalidate
    /// the GPU TLB (the amdgpu kernel driver skips it, see ROCm/rocm-systems#13106), so a virtual page that is unmapped
    /// and then mapped to another physical page keeps reading and writing the old one until its translation happens
    /// to be evicted. Mapping host memory for the GPU goes through the kernel driver, which does invalidate the TLB.
    /// Windows is not affected, and the call does nothing there.
    static void invalidateDeviceTlb();

  private:
    // What removeMapping() did with a virtual page.
    struct RemovedMapping
    {
        bool wasMapped = false;
        bool unmapped  = false;  // hipMemUnmap() was called.
        // A single physical page that is left without a user. The caller keeps it for reuse or releases it.
        uint32_t freePhysicalPage = INVALID_PAGE;
    };

    void           processPendingEvictedPages();
    RemovedMapping removeMapping( uint32_t virtualPageId );
    uint32_t       createAllocation( uint32_t pageCount );
    void     releaseAllocation( uint32_t physicalPageId );
    void     mapAllocation( uint32_t firstPageId, uint32_t physicalPageId );
    uint32_t mapRun( uint32_t firstPageId, uint32_t pageCount );
    uint32_t findMappedRun( uint32_t pageId ) const;

    // One physical allocation: a page, or the pages of a run.
    struct PhysicalPage
    {
        hipMemGenericAllocationHandle_t handle           = nullptr;
        uint32_t                        useCount         = 0;  // Virtual pages mapped to it, plus one if retained.
        bool                            retained         = false;
        uint32_t                        pageCount        = 1;
        uint32_t                        firstVirtualPage = INVALID_PAGE;  // Of a run, which is mapped at one place.
    };

    int                   device_      = 0;
    size_t                pageBytes_   = 0;
    hipMemAllocationProp  allocationProp_{};
    std::unordered_map<uint32_t, uint32_t> virtualIdToPhysicalId_{};
    // The runs announced by planRuns() and not mapped yet: first page and page count.
    std::map<uint32_t, uint32_t> plannedRuns_{};
    // The runs that are mapped: first page and physical page id. Some of their pages may not be in
    // virtualIdToPhysicalId_: those map() was not asked for yet, and those that were evicted.
    std::map<uint32_t, uint32_t> mappedRuns_{};
    struct
    {
        uint32_t                  maxPages;
        uint32_t                  allocatedCount;   // In pages.
        uint32_t                  allocationCount;  // In allocations.
        std::vector<PhysicalPage> pages;
        std::vector<uint32_t>     reusablePages;
        std::vector<uint32_t>     unallocatedPages;
    } physical_{};
    struct
    {
        uint32_t              maxPages;
        uint32_t              pendingReusableEvictedPageCount;
        uint32_t              unmappedCount;
        std::vector<uint32_t> pendingEvictedPages;
        DeviceSpan<uint8_t>   addressSpace;
    } virtual_{};
    mutable std::mutex mutex_;
};

}  // namespace hip_demand::vmm
