// SPDX-License-Identifier: MIT
// Measures what the HIP virtual memory calls behind vmm::PageSystem cost, one call at a time, and what PageSystem
// adds to them (vmm-plan.md, item B3). It is a measurement and not a test: it judges no time. It fails only when a
// HIP call fails or a page does not read back what was written to it.
//
// Assumptions it prints and relies on: one HIP device with virtual memory management, 64 KiB pages that are a
// multiple of hipMemAllocationGranularityMinimum, and std::chrono::steady_clock. No kernel is launched, and no
// page is read or written while it is unmapped.

#include <DemandLoading/vmm/PageSystem.h>
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <time.h>
#endif

namespace {

using hip_demand::HostSpan;
using hip_demand::vmm::EvictionCandidate;
using hip_demand::vmm::PageSystem;
using Clock = std::chrono::steady_clock;

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

struct Options
{
    std::vector<uint32_t> counts{ 1, 16, 64, 256, 1024 };
    std::vector<uint32_t> threads{ 1, 2, 4, 8, 16, 32 };
    uint32_t              samples      = 2048;  // Calls aimed at for each page count.
    uint32_t              minReps      = 8;     // Repetitions after the first one, at least.
    uint32_t              maxReps      = 256;
    uint32_t              scalePages   = 32768;               // 2 GiB, about what one gtc_robot frame maps.
    uint32_t              virtualPages = 4u * 1024u * 1024u;  // 256 GiB, what Arnold reserves.
    bool                  sync         = false;               // hipDeviceSynchronize() inside every timed call.
    std::string           sections     = "env,cold,reserve,cycle,run,scale,threads,cpu,memory,pagesystem";
    std::string           csv;
};

bool g_sync = false;

void check( hipError_t status, const char* what )
{
    if( status != hipSuccess )
        throw std::runtime_error( std::string( what ) + " returned " + hipGetErrorString( status ) + " (code "
                                  + std::to_string( static_cast<int>( status ) ) + ")" );
}

double microsecondsSince( Clock::time_point start )
{
    return std::chrono::duration<double, std::micro>( Clock::now() - start ).count();
}

// The time of one HIP call. With --sync the device is synchronized before the timer stops, to show whether the
// call leaves work behind.
template <typename Call>
double timeCall( const char* what, Call&& call )
{
    const Clock::time_point start      = Clock::now();
    const hipError_t        status     = call();
    const hipError_t        syncStatus = g_sync ? hipDeviceSynchronize() : hipSuccess;
    const double            us         = microsecondsSince( start );
    check( status, what );
    check( syncStatus, "hipDeviceSynchronize" );
    return us;
}

struct Summary
{
    size_t count  = 0;
    double min    = 0;
    double p05    = 0;
    double median = 0;
    double p95    = 0;
    double max    = 0;
    double mean   = 0;
};

Summary summarize( std::vector<double> values )
{
    Summary summary{};
    if( values.empty() )
        return summary;

    std::sort( values.begin(), values.end() );
    // Nearest rank, so that every figure is a value that was measured.
    const auto rank = [&]( double fraction ) {
        const size_t index = static_cast<size_t>( std::ceil( fraction * static_cast<double>( values.size() ) ) );
        return values[std::min( values.size(), std::max<size_t>( index, 1 ) ) - 1];
    };
    summary.count  = values.size();
    summary.min    = values.front();
    summary.p05    = rank( 0.05 );
    summary.median = rank( 0.5 );
    summary.p95    = rank( 0.95 );
    summary.max    = values.back();
    for( double value : values )
        summary.mean += value;
    summary.mean /= static_cast<double>( values.size() );
    return summary;
}

class Report
{
  public:
    void add( const std::string&         section,
              const std::string&         name,
              uint32_t                   pages,
              const std::string&         operation,
              const std::string&         phase,
              const std::string&         unit,
              const std::vector<double>& values )
    {
        if( values.empty() )
            return;
        rows_.push_back( { section, name, operation, phase, unit, pages, summarize( values ) } );
        print( rows_.back() );
    }

    void note( const std::string& text )
    {
        notes_.push_back( text );
        std::printf( "# %s\n", text.c_str() );
        std::fflush( stdout );
    }

    static void printHeader()
    {
        std::printf( "%-10s %-44s %5s %-22s %-6s %-5s %6s %9s %9s %9s %9s %9s %9s\n", "section", "case", "pages",
                     "operation", "phase", "unit", "n", "median", "p05", "p95", "min", "max", "mean" );
    }

    void writeCsv( const std::string& path ) const
    {
        std::ofstream file( path );
        if( !file )
            throw std::runtime_error( "Cannot write " + path );
        for( const std::string& text : notes_ )
            file << "# " << text << "\n";
        file << "section,case,pages,operation,phase,unit,n,median,p05,p95,min,max,mean\n";
        for( const Row& row : rows_ )
        {
            file << row.section << ",\"" << row.name << "\"," << row.pages << ",\"" << row.operation << "\"," << row.phase
                 << "," << row.unit << "," << row.summary.count << "," << row.summary.median << "," << row.summary.p05 << ","
                 << row.summary.p95 << "," << row.summary.min << "," << row.summary.max << "," << row.summary.mean << "\n";
        }
    }

  private:
    struct Row
    {
        std::string section, name, operation, phase, unit;
        uint32_t    pages;
        Summary     summary;
    };

    static void print( const Row& row )
    {
        std::printf( "%-10s %-44s %5u %-22s %-6s %-5s %6zu %9.1f %9.1f %9.1f %9.1f %9.1f %9.1f\n", row.section.c_str(),
                     row.name.c_str(), row.pages, row.operation.c_str(), row.phase.c_str(), row.unit.c_str(),
                     row.summary.count, row.summary.median, row.summary.p05, row.summary.p95, row.summary.min,
                     row.summary.max, row.summary.mean );
        std::fflush( stdout );
    }

    std::vector<Row>         rows_;
    std::vector<std::string> notes_;
};

// The times of one operation: those of the first repetition, which may pay for something once, apart from the rest.
struct Series
{
    std::vector<double> first;
    std::vector<double> later;

    void add( bool firstRepetition, double value ) { ( firstRepetition ? first : later ).push_back( value ); }

    void report( Report&            report,
                 const std::string& section,
                 const std::string& name,
                 uint32_t           pages,
                 const std::string& operation,
                 const std::string& unit = "us" ) const
    {
        report.add( section, name, pages, operation, "first", unit, first );
        report.add( section, name, pages, operation, "later", unit, later );
    }
};

// A reserved address range and the allocations made for it. Its destructor unmaps, releases and frees what is left,
// so that a measurement that throws leaves nothing behind. A thread may use it together with others as long as they
// touch different pages and slots.
class Arena
{
  public:
    Arena( size_t pageCount, size_t slotCount )
        : pageCount_( pageCount )
        , handles_( slotCount, nullptr )
        , mappedPages_( pageCount, 0 )
    {
        try
        {
            check( hipGetDevice( &device_ ), "hipGetDevice" );
            prop_.type            = hipMemAllocationTypePinned;
            prop_.location.type   = hipMemLocationTypeDevice;
            prop_.location.id     = device_;
            access_.location.type = hipMemLocationTypeDevice;
            access_.location.id   = device_;
            access_.flags         = hipMemAccessFlagsProtReadWrite;
            check( hipHostMalloc( reinterpret_cast<void**>( &hostPage_ ), pageBytes ), "hipHostMalloc" );
            reserveUs_ = timeCall( "hipMemAddressReserve", [&] {
                return hipMemAddressReserve( reinterpret_cast<void**>( &base_ ), pageCount_ * pageBytes, pageBytes, nullptr, 0 );
            } );
        }
        catch( ... )
        {
            cleanup();
            throw;
        }
    }

    ~Arena() { cleanup(); }

    Arena( const Arena& )            = delete;
    Arena& operator=( const Arena& ) = delete;

    double reserveUs() const { return reserveUs_; }

    double free()
    {
        const double us =
            timeCall( "hipMemAddressFree", [&] { return hipMemAddressFree( base_, pageCount_ * pageBytes ); } );
        base_ = nullptr;
        return us;
    }

    double create( size_t slot, size_t pages = 1 )
    {
        return timeCall( "hipMemCreate",
                         [&] { return hipMemCreate( &handles_.at( slot ), pages * pageBytes, &prop_, 0 ); } );
    }

    double map( size_t page, size_t slot, size_t pages = 1 )
    {
        const double us         = timeCall( "hipMemMap", [&] {
            return hipMemMap( address( page, pages ), pages * pageBytes, 0, handles_.at( slot ), 0 );
        } );
        mappedPages_.at( page ) = static_cast<uint32_t>( pages );
        return us;
    }

    // One call for the mappings that start at the page and cover pages pages together.
    double setAccess( size_t page, size_t pages = 1 )
    {
        return timeCall( "hipMemSetAccess",
                         [&] { return hipMemSetAccess( address( page, pages ), pages * pageBytes, &access_, 1 ); } );
    }

    double unmap( size_t page, size_t pages = 1 )
    {
        const double us =
            timeCall( "hipMemUnmap", [&] { return hipMemUnmap( address( page, pages ), pages * pageBytes ); } );
        std::fill_n( mappedPages_.begin() + page, pages, 0u );
        return us;
    }

    double release( size_t slot )
    {
        const double us     = timeCall( "hipMemRelease", [&] { return hipMemRelease( handles_.at( slot ) ); } );
        handles_.at( slot ) = nullptr;
        return us;
    }

    // A synchronous copy of one page from pinned host memory, as a scale for the times above.
    double write( size_t page, uint8_t value )
    {
        std::memset( hostPage_, value, pageBytes );
        return timeCall( "hipMemcpy",
                         [&] { return hipMemcpy( address( page ), hostPage_, pageBytes, hipMemcpyHostToDevice ); } );
    }

    double read( size_t page, uint8_t expected )
    {
        std::memset( hostPage_, static_cast<uint8_t>( ~expected ), pageBytes );
        const double us = timeCall( "hipMemcpy", [&] {
            return hipMemcpy( hostPage_, address( page ), pageBytes, hipMemcpyDeviceToHost );
        } );
        if( hostPage_[0] != expected || std::memcmp( hostPage_, hostPage_ + 1, pageBytes - 1 ) != 0 )
            throw std::runtime_error( "Page " + std::to_string( page ) + " does not read " + std::to_string( expected )
                                      + " in every byte; its first byte is " + std::to_string( hostPage_[0] ) );
        return us;
    }

  private:
    uint8_t* address( size_t page, size_t pages = 1 ) const
    {
        if( page >= pageCount_ || pages > pageCount_ - page )
            throw std::out_of_range( "Pages outside the reserved range" );
        return base_ + page * pageBytes;
    }

    void cleanup()
    {
        for( size_t page = 0; base_ && page < pageCount_; ++page )
        {
            if( mappedPages_[page] != 0 )
                warn( hipMemUnmap( base_ + page * pageBytes, mappedPages_[page] * pageBytes ), "hipMemUnmap" );
        }
        for( hipMemGenericAllocationHandle_t handle : handles_ )
        {
            if( handle )
                warn( hipMemRelease( handle ), "hipMemRelease" );
        }
        if( base_ )
            warn( hipMemAddressFree( base_, pageCount_ * pageBytes ), "hipMemAddressFree" );
        if( hostPage_ )
            warn( hipHostFree( hostPage_ ), "hipHostFree" );
        base_     = nullptr;
        hostPage_ = nullptr;
    }

    static void warn( hipError_t status, const char* what )
    {
        if( status != hipSuccess )
            std::fprintf( stderr, "cleanup: %s returned %s\n", what, hipGetErrorString( status ) );
    }

    int                                          device_ = 0;
    size_t                                       pageCount_;
    uint8_t*                                     base_      = nullptr;
    uint8_t*                                     hostPage_  = nullptr;
    double                                       reserveUs_ = 0;
    std::vector<hipMemGenericAllocationHandle_t> handles_;
    std::vector<uint32_t>                        mappedPages_;  // Pages of the mapping that starts at the page.
    hipMemAllocationProp                         prop_{};
    hipMemAccessDesc                             access_{};
};

uint8_t pageValue( uint32_t repetition, uint32_t page )
{
    return static_cast<uint8_t>( 1 + ( repetition * 37 + page * 11 ) % 251 );
}

uint32_t repetitions( const Options& options, uint32_t count )
{
    return 1 + std::min( options.maxReps, std::max( options.minReps, options.samples / count ) );
}

bool hasSection( const Options& options, const char* section )
{
    return ( "," + options.sections + "," ).find( std::string( "," ) + section + "," ) != std::string::npos;
}

void runEnvironment( Report& report )
{
    int device = 0;
    check( hipGetDevice( &device ), "hipGetDevice" );
    hipDeviceProp_t properties{};
    check( hipGetDeviceProperties( &properties, device ), "hipGetDeviceProperties" );
    int runtimeVersion = 0, driverVersion = 0;
    check( hipRuntimeGetVersion( &runtimeVersion ), "hipRuntimeGetVersion" );
    check( hipDriverGetVersion( &driverVersion ), "hipDriverGetVersion" );

    hipMemAllocationProp prop{};
    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id   = device;
    size_t minimum = 0, recommended = 0, freeBytes = 0, totalBytes = 0;
    check( hipMemGetAllocationGranularity( &minimum, &prop, hipMemAllocationGranularityMinimum ), "granularity" );
    check( hipMemGetAllocationGranularity( &recommended, &prop, hipMemAllocationGranularityRecommended ),
           "granularity" );
    check( hipMemGetInfo( &freeBytes, &totalBytes ), "hipMemGetInfo" );

    report.note( std::string( "device " ) + std::to_string( device ) + ": " + properties.name + ", " + properties.gcnArchName );
    report.note( "HIP headers " + std::to_string( HIP_VERSION_MAJOR ) + "." + std::to_string( HIP_VERSION_MINOR ) + "."
                 + std::to_string( HIP_VERSION_PATCH ) + " (" + HIP_VERSION_GITHASH + "), hipRuntimeGetVersion "
                 + std::to_string( runtimeVersion ) + ", hipDriverGetVersion " + std::to_string( driverVersion ) );
    report.note( "allocation granularity: minimum " + std::to_string( minimum ) + ", recommended "
                 + std::to_string( recommended ) + ", page " + std::to_string( pageBytes ) + " bytes" );
    report.note( "device memory: " + std::to_string( freeBytes >> 20 ) + " MiB free of " + std::to_string( totalBytes >> 20 ) );
    report.note( std::string( "timer: std::chrono::steady_clock, tick " )
                 + std::to_string( 1e9 * Clock::period::num / Clock::period::den ) + " ns. Timed calls "
                 + ( g_sync ? "include" : "do not include" ) + " a hipDeviceSynchronize()" );
#ifdef __linux__
    report.note( "PageSystem::invalidateDeviceTlb() maps host memory on this platform" );
#else
    report.note( "PageSystem::invalidateDeviceTlb() does nothing on this platform" );
#endif
    if( minimum == 0 || pageBytes % minimum != 0 )
        throw std::runtime_error( "The page size is not a multiple of the minimum allocation granularity" );

    std::vector<double> timer, synchronize, invalidate;
    for( int i = 0; i < 1000; ++i )
    {
        const Clock::time_point start = Clock::now();
        timer.push_back( microsecondsSince( start ) );
        const Clock::time_point syncStart = Clock::now();
        check( hipDeviceSynchronize(), "hipDeviceSynchronize" );
        synchronize.push_back( microsecondsSince( syncStart ) );
        const Clock::time_point tlbStart = Clock::now();
        PageSystem::invalidateDeviceTlb();
        invalidate.push_back( microsecondsSince( tlbStart ) );
    }
    report.add( "env", "empty timed region", 0, "steady_clock", "later", "us", timer );
    report.add( "env", "idle device", 0, "hipDeviceSynchronize", "later", "us", synchronize );
    report.add( "env", "PageSystem", 0, "invalidateDeviceTlb", "later", "us", invalidate );
}

// The first calls of the process, one page after the other, each call on its own line.
void runCold( Report& report )
{
    const uint32_t count = 16;
    Arena          arena( count, count );
    report.add( "cold", "first calls of the process", count, "hipMemAddressReserve", "first", "us", { arena.reserveUs() } );
    Series create, map, access, write, unmap, release;
    for( uint32_t i = 0; i < count; ++i )
    {
        create.add( i == 0, arena.create( i ) );
        map.add( i == 0, arena.map( i, i ) );
        access.add( i == 0, arena.setAccess( i ) );
        write.add( i == 0, arena.write( i, pageValue( 0, i ) ) );
    }
    for( uint32_t i = 0; i < count; ++i )
    {
        arena.read( i, pageValue( 0, i ) );
        unmap.add( i == 0, arena.unmap( i ) );
        release.add( i == 0, arena.release( i ) );
    }
    const std::string name = "first calls of the process";
    create.report( report, "cold", name, count, "hipMemCreate" );
    map.report( report, "cold", name, count, "hipMemMap" );
    access.report( report, "cold", name, count, "hipMemSetAccess" );
    write.report( report, "cold", name, count, "hipMemcpy to page" );
    unmap.report( report, "cold", name, count, "hipMemUnmap" );
    release.report( report, "cold", name, count, "hipMemRelease" );
}

void runReserve( Report& report, const Options& options )
{
    for( const uint32_t pages : { 16u, 4096u, 1024u * 1024u, options.virtualPages } )
    {
        Series reserve, free;
        for( uint32_t repetition = 0; repetition < 11; ++repetition )
        {
            Arena arena( pages, 0 );
            reserve.add( repetition == 0, arena.reserveUs() );
            free.add( repetition == 0, arena.free() );
        }
        const std::string name = "address range of " + std::to_string( pages / 16 ) + " MiB";
        reserve.report( report, "reserve", name, pages, "hipMemAddressReserve" );
        free.report( report, "reserve", name, pages, "hipMemAddressFree" );
    }

    Series construct, destroy;
    for( uint32_t repetition = 0; repetition < 11; ++repetition )
    {
        const Clock::time_point start = Clock::now();
        PageSystem*             pages = new PageSystem( options.virtualPages, ~0u );
        construct.add( repetition == 0, microsecondsSince( start ) );
        const Clock::time_point destroyStart = Clock::now();
        delete pages;
        destroy.add( repetition == 0, microsecondsSince( destroyStart ) );
    }
    const std::string name = "PageSystem of " + std::to_string( options.virtualPages / 16 ) + " MiB, no page mapped";
    construct.report( report, "reserve", name, options.virtualPages, "constructor" );
    destroy.report( report, "reserve", name, options.virtualPages, "destructor" );
}

// Maps count pages one call at a time, as PageSystem does, writes and reads them, and unmaps them again.
// newPhysical: every repetition creates its allocations and releases them. Otherwise they are created once and
// mapped again, which is what a pool of created pages would give.
// newVirtual: every repetition maps addresses that were never mapped. Otherwise it maps the same addresses again.
void runCycle( Report& report, const Options& options, uint32_t count, bool newPhysical, bool newVirtual )
{
    const uint32_t reps = repetitions( options, count );
    Arena          arena( static_cast<size_t>( newVirtual ? reps : 1 ) * count, count );
    if( !newPhysical )
    {
        for( uint32_t i = 0; i < count; ++i )
            arena.create( i );
    }

    Series create, map, access, firstWrite, secondWrite, read, unmap, release, mapRun, mapPage, unmapRun, unmapPage;
    for( uint32_t repetition = 0; repetition < reps; ++repetition )
    {
        const bool   first = repetition == 0;
        const size_t base  = newVirtual ? static_cast<size_t>( repetition ) * count : 0;

        const Clock::time_point mapStart = Clock::now();
        for( uint32_t i = 0; i < count; ++i )
        {
            if( newPhysical )
                create.add( first, arena.create( i ) );
            map.add( first, arena.map( base + i, i ) );
            access.add( first, arena.setAccess( base + i ) );
        }
        const double mapUs = microsecondsSince( mapStart );
        mapRun.add( first, mapUs / 1000 );
        mapPage.add( first, mapUs / count );

        for( uint32_t i = 0; i < count; ++i )
            firstWrite.add( first, arena.write( base + i, 0 ) );
        for( uint32_t i = 0; i < count; ++i )
            secondWrite.add( first, arena.write( base + i, pageValue( repetition, i ) ) );
        for( uint32_t i = 0; i < count; ++i )
            read.add( first, arena.read( base + i, pageValue( repetition, i ) ) );

        const Clock::time_point unmapStart = Clock::now();
        for( uint32_t i = 0; i < count; ++i )
        {
            unmap.add( first, arena.unmap( base + i ) );
            if( newPhysical )
                release.add( first, arena.release( i ) );
        }
        const double unmapUs = microsecondsSince( unmapStart );
        unmapRun.add( first, unmapUs / 1000 );
        unmapPage.add( first, unmapUs / count );
    }

    const std::string name = std::string( newPhysical ? "new allocation" : "reused allocation" ) + ", "
                             + ( newVirtual ? "new address" : "address mapped before" );
    create.report( report, "cycle", name, count, "hipMemCreate" );
    map.report( report, "cycle", name, count, "hipMemMap" );
    access.report( report, "cycle", name, count, "hipMemSetAccess" );
    mapPage.report( report, "cycle", name, count, "map, all calls per page" );
    mapRun.report( report, "cycle", name, count, "map, the run", "ms" );
    firstWrite.report( report, "cycle", name, count, "hipMemcpy, first write" );
    secondWrite.report( report, "cycle", name, count, "hipMemcpy, next write" );
    read.report( report, "cycle", name, count, "hipMemcpy, read" );
    unmap.report( report, "cycle", name, count, "hipMemUnmap" );
    release.report( report, "cycle", name, count, "hipMemRelease" );
    unmapPage.report( report, "cycle", name, count, "unmap, all calls per page" );
    unmapRun.report( report, "cycle", name, count, "unmap, the run", "ms" );
}

// The two ways HIP has to handle a run of pages with fewer calls. hipMemMap() takes one allocation and no offset
// into it, so a run of pages gets one mapping only when one allocation backs the whole run. hipMemSetAccess() and
// hipMemUnmap() accept a range of whole mappings.
void runRuns( Report& report, const Options& options, uint32_t count )
{
    const uint32_t reps = repetitions( options, count );

    // One allocation of count pages, one mapping. Its pages cannot be evicted one by one.
    {
        Arena  arena( count, 1 );
        Series create, map, access, unmap, release, mapPage, unmapPage;
        for( uint32_t repetition = 0; repetition < reps; ++repetition )
        {
            const bool              first    = repetition == 0;
            const Clock::time_point mapStart = Clock::now();
            create.add( first, arena.create( 0, count ) );
            map.add( first, arena.map( 0, 0, count ) );
            access.add( first, arena.setAccess( 0, count ) );
            mapPage.add( first, microsecondsSince( mapStart ) / count );
            for( uint32_t i = 0; i < count; ++i )
                arena.write( i, pageValue( repetition, i ) );
            for( uint32_t i = 0; i < count; ++i )
                arena.read( i, pageValue( repetition, i ) );
            const Clock::time_point unmapStart = Clock::now();
            unmap.add( first, arena.unmap( 0, count ) );
            release.add( first, arena.release( 0 ) );
            unmapPage.add( first, microsecondsSince( unmapStart ) / count );
        }
        const std::string name = "one allocation and one mapping for the run";
        create.report( report, "run", name, count, "hipMemCreate" );
        map.report( report, "run", name, count, "hipMemMap" );
        access.report( report, "run", name, count, "hipMemSetAccess" );
        mapPage.report( report, "run", name, count, "map, all calls per page" );
        unmap.report( report, "run", name, count, "hipMemUnmap" );
        release.report( report, "run", name, count, "hipMemRelease" );
        unmapPage.report( report, "run", name, count, "unmap, all calls per page" );
    }

    // An allocation and a mapping for each page, as today, and one hipMemSetAccess() and one hipMemUnmap() for the run.
    {
        Arena  arena( count, count );
        Series create, map, access, unmap, release, mapPage, unmapPage;
        for( uint32_t repetition = 0; repetition < reps; ++repetition )
        {
            const bool              first    = repetition == 0;
            const Clock::time_point mapStart = Clock::now();
            for( uint32_t i = 0; i < count; ++i )
            {
                create.add( first, arena.create( i ) );
                map.add( first, arena.map( i, i ) );
            }
            access.add( first, arena.setAccess( 0, count ) );
            mapPage.add( first, microsecondsSince( mapStart ) / count );
            for( uint32_t i = 0; i < count; ++i )
                arena.write( i, pageValue( repetition, i ) );
            for( uint32_t i = 0; i < count; ++i )
                arena.read( i, pageValue( repetition, i ) );
            const Clock::time_point unmapStart = Clock::now();
            unmap.add( first, arena.unmap( 0, count ) );
            for( uint32_t i = 0; i < count; ++i )
                release.add( first, arena.release( i ) );
            unmapPage.add( first, microsecondsSince( unmapStart ) / count );
        }
        const std::string name = "one hipMemSetAccess and hipMemUnmap for the run";
        create.report( report, "run", name, count, "hipMemCreate" );
        map.report( report, "run", name, count, "hipMemMap" );
        access.report( report, "run", name, count, "hipMemSetAccess" );
        mapPage.report( report, "run", name, count, "map, all calls per page" );
        unmap.report( report, "run", name, count, "hipMemUnmap" );
        release.report( report, "run", name, count, "hipMemRelease" );
        unmapPage.report( report, "run", name, count, "unmap, all calls per page" );
    }
}

// Whether a call gets slower with the number of pages that are mapped already: the pages of a frame, in blocks.
void runScale( Report& report, const Options& options )
{
    const uint32_t count = options.scalePages;
    const uint32_t block = 4096;
    Arena          arena( count, count );
    for( uint32_t first = 0; first < count; first += block )
    {
        const uint32_t      end = std::min( count, first + block );
        std::vector<double> create, map, access, page;
        for( uint32_t i = first; i < end; ++i )
        {
            const Clock::time_point start = Clock::now();
            create.push_back( arena.create( i ) );
            map.push_back( arena.map( i, i ) );
            access.push_back( arena.setAccess( i ) );
            page.push_back( microsecondsSince( start ) );
        }
        const std::string name = "with " + std::to_string( first ) + " pages mapped already";
        report.add( "scale", name, end - first, "hipMemCreate", "later", "us", create );
        report.add( "scale", name, end - first, "hipMemMap", "later", "us", map );
        report.add( "scale", name, end - first, "hipMemSetAccess", "later", "us", access );
        report.add( "scale", name, end - first, "map, all calls per page", "later", "us", page );
    }
    for( uint32_t i = 0; i < count; i += 509 )
        arena.write( i, pageValue( 1, i ) );
    for( uint32_t i = 0; i < count; i += 509 )
        arena.read( i, pageValue( 1, i ) );
    for( uint32_t first = 0; first < count; first += block )
    {
        const uint32_t      end = std::min( count, first + block );
        std::vector<double> unmap, release;
        for( uint32_t i = first; i < end; ++i )
        {
            unmap.push_back( arena.unmap( i ) );
            release.push_back( arena.release( i ) );
        }
        const std::string name = "with " + std::to_string( count - first ) + " pages mapped still";
        report.add( "scale", name, end - first, "hipMemUnmap", "later", "us", unmap );
        report.add( "scale", name, end - first, "hipMemRelease", "later", "us", release );
    }
}

// Whether the calls of several threads run side by side. PageSystem holds one lock around them today.
void runThreads( Report& report, const Options& options )
{
    const uint32_t count  = 4096;
    int            device = 0;
    check( hipGetDevice( &device ), "hipGetDevice" );
    for( const uint32_t threadCount : options.threads )
    {
        Series wall, pagesPerSecond, call;
        for( uint32_t repetition = 0; repetition < 4; ++repetition )
        {
            Arena                            arena( count, count );
            std::vector<std::vector<double>> calls( threadCount );
            std::vector<std::string>         errors( threadCount );
            std::vector<std::thread>         workers;
            const Clock::time_point          start = Clock::now();
            for( uint32_t t = 0; t < threadCount; ++t )
            {
                workers.emplace_back( [&, t] {
                    try
                    {
                        check( hipSetDevice( device ), "hipSetDevice" );
                        for( uint32_t i = t; i < count; i += threadCount )
                        {
                            const Clock::time_point pageStart = Clock::now();
                            arena.create( i );
                            arena.map( i, i );
                            arena.setAccess( i );
                            calls[t].push_back( microsecondsSince( pageStart ) );
                        }
                    }
                    catch( const std::exception& e )
                    {
                        errors[t] = e.what();
                    }
                } );
            }
            for( std::thread& worker : workers )
                worker.join();
            const double us = microsecondsSince( start );
            for( const std::string& error : errors )
            {
                if( !error.empty() )
                    throw std::runtime_error( error );
            }
            wall.add( repetition == 0, us / 1000 );
            pagesPerSecond.add( repetition == 0, count / ( us * 1e-6 ) );
            for( const std::vector<double>& threadCalls : calls )
            {
                for( double value : threadCalls )
                    call.add( repetition == 0, value );
            }
            for( uint32_t i = 0; i < count; i += 61 )
                arena.write( i, pageValue( repetition, i ) );
            for( uint32_t i = 0; i < count; i += 61 )
                arena.read( i, pageValue( repetition, i ) );
        }
        const std::string name = std::to_string( threadCount ) + " threads, new allocation, new address";
        wall.report( report, "threads", name, count, "map, the run", "ms" );
        pagesPerSecond.report( report, "threads", name, count, "pages mapped", "1/s" );
        call.report( report, "threads", name, count, "map, all calls per page" );
    }
}

// The processor time the calling thread has used, in user and in kernel mode, in microseconds.
struct ThreadCpu
{
    double user   = 0;
    double kernel = 0;
};

ThreadCpu threadCpu()
{
    ThreadCpu cpu;
#ifdef _WIN32
    FILETIME creation, exit, kernel, user;
    if( !GetThreadTimes( GetCurrentThread(), &creation, &exit, &kernel, &user ) )
        throw std::runtime_error( "GetThreadTimes failed" );
    const auto microseconds = []( const FILETIME& time ) {
        return static_cast<double>( ( static_cast<uint64_t>( time.dwHighDateTime ) << 32 ) | time.dwLowDateTime ) / 10;
    };
    cpu.user   = microseconds( user );
    cpu.kernel = microseconds( kernel );
#else
    // Linux reports the two modes together.
    timespec time{};
    if( clock_gettime( CLOCK_THREAD_CPUTIME_ID, &time ) != 0 )
        throw std::runtime_error( "clock_gettime failed" );
    cpu.user = time.tv_sec * 1e6 + time.tv_nsec * 1e-3;
#endif
    return cpu;
}

// Whether a mapping call computes or waits: the processor time of the calling thread against the time of the calls.
// The processor time has a coarse tick, so it is taken over many calls.
void runCpu( Report& report )
{
    const uint32_t count = 4096;
    Arena          arena( count, count );
    for( uint32_t i = 0; i < count; ++i )
        arena.create( i );

    Series mapWall, mapUser, mapKernel, unmapWall, unmapUser, unmapKernel;
    for( uint32_t repetition = 0; repetition < 5; ++repetition )
    {
        const bool first = repetition == 0;

        ThreadCpu               before = threadCpu();
        const Clock::time_point start  = Clock::now();
        for( uint32_t i = 0; i < count; ++i )
            arena.map( i, i );
        mapWall.add( first, microsecondsSince( start ) / count );
        ThreadCpu after = threadCpu();
        mapUser.add( first, ( after.user - before.user ) / count );
        mapKernel.add( first, ( after.kernel - before.kernel ) / count );

        before                             = threadCpu();
        const Clock::time_point unmapStart = Clock::now();
        for( uint32_t i = 0; i < count; ++i )
            arena.unmap( i );
        unmapWall.add( first, microsecondsSince( unmapStart ) / count );
        after = threadCpu();
        unmapUser.add( first, ( after.user - before.user ) / count );
        unmapKernel.add( first, ( after.kernel - before.kernel ) / count );
    }
    const std::string name = "the calling thread, per call";
    mapWall.report( report, "cpu", name, count, "hipMemMap, elapsed" );
    mapUser.report( report, "cpu", name, count, "hipMemMap, user" );
    mapKernel.report( report, "cpu", name, count, "hipMemMap, kernel" );
    unmapWall.report( report, "cpu", name, count, "hipMemUnmap, elapsed" );
    unmapUser.report( report, "cpu", name, count, "hipMemUnmap, user" );
    unmapKernel.report( report, "cpu", name, count, "hipMemUnmap, kernel" );
}

// The device memory that 1 GiB of pages takes when the pages are allocated and mapped in runs of a given length, from
// what hipMemGetInfo() reports as free. On gfx1201 with HIP 7.18 the report moves in steps of 64 MiB.
void runMemory( Report& report )
{
    const uint32_t count = 16384;
    for( const uint32_t length : { 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 12u, 16u, 64u } )
    {
        Series bytesPerPage;
        for( uint32_t repetition = 0; repetition < 3; ++repetition )
        {
            Arena  arena( count, count );
            size_t freeBefore = 0, freeAfter = 0, total = 0;
            check( hipMemGetInfo( &freeBefore, &total ), "hipMemGetInfo" );
            uint32_t mapped = 0;
            for( uint32_t first = 0; first + length <= count; first += length )
            {
                arena.create( first, length );
                arena.map( first, first, length );
                arena.setAccess( first, length );
                mapped += length;
            }
            check( hipDeviceSynchronize(), "hipDeviceSynchronize" );
            check( hipMemGetInfo( &freeAfter, &total ), "hipMemGetInfo" );
            bytesPerPage.add( repetition == 0, ( static_cast<double>( freeBefore ) - static_cast<double>( freeAfter ) ) / mapped );
        }
        bytesPerPage.report( report, "memory", "runs of " + std::to_string( length ) + " pages", count,
                             "device memory per page", "bytes" );
    }
}

void evict( PageSystem& pages, uint32_t firstPage, uint32_t count, uint32_t reusablePageCount )
{
    std::vector<EvictionCandidate> candidates;
    for( uint32_t i = 0; i < count; ++i )
        candidates.push_back( { firstPage + i, 0 } );
    pages.enqueueEvictedPages( HostSpan<EvictionCandidate>( candidates.data(), candidates.size() ), reusablePageCount );
}

// PageSystem::map() as the loader calls it. The first map() after an eviction applies the eviction, so it is timed
// apart from the others.
// reuse: the evicted pages keep their allocations for the pages mapped next. Otherwise they are released.
// newVirtual: every repetition maps page ids that were never mapped. Otherwise two sets of ids take turns.
void runPageSystem( Report& report, const Options& options, uint32_t count, bool reuse, bool newVirtual )
{
    const uint32_t reps = repetitions( options, count );
    PageSystem     pages( options.virtualPages, ~0u );
    const auto firstPage = [&]( uint32_t repetition ) { return ( newVirtual ? repetition : repetition % 2 ) * count; };

    Series map, mapRun, applyRun, applyPage;
    for( uint32_t repetition = 0; repetition < reps; ++repetition )
    {
        const bool     first = repetition == 0;
        const uint32_t base  = firstPage( repetition );
        // Without a pending eviction the first map() is like the others.
        const bool applies = repetition > 0;

        const Clock::time_point start = Clock::now();
        for( uint32_t i = 0; i < count; ++i )
        {
            const Clock::time_point callStart = Clock::now();
            pages.map( base + i );
            const double us = microsecondsSince( callStart );
            if( i == 0 && applies )
            {
                applyRun.add( repetition == 1, us / 1000 );
                applyPage.add( repetition == 1, us / count );
            }
            else
            {
                map.add( first, us );
            }
        }
        mapRun.add( first, microsecondsSince( start ) / 1000 );

        if( pages.mappedPageCount() != count )
            throw std::runtime_error( "PageSystem maps " + std::to_string( pages.mappedPageCount() ) + " pages and not "
                                      + std::to_string( count ) );
        evict( pages, base, count, reuse ? count : 0 );
    }

    const std::string name = std::string( "PageSystem, " ) + ( reuse ? "evicted pages reused" : "evicted pages released" )
                             + ", " + ( newVirtual ? "new page id" : "page id mapped before" );
    map.report( report, "pagesystem", name, count, "map()" );
    applyPage.report( report, "pagesystem", name, count, "map() after eviction, per evicted page" );
    applyRun.report( report, "pagesystem", name, count, "map() after eviction", "ms" );
    mapRun.report( report, "pagesystem", name, count, "map(), the run with the eviction", "ms" );
}

// PageSystem::map() for pages that planRuns() announced as neighbours: they share one allocation and one mapping, a
// power of two of them and up to PageSystem::MAX_RUN_PAGES.
void runPageSystemRuns( Report& report, const Options& options, uint32_t count )
{
    const uint32_t reps = repetitions( options, count );
    PageSystem     pages( options.virtualPages, ~0u );

    Series plan, map, mapRun, mapPage, evictPage;
    for( uint32_t repetition = 0; repetition < reps; ++repetition )
    {
        const bool            first = repetition == 0;
        std::vector<uint32_t> pageIds( count );
        for( uint32_t i = 0; i < count; ++i )
            pageIds[i] = repetition * count + i;

        // An announcement applies the eviction of the pages of the last repetition.
        const Clock::time_point evictStart = Clock::now();
        pages.planRuns( {} );
        if( repetition > 0 )
            evictPage.add( repetition == 1, microsecondsSince( evictStart ) / count );

        const Clock::time_point start = Clock::now();
        pages.planRuns( pageIds );
        plan.add( first, microsecondsSince( start ) );
        for( const uint32_t pageId : pageIds )
        {
            const Clock::time_point callStart = Clock::now();
            pages.map( pageId );
            map.add( first, microsecondsSince( callStart ) );
        }
        const double us = microsecondsSince( start );
        mapRun.add( first, us / 1000 );
        mapPage.add( first, us / count );

        // Runs of the most pages, then one for every bit of the pages left: a run has a power of two pages.
        uint32_t allocations = count / PageSystem::MAX_RUN_PAGES;
        for( uint32_t rest = count % PageSystem::MAX_RUN_PAGES; rest != 0; rest &= rest - 1 )
            allocations++;
        if( pages.mappedPageCount() != count || pages.allocationCount() != allocations )
            throw std::runtime_error( "PageSystem has " + std::to_string( pages.mappedPageCount() ) + " pages in "
                                      + std::to_string( pages.allocationCount() ) + " allocations and not "
                                      + std::to_string( count ) + " in " + std::to_string( allocations ) );
        evict( pages, pageIds.front(), count, 0 );
    }

    const std::string name = "PageSystem, pages announced as neighbours";
    plan.report( report, "pagesystem", name, count, "planRuns()" );
    map.report( report, "pagesystem", name, count, "map()" );
    mapPage.report( report, "pagesystem", name, count, "map, all calls per page" );
    mapRun.report( report, "pagesystem", name, count, "map(), the run", "ms" );
    evictPage.report( report, "pagesystem", name, count, "eviction, per evicted page" );
}

std::vector<uint32_t> parseList( const std::string& text )
{
    std::vector<uint32_t> values;
    size_t                start = 0;
    while( start < text.size() )
    {
        const size_t end = std::min( text.find( ',', start ), text.size() );
        values.push_back( static_cast<uint32_t>( std::stoul( text.substr( start, end - start ) ) ) );
        start = end + 1;
    }
    if( values.empty() )
        throw std::invalid_argument( "Empty list" );
    return values;
}

void usage()
{
    std::printf(
        "vmm_mapping_cost [--counts 1,16,64,256,1024] [--samples N] [--min-reps N] [--max-reps N]\n"
        "                 [--scale-pages N] [--virtual-pages N] [--threads 1,2,4] [--sync] [--csv file]\n"
        "                 [--sections env,cold,reserve,cycle,run,scale,threads,cpu,memory,pagesystem]\n"
        "Times the HIP virtual memory calls behind the VMM loader's PageSystem. --sync adds a\n"
        "hipDeviceSynchronize() to every timed call. Times are in microseconds unless the unit says ms.\n" );
}

Options parseOptions( int argc, char** argv )
{
    Options options;
    for( int i = 1; i < argc; ++i )
    {
        const std::string argument = argv[i];
        const auto        value    = [&]() -> std::string {
            if( i + 1 >= argc )
                throw std::invalid_argument( argument + " needs a value" );
            return argv[++i];
        };
        if( argument == "--counts" )
            options.counts = parseList( value() );
        else if( argument == "--threads" )
            options.threads = parseList( value() );
        else if( argument == "--samples" )
            options.samples = static_cast<uint32_t>( std::stoul( value() ) );
        else if( argument == "--min-reps" )
            options.minReps = static_cast<uint32_t>( std::stoul( value() ) );
        else if( argument == "--max-reps" )
            options.maxReps = static_cast<uint32_t>( std::stoul( value() ) );
        else if( argument == "--scale-pages" )
            options.scalePages = static_cast<uint32_t>( std::stoul( value() ) );
        else if( argument == "--virtual-pages" )
            options.virtualPages = static_cast<uint32_t>( std::stoul( value() ) );
        else if( argument == "--sections" )
            options.sections = value();
        else if( argument == "--csv" )
            options.csv = value();
        else if( argument == "--sync" )
            options.sync = true;
        else
            throw std::invalid_argument( "Unknown argument " + argument );
    }
    for( const uint32_t count : options.counts )
    {
        if( count == 0 )
            throw std::invalid_argument( "A page count of zero" );
    }
    if( options.minReps == 0 || options.maxReps < options.minReps )
        throw std::invalid_argument( "--min-reps must be at least 1 and at most --max-reps" );
    return options;
}

}  // namespace

int main( int argc, char** argv )
{
    for( int i = 1; i < argc; ++i )
    {
        if( std::strcmp( argv[i], "--help" ) == 0 || std::strcmp( argv[i], "-h" ) == 0 )
        {
            usage();
            return 0;
        }
    }

    Report report;
    int    status = 0;
    try
    {
        const Options options = parseOptions( argc, argv );
        g_sync                = options.sync;

        int deviceCount = 0;
        check( hipGetDeviceCount( &deviceCount ), "hipGetDeviceCount" );
        if( deviceCount == 0 )
            throw std::runtime_error( "No HIP device" );
        int               device      = 0;
        const char* const deviceIndex = std::getenv( "HIP_DEMAND_TEST_DEVICE" );
        if( deviceIndex )
            device = std::atoi( deviceIndex );
        check( hipSetDevice( device ), "hipSetDevice" );
        int vmmSupported = 0;
        check( hipDeviceGetAttribute( &vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, device ),
               "hipDeviceGetAttribute" );
        if( !vmmSupported )
            throw std::runtime_error( "The HIP device has no virtual memory management" );

        Report::printHeader();
        // First, so that its calls are the first of the process.
        if( hasSection( options, "cold" ) )
            runCold( report );
        if( hasSection( options, "env" ) )
            runEnvironment( report );
        if( hasSection( options, "reserve" ) )
            runReserve( report, options );
        for( const uint32_t count : options.counts )
        {
            if( hasSection( options, "cycle" ) )
            {
                runCycle( report, options, count, true, true );
                runCycle( report, options, count, true, false );
                runCycle( report, options, count, false, true );
                runCycle( report, options, count, false, false );
            }
            if( hasSection( options, "run" ) )
                runRuns( report, options, count );
            if( hasSection( options, "pagesystem" ) )
            {
                runPageSystem( report, options, count, false, true );
                runPageSystem( report, options, count, false, false );
                runPageSystem( report, options, count, true, true );
                runPageSystem( report, options, count, true, false );
                runPageSystemRuns( report, options, count );
            }
        }
        if( hasSection( options, "scale" ) )
            runScale( report, options );
        if( hasSection( options, "threads" ) )
            runThreads( report, options );
        if( hasSection( options, "cpu" ) )
            runCpu( report );
        if( hasSection( options, "memory" ) )
            runMemory( report );
        check( hipDeviceSynchronize(), "hipDeviceSynchronize" );
        if( !options.csv.empty() )
            report.writeCsv( options.csv );
    }
    catch( const std::exception& e )
    {
        std::fprintf( stderr, "vmm_mapping_cost: %s\n", e.what() );
        status = 1;
    }
    return status;
}
