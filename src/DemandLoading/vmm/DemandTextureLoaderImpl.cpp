#include "DemandTextureLoaderImpl.h"
#include "../Internal/TextureDescriptorCheck.h"
#include "KernelsCodeObject.h"
#include "WhiteBlackTile.h"
#include <DemandLoading/Logging.h>
#include <ImageSource/TextureInfo.h>

#include <algorithm>
#include <array>

namespace hip_demand::vmm {

namespace {

class HipCallback
{
  public:
    virtual ~HipCallback() = default;
    static void enqueue( hipStream_t stream, HipCallback* callback )
    {
        HIP_CHECK( hipLaunchHostFunc( stream, &staticCallback, callback ) );
    }

    // The function that the stream calls, on a thread of the HIP runtime. No exception goes into the runtime.
    static void staticCallback( void* arg ) noexcept
    {
        try
        {
            std::unique_ptr<HipCallback> callback( static_cast<HipCallback*>( arg ) );
            callback->callback();
        }
        catch( ... )
        {
            logMessage( LogLevel::Error, "vmm loader: a stream callback failed" );
        }
    }

  protected:
    virtual void callback() = 0;
};

class ProcessRequestCallback : public HipCallback
{
  public:
    explicit ProcessRequestCallback( DemandTextureLoaderImpl& loader, Ticket ticket )
        : loader_( loader )
        , ticket_( std::move( ticket ) )
    {
    }

  protected:
    void callback() override { loader_.processRequestsCallback( std::move( ticket_ ) ); }

  private:
    DemandTextureLoaderImpl& loader_;
    Ticket                   ticket_;
};

constexpr uint32_t maxTexturesLimit = 1024 * 1024;
constexpr uint32_t maxMipLevels = 32;

PageTable createPageTable( const Options& options )
{
    PageTable pageTable{};
    pageTable.textureTiles = PageTable::Range( 0, options.vmm.maxVirtualPages );
    return pageTable;
}

uint32_t roundUpToMultipleOf32( uint32_t value )
{
    return ( value + 31 ) & 0xFFFFFFE0;
}

void validateImage( const TextureInfo& image )
{
    if( !image.isValid )
        throw std::runtime_error( "Invalid image" );
    if( getBytesPerChannel( image.format ) == 0 )
        throw std::invalid_argument( "Unsupported hipArray_Format" );
    if( image.width == 0 )
        throw std::runtime_error( "Unsupported width: 0" );
    if( image.height == 0 )
        throw std::runtime_error( "Unsupported height: 0" );
    if( image.numMipLevels == 0 )
        throw std::runtime_error( "Unsupported mip count: 0" );
    if( image.numChannels == 0 || image.numChannels > 4 )
        throw std::runtime_error( "Unsupported channel count: " + std::to_string( image.numChannels ) );
}

uint32_t computeMipTailFirstLevel( const TextureInfo& image, uint32_t bytesPerTexel, size_t pageBytes )
{
    uint32_t firstLevel = image.numMipLevels;
    size_t   tailBytes  = 0;
    for( uint32_t level = image.numMipLevels; level-- > 0; )
    {
        const uint2  dimensions = mipDimensions( make_uint2( image.width, image.height ), level );
        const size_t bytes      = static_cast<size_t>( bytesPerTexel ) * dimensions.x * dimensions.y;
        if( bytes > pageBytes - tailBytes )
            break;

        tailBytes += bytes;
        firstLevel = level;
    }
    return firstLevel;
}

void removeCompleteTickets( std::vector<std::shared_ptr<TicketImpl>>& tickets )
{
    tickets.erase( std::remove_if( tickets.begin(), tickets.end(),
                                   []( const std::shared_ptr<TicketImpl>& ticket ) { return ticket->numTasksRemaining() == 0; } ),
                   tickets.end() );
}

// Makes room for count more elements, so that these elements go into the vector with no allocation. A vector that
// is full grows by a factor, as it does itself: a reserve of the exact size with each call copies the vector with
// each call.
template <class T>
void reserveMore( std::vector<T>& values, size_t count )
{
    const size_t needed = values.size() + count;
    if( needed > values.capacity() )
        values.reserve( std::max( needed, values.capacity() + values.capacity() / 2 ) );
}

}  // namespace

const Options& DemandTextureLoaderImpl::requireValidOptions( const Options& options )
{
    // Each function below makes no HIP call. The order is the order of the texts: the tag comes first.
    requireVmmBackend( options );
    budgetOf( options );
    PageSystem::validateVirtualPageCount( options.vmm.maxVirtualPages );
    resourceTableOf( options );
    if( options.maxRequests == 0 )
        throw std::invalid_argument( "Options::maxRequests must be 1 or more, got 0" );
    return options;
}

const Options& DemandTextureLoaderImpl::requireVmmBackend( const Options& options )
{
    // This loader takes the options of the VMM backend only. Options with the tag of the hardware backend, which is
    // the default tag, or with no backend came to the wrong loader.
    if( options.backend != Backend::Vmm )
        throw std::invalid_argument( "Options::backend must be Backend::Vmm for the VMM loader, got "
                                     + std::to_string( static_cast<uint32_t>( options.backend ) ) );
    return options;
}

DemandTextureLoaderImpl::Budget DemandTextureLoaderImpl::budgetOf( const Options& options )
{
    // The allowance of the workers is an int64_t. A page count of a size_t of bytes fits there, with room for the
    // 32 bits that planEvictions() adds for the requests that go beyond the budget.
    static_assert( std::numeric_limits<size_t>::max() / PageSystem::PAGE_BYTES
                       <= static_cast<uint64_t>( std::numeric_limits<int64_t>::max() ) - std::numeric_limits<uint32_t>::max(),
                   "the page count of a budget must fit the allowance" );

    Budget budget{};
    budget.limited = options.maxTextureBytes != 0;
    budget.pages   = options.maxTextureBytes / PageSystem::PAGE_BYTES;
    // Less than one page. Rounded down it is no page: that is no budget that the loader can keep, and it is not
    // "no limit" either.
    if( budget.limited && budget.pages == 0 )
        throw std::invalid_argument( "Options::maxTextureBytes must be 0 (no limit) or " + std::to_string( PageSystem::PAGE_BYTES )
                                     + " or more for the VMM loader, which keeps the budget in pages of 64 KiB, got "
                                     + std::to_string( options.maxTextureBytes ) );
    return budget;
}

ResourceTable DemandTextureLoaderImpl::resourceTableOf( const Options& options )
{
    if( options.maxTextures == 0 || options.maxTextures > maxTexturesLimit )
        throw std::invalid_argument( "maxTextures must be between 1 and " + std::to_string( maxTexturesLimit ) );

    ResourceTable table{};
    table.textureTiles          = ResourceTable::Range( 0, options.vmm.maxVirtualPages );
    table.textureInfos          = ResourceTable::Range( table.textureTiles.end(), options.maxTextures );
    const uint32_t cascadeCount = options.vmm.enableCascades ? options.maxTextures * MAX_TILED_MIP_LEVELS : 0;
    table.cascades              = ResourceTable::Range( table.textureInfos.end(), cascadeCount );

    // The cause is an option, so the exception is that of a wrong option.
    uint32_t resourceCount = 0;
    if( !safeAdd( table.textureTiles.count, table.textureInfos.count, resourceCount )
        || !safeAdd( resourceCount, table.cascades.count, resourceCount ) )
        throw std::invalid_argument(
            "Cannot create demand texture loader: the pages of VmmOptions::maxVirtualPages, the "
            "textures of Options::maxTextures and their cascades need more resource ids than "
            "the uint32_t limit" );

    return table;
}

DemandTextureLoaderImpl::DemandTextureLoaderImpl( const Options& options )
    // Each check of the options comes first, before the page system makes the first HIP call.
    : options_( requireValidOptions( options ) )
    , budget_( budgetOf( options_ ) )
    // The budget is kept by planEvictions(), which may go beyond it. The second argument is not the budget: the page
    // system has no limit of its own.
    , pageSystem_( options_.vmm.maxVirtualPages, ~0u )
    , resourceTable_( resourceTableOf( options_ ) )
    , pageTable_( createPageTable( options_ ) )
    , requestProcessor_( this, options_.maxThreads, options_.maxRequests )
    , uploadPool_( requestProcessor_.threadCount() * 3, &hipCalls_ )
    , bits_( resourceTable_.count() )
{
    // Before the first pass has planned, preloadTextures() may map up to the budget.
    if( budget_.limited )
        mapAllowance_.store( static_cast<int64_t>( budget_.pages ) );
}

void DemandTextureLoaderImpl::init()
{
    assert( !kernels_.module );
    // The constructor examined the options: requireValidOptions().
    assert( options_.maxRequests != 0 );

    // The kernels are a part of the library. The loader reads no code object file, also not one beside the library.
    logMessage( LogLevel::Debug, "vmm loader: kernels from the library, %zu bytes", kernelsCodeObjectSize );
    HIP_CHECK( hipModuleLoadData( &kernels_.module, kernelsCodeObject ) );
    HIP_CHECK( hipModuleGetFunction( &kernels_.collectRequests, kernels_.module, "collectRequestsAndEvictionCandidates" ) );
    HIP_CHECK( hipModuleGetFunction( &kernels_.updateProcessedResources, kernels_.module, "updateProcessedResources" ) );
    HIP_CHECK( hipModuleGetFunction( &kernels_.updateEvictedPages, kernels_.module, "updateEvictedPages" ) );
    HIP_CHECK( hipModuleGetFunction( &kernels_.updateUnloadedResources, kernels_.module, "updateUnloadedResources" ) );

    options_.enableEviction = options_.enableEviction && options_.vmm.maxEvictedPages > 0;

    hipStream_t stream                = nullptr;
    deviceContext_.resourceTable      = resourceTable_;
    deviceContext_.pageSize           = pageSystem_.pageBytes();
    deviceContext_.pageMemory         = pageSystem_.virtualAddressSpace();
    deviceContext_.residenceBits      = deviceAllocArray<uint32_t>( bits_.wordCount(), true, stream );
    deviceContext_.textureInfos       = deviceAllocArray<DeviceTextureInfo>( options_.maxTextures, true, stream );
    deviceContext_.referenceBits      = deviceAllocArray<uint32_t>( bits_.wordCount(), true, stream );
    deviceContext_.requestedResources = deviceAllocArray<uint32_t>( options_.maxRequests, false, stream );
    deviceContext_.counters = deviceAllocArray<uint32_t>( static_cast<size_t>( CounterIndex::NumCounters ), true, stream );
    deviceContext_.processedResources = deviceAllocArray<uint32_t>( options_.maxRequests, false, stream );
    if( options_.enableEviction )
    {
        deviceContext_.requestIfResident = true;
        deviceContext_.evictionCandidates = deviceAllocArray<EvictionCandidate>( options_.vmm.maxEvictedPages, false, stream );
        // 4 bits per resource, 8 values per uint32_t
        deviceContext_.lru = deviceAllocArray<uint32_t>( ceilDiv( resourceTable_.textureTiles.count, 8u ), true, stream );
    }
    HIP_CHECK( hipStreamSynchronize( stream ) );

    // Host transfer buffers
    requestedResources_  = hostAllocArray<uint32_t>( deviceContext_.requestedResources.len );
    counters_            = hostAllocArray<uint32_t>( deviceContext_.counters.len, true );
    eviction_.candidates = hostAllocArray<EvictionCandidate>( deviceContext_.evictionCandidates.len );
    eviction_.victims    = hostAllocArray<EvictionCandidate>( deviceContext_.evictionCandidates.len );
    processed_.resources = hostAllocArray<uint32_t>( options_.maxRequests );
}

DemandTextureLoaderImpl::~DemandTextureLoaderImpl()
{
    // A destructor throws nothing. What follows frees with calls that only warn.
    try
    {
        requestProcessor_.stop();
        uploadPool_.drain();
    }
    catch( const std::exception& e )
    {
        logMessage( LogLevel::Error,
                    "vmm loader: the end of the loader did not wait for its workers and its uploads: %s", e.what() );
    }
    catch( ... )
    {
        logMessage( LogLevel::Error, "vmm loader: the end of the loader did not wait for its workers and its uploads" );
    }

    if( kernels_.module )
    {
        HIP_WARN( hipModuleUnload( kernels_.module ) );
        kernels_ = {};
    }

    deviceFreeArray( deviceContext_.residenceBits );
    deviceFreeArray( deviceContext_.lru );
    deviceFreeArray( deviceContext_.textureInfos );
    deviceFreeArray( deviceContext_.referenceBits );
    deviceFreeArray( deviceContext_.requestedResources );
    deviceFreeArray( deviceContext_.evictionCandidates );
    deviceFreeArray( deviceContext_.processedResources );
    deviceFreeArray( deviceContext_.counters );

    hostFreeArray( requestedResources_ );
    hostFreeArray( counters_ );
    hostFreeArray( eviction_.candidates );
    hostFreeArray( eviction_.victims );
    hostFreeArray( processed_.resources );
}

// The guard of a registration. It notes the entries that the call puts into the map of the image records, and its
// destructor takes them back when the call throws. That destroys the new image records, and each one gives its
// reference to the image source back. An image record that was there before the call is not in the guard: a call
// that throws changed nothing of it.
class DemandTextureLoaderImpl::NewImages
{
  public:
    explicit NewImages( ImageMap& images )
        : images_( images )
    {
    }
    ~NewImages()
    {
        // The removal of an entry with a pointer as its key does not throw.
        for( const ImageSource* key : keys_ )
            images_.erase( key );
    }
    NewImages( const NewImages& )            = delete;
    NewImages& operator=( const NewImages& ) = delete;

    // Puts a new record into the map and returns it. A step that throws leaves the map as it was.
    // The caller found no entry of this key, with the lock of the map held from that search to this call.
    ImageRecord& add( const ImageSource* key, std::unique_ptr<ImageRecord> record )
    {
        // The place of the key first: the guard must know each entry that is in the map.
        keys_.push_back( key );
        try
        {
            const auto [entry, inserted] = images_.try_emplace( key, std::move( record ) );
            assert( inserted );
            // An entry that was there is not one of this call: the guard must not take it back.
            if( !inserted )
                keys_.pop_back();
            return *entry->second;
        }
        catch( ... )
        {
            keys_.pop_back();
            throw;
        }
    }

    // The call registered its textures: the entries stay.
    void keep() noexcept { keys_.clear(); }

  private:
    ImageMap&                       images_;
    std::vector<const ImageSource*> keys_;
};

// The same image source is the same ImageSource object: the key is the address of the object. The loader makes
// no call of the source here, also not getHash().
ImageRecord& DemandTextureLoaderImpl::findOrMakeImage( const std::shared_ptr<ImageSource>& imageSource, NewImages& newImages )
{
    const auto found = images_.find( imageSource.get() );
    if( found != images_.end() )
        return *found->second;

    hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
    auto record = std::make_unique<ImageRecord>( imageSource );
    hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
    return newImages.add( imageSource.get(), std::move( record ) );
}

// A registration is all or nothing: a call that throws registers nothing and uses no id, also a call that throws
// std::bad_alloc. So the steps that can throw come first. They change nothing that another thread or a later call
// can see, or the guard of the call takes the change back: the new entries of the map of the image records, which
// only a registration reads, with mutex_ held. The steps that publish the texture come last, and they do not
// throw: the texture goes into textures_, and then into the list of its image record. So a worker that copies
// that list never gets a texture of a call that throws.
// Before each step that allocates is a place where a test makes the step throw std::bad_alloc.
uint32_t DemandTextureLoaderImpl::createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& requested )
{
    const TextureDescriptor descriptor = internal::checkedDescriptor( requested, "createTexture" );
    std::lock_guard lock( mutex_ );

    if( !imageSource )
        throw std::invalid_argument( "Image source is null" );

    if( textures_.size() >= options_.maxTextures )
        throw std::runtime_error( "Maximum demand texture count exceeded" );

    // The image record: the one of an image source that has a texture already, or a new one.
    NewImages    newImages( images_ );
    ImageRecord& image = findOrMakeImage( imageSource, newImages );

    // The texture. A local owner holds it.
    const uint32_t textureId = static_cast<uint32_t>( textures_.size() );
    hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
    auto texture = std::make_unique<DemandTextureImpl>( textureId, &image, descriptor );

    // The room in the two lists.
    hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
    reserveMore( textures_, 1 );
    hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
    std::lock_guard texturesLock( image.texturesMutex );
    reserveMore( image.textures, 1 );

    // No step from here on throws: the two lists have the room.
    DemandTextureImpl* const registered = texture.get();
    textures_.push_back( std::move( texture ) );
    image.textures.push_back( registered );
    newImages.keep();
    return textureId;
}

uint32_t DemandTextureLoaderImpl::createUdimTexture( const std::vector<std::shared_ptr<ImageSource>>& imageSources,
                                                     const std::vector<TextureDescriptor>&            textureDescs,
                                                     uint32_t                                         udim,
                                                     uint32_t                                         vdim,
                                                     uint32_t                                         numChannels )
{
    // Each descriptor that the call takes, also that of an empty cell.
    std::vector<TextureDescriptor> descriptors;
    descriptors.reserve( textureDescs.size() );
    for( const TextureDescriptor& requested : textureDescs )
        descriptors.push_back( internal::checkedDescriptor( requested, "createUdimTexture" ) );
    std::scoped_lock lock( mutex_, metadataMutex_ );

    constexpr uint32_t maxGridDimension = 0xFFFF;  // DeviceTextureInfo::udimGrid packs udim and vdim into 16 bits each.
    constexpr uint32_t maxChannels      = 0xFF;    // DeviceTextureInfo packs the channel count and index into 8 bits each.
    if( udim == 0 || vdim == 0 )
        throw std::invalid_argument( "udim and vdim must both be positive" );
    if( udim > maxGridDimension || vdim > maxGridDimension )
        throw std::invalid_argument( "udim and vdim must not exceed " + std::to_string( maxGridDimension ) );
    if( numChannels == 0 || numChannels > maxChannels )
        throw std::invalid_argument( "numChannels must be between 1 and " + std::to_string( maxChannels ) );

    const size_t textureCount = static_cast<size_t>( udim ) * vdim * numChannels;
    if( imageSources.size() != textureCount )
        throw std::invalid_argument( "Expected one image source per UDIM grid cell and channel: "
                                     + std::to_string( textureCount ) + ", got " + std::to_string( imageSources.size() ) );
    if( textureDescs.size() != textureCount )
        throw std::invalid_argument( "Expected one texture descriptor per UDIM grid cell and channel: "
                                     + std::to_string( textureCount ) + ", got " + std::to_string( textureDescs.size() ) );
    if( textureCount > options_.maxTextures - textures_.size() )
        throw std::runtime_error( "Maximum demand texture count exceeded" );

    // tex2DGradUdim() maps grid coordinates onto subtextures as fractions of their extent.
    for( size_t i = 0; i < textureCount; ++i )
    {
        if( imageSources[i] && !descriptors[i].normalizedCoords )
            throw std::invalid_argument( "UDIM subtextures must use normalized coordinates" );
    }

    const uint32_t                    startTextureId = static_cast<uint32_t>( textures_.size() );
    const DemandTextureImpl::UdimGrid grid{ startTextureId, udim, vdim, numChannels };

    // The steps that can throw, as in createTexture(). A cell is a texture as each other: a cell whose image
    // source has a texture already, in this grid or outside it, gets the image record of that source.
    // The image record and the texture of each cell. Local owners hold the textures. The grid is a field of the
    // texture from here on, so no texture is registered without it.
    NewImages                                       newImages( images_ );
    std::vector<std::unique_ptr<DemandTextureImpl>> cells;
    cells.reserve( textureCount );
    // The number of the cells of this call that each image record gets.
    std::unordered_map<ImageRecord*, size_t> cellsOfImage;
    for( size_t i = 0; i < textureCount; ++i )
    {
        // An empty cell has no image record.
        ImageRecord* const image = imageSources[i] ? &findOrMakeImage( imageSources[i], newImages ) : nullptr;
        hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
        cells.push_back( std::make_unique<DemandTextureImpl>( startTextureId + static_cast<uint32_t>( i ), image, descriptors[i] ) );
        cells.back()->udim = grid;
        if( image )
            ++cellsOfImage[image];
    }

    // The room in textures_, and in the list of each image record of the call.
    hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
    reserveMore( textures_, textureCount );
    for( const auto& [image, cellCount] : cellsOfImage )
    {
        hipCalls_.registrationCheckpoint( internal::HipOperation::VmmRegistration );
        std::lock_guard texturesLock( image->texturesMutex );
        reserveMore( image->textures, cellCount );
    }

    // No step from here on throws: each list has the room, and the lock of a mutex that the thread does not hold
    // does not fail. In the order of the ids.
    for( std::unique_ptr<DemandTextureImpl>& cell : cells )
    {
        DemandTextureImpl* const registered = cell.get();
        textures_.push_back( std::move( cell ) );
        if( registered->image )
        {
            std::lock_guard texturesLock( registered->image->texturesMutex );
            registered->image->textures.push_back( registered );
        }
    }
    newImages.keep();
    return startTextureId;
}

uint32_t DemandTextureLoaderImpl::sharedIdCount( uint32_t textureId ) const
{
    std::lock_guard lock( mutex_ );
    if( textureId >= textures_.size() || textures_[textureId]->isEmpty() )
        return 0;
    ImageRecord&    image = *textures_[textureId]->image;
    std::lock_guard texturesLock( image.texturesMutex );
    return static_cast<uint32_t>( image.textures.size() );
}

void DemandTextureLoaderImpl::setUdimFields( DeviceTextureInfo& info, const DemandTextureImpl::UdimGrid& udim ) const
{
    if( udim.isUdim() )
        info.setUdimGrid( udim.startTexture, udim.udim, udim.vdim, udim.channels );
}

void DemandTextureLoaderImpl::launchPrepare( hipStream_t stream, DeviceContextBlock& block )
{
    // An aborted loader leaves the block as it is.
    if( aborted_.load() )
        return;

    std::lock_guard lock( mutex_ );
    if( aborted_.load() )
        return;

    // What a last publication that failed left in the list of the loaded resources. They are resident on the host
    // only, and beginLoading() refuses such a resource: no request loads it again. This call publishes them, on the
    // stream of the caller, so that the next launch finds them resident. A HIP error throws to the caller, and the
    // list stays. With a pass in work the list is that of the pass, and its last worker publishes it.
    // Before the unloads: an unload of such a resource then finds it resident on the device and on the host.
    if( passesInWork() == 0 )
        updateProcessedResources( stream );

    // Before the preload, which can use the room.
    unloadPendingTextures( stream );

    const uint32_t textureCount = static_cast<uint32_t>( textures_.size() );
    if( options_.vmm.preloadTextures && preloadedTextureCount_ < textureCount )
    {
        const uint32_t firstTexture = preloadedTextureCount_;
        preloadedTextureCount_      = textureCount;
        preloadTextures( stream, firstTexture, textureCount );
    }

    if( aborted_.load() )
        return;

    DeviceContext deviceContext = deviceContext_;
    deviceContext.textureInfos  = deviceContext.textureInfos.subspan( 0, textures_.size() );
    clearEvictedPages( stream );
    memset( deviceContext.referenceBits, 0, stream );
    internal::fillBlock( block, deviceContext );
}

Ticket DemandTextureLoaderImpl::processRequests( hipStream_t stream, const DeviceContextBlock& block )
{
    if( aborted_.load() )
        return TicketImpl::createCancelled( stream, abortState_ );

    std::lock_guard lock( mutex_ );

    Ticket ticket          = TicketImpl::create( stream, abortState_ );
    bool   otherPassInWork = false;
    {
        std::lock_guard ticketsLock( tickets_.mutex );
        // abort() sets its flag before it takes the tickets under this lock: a ticket that it does not find here
        // finds the flag set.
        if( aborted_.load() )
            return TicketImpl::createCancelled( stream, abortState_ );
        removeCompleteTickets( tickets_.inWork );
        otherPassInWork = !tickets_.inWork.empty();
        tickets_.inWork.push_back( TicketImpl::getImpl( ticket ) );
    }

    try
    {
        // Refuse a block that is not of this loader before a pointer of it is read: its context bytes can be those
        // of the other backend, or of no backend. The ticket of the pass is in the list of the loader here, so the
        // pass that this exception ends has a complete ticket.
        const std::string refusal = internal::blockRefusal( block, Backend::Vmm );
        if( !refusal.empty() )
            throw std::invalid_argument( "vmm loader: processRequests: " + refusal );
        const DeviceContext& deviceContext = vmm::deviceContext( block );

        // What a last publication that failed left in the list: see launchPrepare(). It goes to the device before
        // the workers of this pass add to the list, which has room for the resources of one pass.
        if( !otherPassInWork )
            updateProcessedResources( stream );

        memset( deviceContext.counters, 0, stream );

        const uint32_t resourcesPerThread = std::max( 32U, roundUpToMultipleOf32( resourceTable_.count() / 65536U ) );
        const uint32_t blockSize          = 256;
        const uint32_t resourcesPerBlock  = resourcesPerThread * blockSize;
        const uint32_t gridSize           = ceilDiv( resourceTable_.count(), resourcesPerBlock );

        clearEvictedPages( stream );

        launchNum_++;
        uint32_t lruThreshold = lruEvictable;
        void*    arguments[]  = { &deviceContext_, &launchNum_, &lruThreshold };
        HIP_CHECK( hipCalls_.call( internal::HipOperation::VmmStartPass, [&] {
            return hipModuleLaunchKernel( kernels_.collectRequests, gridSize, 1, 1, blockSize, 1, 1, 0, stream, arguments, nullptr );
        } ) );
        memcpyDtoH( requestedResources_, deviceContext.requestedResources, stream );
        memcpyDtoH( counters_, deviceContext.counters, stream );
        if( eviction_.candidates.len > 0 )
            memcpyDtoH( eviction_.candidates, deviceContext.evictionCandidates, stream );
        ProcessRequestCallback::enqueue( stream, new ProcessRequestCallback( *this, ticket ) );
    }
    catch( ... )
    {
        // The thread of the caller: the call throws and returns no ticket, and the failure does not count. The
        // stream callback, which starts the pass, was not queued: the pass has no request, and its ticket, which is
        // in the list of the loader, is complete.
        TicketImpl::getImpl( ticket )->initialize( 0 );
        throw;
    }
    return ticket;
}

uint32_t DemandTextureLoaderImpl::passesInWork()
{
    std::lock_guard lock( tickets_.mutex );
    removeCompleteTickets( tickets_.inWork );
    return static_cast<uint32_t>( tickets_.inWork.size() );
}

std::shared_ptr<TicketImpl> DemandTextureLoaderImpl::lastPassTicket()
{
    std::lock_guard lock( tickets_.mutex );
    return tickets_.inWork.empty() ? nullptr : tickets_.inWork.back();
}

void DemandTextureLoaderImpl::abort()
{
    if( aborted_.exchange( true ) )
        return;

    // Only locks that no thread holds during a HIP call from here on: the mutexes of the request processor, of
    // its queue, of the ticket list and of the tickets.
    uploadPool_.abandon();
    requestProcessor_.abort();

    std::vector<std::shared_ptr<TicketImpl>> tickets;
    {
        std::lock_guard lock( tickets_.mutex );
        tickets.swap( tickets_.inWork );
    }
    size_t cancelledCount = 0;
    for( const std::shared_ptr<TicketImpl>& ticket : tickets )
    {
        cancelledCount += ticket->numTasksRemaining() != 0 ? 1 : 0;
        ticket->cancel();
    }
    logMessage( LogLevel::Warn, "vmm loader: aborted, %zu request passes were in work", cancelledCount );
}

void DemandTextureLoaderImpl::throwIfAborted() const
{
    if( aborted_.load() )
        throw std::runtime_error( "the loader is aborted" );
}

void DemandTextureLoaderImpl::processRequestsCallback( Ticket ticket ) noexcept
{
    // abort() completed the ticket. The stream of a healthy device still comes here.
    if( aborted_.load() )
        return;

    // The number of requests of the launch. This step cannot fail: it is two reads of host memory. So a pass that
    // fails after it still knows its total.
    // The device counters may exceed the list sizes; clamping here avoids an atomicMin on the device.
    const uint32_t requestCount = std::min( static_cast<uint32_t>( requestedResources_.len ),
                                            counters_.ptr[static_cast<uint32_t>( CounterIndex::RequestedResources )] );
    try
    {
        planAndSubmitPass( requestCount, ticket );
    }
    catch( const std::exception& e )
    {
        failPass( ticket, requestCount, e.what() );
    }
    catch( ... )
    {
        failPass( ticket, requestCount, "an exception that is no std::exception" );
    }
}

// Ends a pass whose stream callback failed before its requests went to a worker. The total of the ticket is the
// number of requests that the callback read, and none remains: a total of 0 says that the launch asked for
// nothing, and that is not the case here. The requests count as failed. The launch requests them again.
void DemandTextureLoaderImpl::failPass( Ticket& ticket, uint32_t requestCount, const char* message ) noexcept
{
    // abort() completed the ticket, and a pass that abort() ended is no failure.
    if( aborted_.load() )
        return;
    try
    {
        bool first = false;
        {
            std::lock_guard lock( stats_.mutex );
            stats_.failedRequests += requestCount;
            first                      = !stats_.passFailureReported;
            stats_.passFailureReported = true;
        }
        logMessage( first ? LogLevel::Error : LogLevel::Debug,
                    "vmm loader: a request pass failed before a worker got its %u requests: %s", requestCount, message );
    }
    catch( ... )
    {
    }
    TicketImpl::getImpl( ticket )->finish( requestCount );
}

void DemandTextureLoaderImpl::planAndSubmitPass( uint32_t requestCount, Ticket ticket )
{
    const uint32_t evictableCount = options_.enableEviction ? counters_.ptr[static_cast<uint32_t>( CounterIndex::EvictionCandidates )] : 0;

    {
        std::lock_guard lock( eviction_.mutex );

        // Residence bits of the pending victims were cleared on the device before this pass, so no kernel launched
        // after it reads their pages and they can be unmapped.
        if( eviction_.pendingUnmapCount > 0 )
            releaseEvictedPages( requestCount );
        eviction_.pendingUnmapCount = 0;
        eviction_.clearCount        = planEvictions( requestCount, evictableCount );
    }

    // Planning the runs unmaps the evicted pages.
    if( aborted_.load() )
        return;

    hipCalls_.faultPoint( internal::HipOperation::VmmPlanPass );
    planPageRuns( requestCount );
    requestProcessor_.submit( requestedResources_.ptr, requestCount, std::move( ticket ) );
}

// Lets the page system give the pages of this pass that are next to each other one mapping. A mapping takes about
// 0.2 ms whatever its size, one at a time for the whole process, which is most of the time of a pass.
void DemandTextureLoaderImpl::planPageRuns( uint32_t requestCount )
{
    // The memory of a run is freed only when all of its pages are evicted, which would keep a budget from making
    // room, so the pages get a mapping each when there is a budget. Without one, no page is evicted.
    // A white or black tile may join a shared page, which a page of a run cannot.
    if( budget_.limited || options_.vmm.coalesceWhiteBlackTiles )
        return;

    std::vector<uint32_t> pageIds;
    pageIds.reserve( requestCount );
    for( uint32_t i = 0; i < requestCount; ++i )
    {
        const uint32_t resourceId = requestedResources_.ptr[i];
        if( resourceTable_.textureTiles.contains( resourceId ) )
            pageIds.push_back( resourceTable_.textureTiles.getLocalId( resourceId ) );
    }
    pageSystem_.planRuns( std::move( pageIds ) );
}

// Decides how many tiles the workers of this pass may map and returns the number of victims picked into
// eviction_.victims, to make room for the requests that have to wait.
uint32_t DemandTextureLoaderImpl::planEvictions( uint32_t requestCount, uint32_t evictableCount )
{
    if( !budget_.limited )
    {
        mapAllowance_.store( std::numeric_limits<int64_t>::max() );
        return 0;
    }
    // The budget has 64 bits, and so has the arithmetic with it. The counts of the device and of the page system have
    // 32 bits.
    const uint64_t budget = budget_.pages;

    // A tile or a mip tail takes one page, unless it joins a shared white or black page.
    uint64_t pageRequests = 0;
    for( uint32_t i = 0; i < requestCount; ++i )
        pageRequests += resourceTable_.textureTiles.contains( requestedResources_.ptr[i] ) ? 1u : 0u;

    const uint64_t inUse     = pageSystem_.pagesInUseAfterEvictions();
    const uint64_t freePages = budget > inUse ? budget - inUse : 0;
    const uint64_t shortfall = pageRequests > freePages ? pageRequests - freePages : 0;
    // What eviction cannot make room for: every other resident tile was read by the last launch.
    const uint64_t pinned     = shortfall > evictableCount ? shortfall - evictableCount : 0;
    const uint64_t overBudget = options_.vmm.strictPhysicalLimit ? 0 : pinned;
    // The sum fits: freePages is not more than the budget, overBudget has 32 bits, and budgetOf() has the assert.
    mapAllowance_.store( static_cast<int64_t>( freePages + overBudget ) );
    {
        std::lock_guard statsLock( stats_.mutex );
        stats_.budgetExhausted = options_.vmm.strictPhysicalLimit && pinned > 0;
    }

    // An excess over the budget, mapped when nothing could be evicted, goes as soon as its tiles are no longer read.
    const uint64_t excess      = inUse > budget ? inUse - budget : 0;
    const uint32_t listedCount = std::min( static_cast<uint32_t>( eviction_.candidates.len ), evictableCount );
    const uint32_t victimCount = static_cast<uint32_t>( std::min<uint64_t>( shortfall + excess, listedCount ) );
    if( victimCount == 0 )
        return 0;

    // The tiles unread for longest go first.
    EvictionCandidate* const candidates = eviction_.candidates.ptr;
    std::partial_sort( candidates, candidates + victimCount, candidates + listedCount,
                       []( EvictionCandidate a, EvictionCandidate b ) { return a.lru > b.lru; } );
    std::copy( candidates, candidates + victimCount, eviction_.victims.ptr );
    return victimCount;
}

bool DemandTextureLoaderImpl::acquirePage()
{
    if( mapAllowance_.fetch_sub( 1 ) > 0 )
        return true;
    mapAllowance_.fetch_add( 1 );
    return false;
}

void DemandTextureLoaderImpl::releasePage()
{
    mapAllowance_.fetch_add( 1 );
}

void DemandTextureLoaderImpl::notePagesInUse()
{
    const uint32_t  pagesInUse = pageSystem_.pagesInUse();
    std::lock_guard lock( stats_.mutex );
    stats_.peakPagesInUse = std::max( stats_.peakPagesInUse, pagesInUse );
}

// Logs a failure the first time its resource has it. A resource that fails is requested again by every launch.
// A request that abort() ended is no failure.
void DemandTextureLoaderImpl::reportOnce( uint32_t resourceId, const char* message )
{
    if( aborted_.load() )
        return;

    {
        std::lock_guard lock( stats_.mutex );
        if( !stats_.reportedResources.insert( resourceId ).second )
            return;
    }
    logMessage( LogLevel::Error, "vmm loader: resource %u: %s", resourceId, message );
}

// Counts a request that a thread of the loader left with an error that is no failed read, and logs it the first
// time for its resource. The caller leaves the resource not resident, so the next launch requests it again.
void DemandTextureLoaderImpl::failRequest( uint32_t resourceId, const char* message ) noexcept
{
    // A request that abort() ended is no failure.
    if( aborted_.load() )
        return;
    try
    {
        {
            std::lock_guard lock( stats_.mutex );
            stats_.failedRequests++;
        }
        reportOnce( resourceId, message );
    }
    catch( ... )
    {
    }
}

// Counts the resources of a last publication that failed on a worker. They stay in the list: they are resident on
// the host, and the next launchPrepare() or processRequests() tells the device.
void DemandTextureLoaderImpl::failPublication( const char* message ) noexcept
{
    if( aborted_.load() )
        return;
    try
    {
        uint32_t count = 0;
        {
            std::lock_guard lock( processed_.mutex );
            count = processed_.count;
        }
        // The workers loaded nothing: the publication had nothing to tell the device.
        if( count == 0 )
            return;
        bool first = false;
        {
            std::lock_guard lock( stats_.mutex );
            stats_.failedRequests += count;
            first                      = !stats_.passFailureReported;
            stats_.passFailureReported = true;
        }
        logMessage( first ? LogLevel::Error : LogLevel::Debug,
                    "vmm loader: the device update at the end of a request pass failed, %u resources wait for the next "
                    "launchPrepare(): %s",
                    count, message );
    }
    catch( ... )
    {
    }
}

void DemandTextureLoaderImpl::addTransferredBytes( size_t bytes )
{
    std::lock_guard lock( stats_.mutex );
    stats_.bytesTransferredToDevice += bytes;
}

void DemandTextureLoaderImpl::releaseEvictedPages( uint32_t reusablePageCount )
{
    const HostSpan<EvictionCandidate> victims = eviction_.victims.subspan( 0, eviction_.pendingUnmapCount );

    std::lock_guard lock( bits_.mutex );
    pageSystem_.enqueueEvictedPages( victims, reusablePageCount );
    for( size_t i = 0; i < victims.len; ++i )
        bits_.residence.set( resourceTable_.textureTiles.getResourceId( victims.ptr[i].pageId ), false );
}

void DemandTextureLoaderImpl::clearEvictedPages( hipStream_t stream )
{
    if( !options_.enableEviction )
        return;

    std::lock_guard lock( eviction_.mutex );
    if( eviction_.clearCount == 0 )
        return;

    assert( eviction_.pendingUnmapCount == 0 );

    const uint32_t resourcesPerThread = 2;
    const uint32_t blockSize          = 256;
    const uint32_t resourcesPerBlock  = resourcesPerThread * blockSize;
    const uint32_t gridSize           = ceilDiv( eviction_.clearCount, resourcesPerBlock );
    DeviceContext  deviceContext      = deviceContext_;
    void*          args[]             = { &deviceContext, &eviction_.clearCount };
    // The kernel reads the victims from the device's candidate list, which the host has copied already.
    memcpyHtoD( deviceContext_.evictionCandidates, eviction_.victims, eviction_.clearCount, stream );
    HIP_CHECK( hipModuleLaunchKernel( kernels_.updateEvictedPages, gridSize, 1, 1, blockSize, 1, 1, 0, stream, args, nullptr ) );

    eviction_.pendingUnmapCount = eviction_.clearCount;
    eviction_.clearCount        = 0;
}

bool DemandTextureLoaderImpl::beginLoading( uint32_t resourceId )
{
    std::lock_guard lock( bits_.mutex );
    if( bits_.residence.test( resourceId ) || bits_.loading.test( resourceId ) )
        return false;

    bits_.loading.set( resourceId, true );
    return true;
}

void DemandTextureLoaderImpl::endLoading( uint32_t resourceId, bool resident )
{
    std::lock_guard lock( bits_.mutex );
    bits_.residence.set( resourceId, resident );
    bits_.loading.set( resourceId, false );
}

// Loads the metadata and the mip tail of the textures created since the last launchPrepare(), which calls this with
// mutex_ held, and publishes them to the device, so that the next launch finds them resident.
void DemandTextureLoaderImpl::preloadTextures( hipStream_t stream, uint32_t firstTexture, uint32_t endTexture )
{
    std::vector<uint32_t> loaded;
    loaded.reserve( 2 * static_cast<size_t>( endTexture - firstTexture ) );

    // A resource that fails here is not resident: a launch that samples its texture requests it, and a worker tries again.
    // An image that does not open is no failure here: processTextureInfo() makes its texture loaded and empty, and
    // its record is resident with the records of the other textures. The log has the failed open one time.
    const auto load = [&]( uint32_t resourceId, auto&& process ) {
        if( !beginLoading( resourceId ) )
            return false;

        bool resident = false;
        try
        {
            resident = process();
        }
        catch( const std::exception& e )
        {
            reportOnce( resourceId, e.what() );
        }
        catch( ... )
        {
            // Each type ends here: the claim of the resource must end below.
            reportOnce( resourceId, "an exception that is no std::exception" );
        }
        endLoading( resourceId, resident );
        if( resident )
            loaded.push_back( resourceId );
        return resident;
    };

    for( uint32_t textureId = firstTexture; textureId < endTexture; ++textureId )
    {
        if( aborted_.load() )
            return;

        DemandTextureImpl& texture = *textures_[textureId];
        if( !load( resourceTable_.textureInfos.getResourceId( textureId ), [&] {
                processTextureInfo( stream, texture );
                return true;
            } ) )
            continue;

        // An empty UDIM cell, a texture whose image did not open and an image without a level that fits in a
        // page have no mip tail. The mip tail is a page of the image.
        const uint32_t mipTailPage = texture.isEmpty() ? INVALID_PAGE : imageLayout( *texture.image ).mipTailPage;
        if( mipTailPage == INVALID_PAGE )
            continue;

        load( resourceTable_.textureTiles.getResourceId( mipTailPage ), [&] {
            // Without room in the budget the mip tail waits for a request, which can evict for it.
            if( !acquirePage() )
                return false;
            try
            {
                processMipTail( stream, *texture.image, mipTailPage );
            }
            catch( ... )
            {
                releasePage();
                throw;
            }
            notePagesInUse();
            return true;
        } );
    }

    // The device's list takes maxRequests resources at a time.
    const size_t chunkSize = deviceContext_.processedResources.len;
    for( size_t first = 0; first < loaded.size(); first += chunkSize )
    {
        if( aborted_.load() )
            return;

        const uint32_t count  = static_cast<uint32_t>( std::min( chunkSize, loaded.size() - first ) );
        auto           upload = uploadPool_.acquire<uint32_t>( chunkSize, stream );
        std::copy_n( loaded.data() + first, count, upload.span().ptr );
        publishResources( stream, upload.span(), count );
        // On the thread of the caller: a retirement that fails throws to the caller of launchPrepare().
        upload.retire();
    }
}

void DemandTextureLoaderImpl::processRequest( hipStream_t stream, uint32_t resourceId ) noexcept
{
    if( aborted_.load() )
        return;

    if( !beginLoading( resourceId ) )
        return;

    bool success  = false;
    bool acquired = false;
    try
    {
        hipCalls_.faultPoint( internal::HipOperation::VmmRequest );
        const Resource resource   = decodeResource( resourceId );
        const bool     needsPage  = resource.type == Resource::Type::Tile || resource.type == Resource::Type::MipTail;
        bool           mappedPage = needsPage;
        acquired                  = needsPage && acquirePage();
        if( needsPage && !acquired )
        {
            // No room in this pass. The launch requests the tile again, and the victims picked for it are gone by then.
            std::lock_guard lock( stats_.mutex );
            stats_.deniedRequests++;
        }
        else
        {
            switch( resource.type )
            {
                case Resource::Type::TextureId:
                    processTextureInfo( stream, getTexture( resource.textureId ) );
                    break;
                case Resource::Type::Tile:
                    mappedPage = processTile( stream, resource.tile );
                    break;
                case Resource::Type::MipTail:
                    processMipTail( stream, *resource.mipTail.image, resource.mipTail.pageId );
                    break;
                case Resource::Type::Cascade:
                    processCascade( stream, resource.cascade );
                    break;
                default:
                    throw std::logic_error( "Unhandled resource type: " + std::to_string( static_cast<uint32_t>( resource.type ) ) );
            }
            if( acquired && !mappedPage )
                releasePage();
            if( mappedPage )
                notePagesInUse();

            {
                std::lock_guard lock( processed_.mutex );
                // The list has room for the resources of one pass. A list that is full fails the request, and
                // writes nothing beyond the list: that needs two passes in work at one time, which the loader does
                // not support.
                if( processed_.count >= processed_.resources.len )
                    throw std::runtime_error( "the list of the loaded resources of the pass is full" );
                processed_.resources.ptr[processed_.count++] = resourceId;
            }
            success = true;
        }
    }
    // The request owns its failures: each type of exception ends here, so that the worker ends the task of the
    // ticket. The resource stays not resident. A read that the image source failed does not come here: the
    // resource is then resident and reads as zero. An image that does not open does not come here either: its
    // texture is then loaded and empty.
    catch( const std::exception& e )
    {
        if( acquired )
            releasePage();
        failRequest( resourceId, e.what() );
    }
    catch( ... )
    {
        if( acquired )
            releasePage();
        failRequest( resourceId, "an exception that is no std::exception" );
    }

    endLoading( resourceId, success );
}

DemandTextureImpl& DemandTextureLoaderImpl::getTexture( uint32_t textureId )
{
    std::lock_guard lock( mutex_ );
    return *textures_.at( textureId );
}

DeviceTextureInfo DemandTextureLoaderImpl::imageLayout( const ImageRecord& image ) const
{
    std::lock_guard lock( metadataMutex_ );
    return image.layout;
}

// The open fails in three ways: open() throws, the source is not open after it, or its info is not valid. Each
// type of exception is a failed open, as each type is a failed read in readOrReport().
// The loader opens an image one time, and the result is for good. A later request for the record of a texture
// makes no call of the image source: the record of a texture can fail after the open, at its upload, and the next
// request for it does not open the image again.
// Two workers that need one image do not open it at the same time. The second one waits for the first one and
// then takes its result.
bool DemandTextureLoaderImpl::openImage( ImageRecord& image, TextureInfo& info, std::string& error )
{
    std::lock_guard lock( image.openMutex );
    // The worker can come here after a wait for the open of another worker. After abort() it starts no call of
    // an image source.
    throwIfAborted();
    switch( image.openState.load() )
    {
        case ImageRecord::OpenState::Open:
            info = image.info;
            return true;
        case ImageRecord::OpenState::Failed:
            error = image.openError;
            return false;
        case ImageRecord::OpenState::NotOpened:
            break;
    }

    try
    {
        image.source->open( &info );
        if( !image.source->isOpen() )
            error = "the image source is not open after open()";
        else
            validateImage( info );
    }
    catch( const std::exception& e )
    {
        error = e.what();
    }
    catch( ... )
    {
        error = "an exception that is no std::exception";
    }
    // The open can take long. A request that abort() ended is no failed open, and it stores no result.
    throwIfAborted();
    if( error.empty() )
    {
        image.info = info;
        image.openState.store( ImageRecord::OpenState::Open );
        return true;
    }
    image.openError = error;
    image.openState.store( ImageRecord::OpenState::Failed );
    return false;
}

void DemandTextureLoaderImpl::processTextureInfo( hipStream_t stream, DemandTextureImpl& texture )
{
    throwIfAborted();
    auto upload = uploadPool_.acquire<DeviceTextureInfo>( 1, stream );

    // A texture with no texel is loaded and empty. Its record has these two bits and the grid, and it has no level
    // and no page: a lookup returns zero and says "resident". There are two such textures:
    //  - An empty UDIM cell, which has no image.
    //  - A texture whose image does not open. Its record is resident, so no launch requests the texture again, and
    //    a client that launches until nothing is requested comes to its end.
    TextureInfo imageInfo{};
    bool        open = false;
    if( !texture.isEmpty() )
    {
        std::string error;
        open = openImage( *texture.image, imageInfo, error );
        // The log has an image that did not open one time for the texture.
        if( !open && !texture.openFailureReported.exchange( true ) )
            logMessage( LogLevel::Error, "vmm loader: texture %u: the image did not open, and the texture is empty: %s",
                        texture.id, error.c_str() );
    }

    {
        std::lock_guard lock( metadataMutex_ );
        // The levels of an image get their pages one time. A request that fails after this step keeps them: the
        // next request for the record builds it from the layout and takes no new page.
        if( open && !texture.image->layout.isLoaded() )
            buildLayout( *texture.image, imageInfo );
        queueRecord( stream, texture, upload.span() );
    }
    // The end of the normal path. A retirement that fails is a failure of this request.
    upload.retire();

    // A texture that was registered after a read of its image failed has no line in the log for that read. It
    // reads the zeros too, so it gets its line here, one time, with the text of the first read that failed. The
    // read does not count again. No lock of the image is held at the log line.
    if( !texture.isEmpty() )
    {
        std::string readFailure;
        {
            std::lock_guard lock( texture.image->texturesMutex );
            readFailure = texture.image->readFailure;
        }
        if( !readFailure.empty() )
            reportFailedRead( { texture.id }, readFailure );
    }
}

void DemandTextureLoaderImpl::buildLayout( ImageRecord& image, TextureInfo info )
{
    info.numMipLevels = std::min( info.numMipLevels, maxMipLevels );

    const uint32_t bytesPerTexel     = getBytesPerChannel( info.format ) * info.numChannels;
    const uint2    tileShape         = tileShapeForPageBytes( pageSystem_.pageBytes(), bytesPerTexel );
    uint32_t       mipTailFirstLevel = computeMipTailFirstLevel( info, bytesPerTexel, pageSystem_.pageBytes() );

    // Only the tiled levels have a word in DeviceTextureInfo::mips; the tail holds any number of levels. An image
    // with more tiled levels than words keeps the finest ones and loses its tail.
    if( mipTailFirstLevel > MAX_TILED_MIP_LEVELS )
        info.numMipLevels = mipTailFirstLevel = MAX_TILED_MIP_LEVELS;

    DeviceTextureInfo layout{};
    layout.setTexel( info.format, info.numChannels, bytesPerTexel );
    layout.setLayout( powerOfTwoExponent( tileShape.x ), powerOfTwoExponent( tileShape.y ), info.numMipLevels, mipTailFirstLevel );
    layout.width  = info.width;
    layout.height = info.height;

    const uint32_t firstLevel = options_.vmm.enableCascades ? std::min( mipTailFirstLevel, layout.mipCount() - 1 ) : 0;
    assignLevelPages( image, layout, firstLevel, layout.mipCount() );

    // The image has its layout only now: a step above that throws leaves it with none, and the next request for a
    // record of the image builds the layout again.
    layout.setLoaded( true );
    image.layout = layout;
}

DeviceTextureInfo DemandTextureLoaderImpl::buildRecord( const DemandTextureImpl& texture ) const
{
    DeviceTextureInfo info{};
    if( !texture.isEmpty() && texture.image->layout.isLoaded() )
    {
        // The fields of the image, and then the fields of this texture.
        info = texture.image->layout;
        info.setAddressMode( 0, texture.descriptor.addressMode[0] );
        info.setAddressMode( 1, texture.descriptor.addressMode[1] );
        info.setFilterMode( texture.descriptor.filterMode );
        info.setMipmapFilterMode( texture.descriptor.mipmapFilterMode );
        info.setNormalizedCoords( texture.descriptor.normalizedCoords );
        // createTexture() refused a value outside 1 to 16. The record holds the value in 5 bits.
        info.setMaxAnisotropy( texture.descriptor.maxAnisotropy );
        // The sampler decodes 8-bit unsigned channels only.
        info.setSRGB( texture.descriptor.sRGB && info.format() == HIP_AD_FORMAT_UNSIGNED_INT8 );
    }
    else
        info.setEmpty( true );
    info.setLoaded( true );

    // The grid fields are set at creation, before any request for the texture can arrive.
    setUdimFields( info, texture.udim );
    return info;
}

void DemandTextureLoaderImpl::queueRecord( hipStream_t stream, DemandTextureImpl& texture, HostSpan<DeviceTextureInfo> buffer )
{
    texture.info = buildRecord( texture );
    *buffer.ptr  = texture.info;
    // The place where a test makes the copy fail. The copy is then not queued, and the device keeps the record
    // of before.
    hipCalls_.faultPoint( internal::HipOperation::VmmRecordUpload );
    memcpyHtoD( deviceContext_.textureInfos.subspan( texture.id, 1 ), buffer, stream );
}

void DemandTextureLoaderImpl::assignLevelPages( ImageRecord& image, DeviceTextureInfo& layout, uint32_t firstLevel, uint32_t endLevel )
{
    assert( firstLevel < endLevel && endLevel <= layout.mipCount() );

    const uint32_t tailFirstLevel = layout.mipTailFirstLevel();
    const uint32_t tiledEndLevel  = std::min( endLevel, tailFirstLevel );
    const bool     withTail       = endLevel > tailFirstLevel;

    uint32_t pageCount = withTail ? 1 : 0;
    for( uint32_t level = firstLevel; level < tiledEndLevel; ++level )
        pageCount += layout.getMipLevel( level ).pageCount();

    // TODO_BS: how to handle it?
    PageTable::Range& pages = pageTable_.textureTiles;
    if( pageCount > pages.startPage + pages.pageCount - pages.nextAvailablePage )
        throw std::runtime_error( "Maximum demand virtual page count exceeded" );

    // The room for the ranges first: no step after it throws, so the levels get their pages all or none.
    const size_t rangeCount = ( firstLevel < tiledEndLevel ? tiledEndLevel - firstLevel : 0 ) + ( withTail ? 1 : 0 );
    reserveMore( pageRanges_, rangeCount );

    uint32_t page = pages.nextAvailablePage;
    for( uint32_t level = firstLevel; level < tiledEndLevel; ++level )
    {
        layout.mips[level] = page;
        pageRanges_.push_back( { page, level, &image } );
        page += layout.getMipLevel( level ).pageCount();
    }
    if( withTail )
    {
        layout.mipTailPage = page;
        pageRanges_.push_back( { page, tailFirstLevel, &image } );
        page++;
    }
    pages.nextAvailablePage = page;
    layout.cascadeLevel     = firstLevel;

    // The sampler addresses texels with 32-bit offsets from a level's first page unless a level is larger than that.
    // The finest level has the most pages.
    if( firstLevel < tiledEndLevel
        && static_cast<uint64_t>( layout.getMipLevel( firstLevel ).pageCount() ) * pageSystem_.pageBytes() > ( uint64_t( 1 ) << 32 ) )
        layout.setWideOffsets( true );
}

void DemandTextureLoaderImpl::processCascade( hipStream_t stream, const Resource::Cascade& cascade )
{
    throwIfAborted();
    DemandTextureImpl& texture = getTexture( cascade.textureId );

    auto upload = uploadPool_.acquire<DeviceTextureInfo>( 1, stream );

    std::lock_guard lock( metadataMutex_ );
    assert( texture.info.isLoaded() );

    // A lookup sends a cascade request only through a record that is loaded and has levels. A texture with no
    // image and a texture with no record have none: such a request has nothing to do.
    if( texture.isEmpty() || !texture.image->layout.isLoaded() || !texture.info.isLoaded() )
    {
        upload.retire();
        return;
    }
    ImageRecord& image = *texture.image;

    // The cascade level is one value of the image. The requests of one pass are processed in any order: a coarser
    // one, or one of another texture of the image, may find the image extended already. The levels get their
    // pages one time.
    std::vector<DemandTextureImpl*> textures;
    if( cascade.level < image.layout.cascadeLevel )
    {
        // The textures of the image, before the layout changes: a texture that is registered now has no record yet.
        {
            std::lock_guard texturesLock( image.texturesMutex );
            textures = image.textures;
        }
        assignLevelPages( image, image.layout, cascade.level, image.layout.cascadeLevel );
    }

    // The record of the texture of the request goes to the device in each case, also when the image has the level
    // already, and it is the first copy. The lookup of that texture found the level missing in its device record,
    // and the device record can be older than the layout: a copy of it failed in an extension, here or in the
    // request of another texture of the image. Without this copy such a texture would never get the level: its
    // cascade resource becomes resident, and the device then sends no request for it any more.
    queueRecord( stream, texture, upload.span() );

    // After an extension, the new levels go into the record of each other texture of the image that has a record,
    // in the order of their registration. Each record is built from the layout and from the descriptor of its own
    // texture: no field of one texture goes into the record of another. A texture with no record yet gets its
    // record later, from the layout. A copy that fails here leaves the records after it as they were: each of
    // these textures sends its own cascade request when it samples the level, and that request does the copy.
    for( DemandTextureImpl* other : textures )
    {
        if( other == &texture || !other->info.isLoaded() )
            continue;
        auto otherUpload = uploadPool_.acquire<DeviceTextureInfo>( 1, stream );
        queueRecord( stream, *other, otherUpload.span() );
        otherUpload.retire();
    }
    upload.retire();
}

// Logs a read of an image that failed, one time for each of these textures until the loader is destroyed.
void DemandTextureLoaderImpl::reportFailedRead( const std::vector<uint32_t>& textureIds, const std::string& text )
{
    for( const uint32_t textureId : textureIds )
    {
        bool first = false;
        {
            std::lock_guard lock( stats_.mutex );
            first = stats_.reportedTextures.insert( textureId ).second;
        }
        if( first )
            logMessage( LogLevel::Warn, "vmm loader: texture %u: %s", textureId, text.c_str() );
    }
}

template <class Read>
bool DemandTextureLoaderImpl::readOrReport( ImageRecord& image, const char* what, Read&& read )
{
    std::string error;
    try
    {
        if( read() )
            return true;
    }
    catch( const std::exception& e )
    {
        error = e.what();
    }
    catch( ... )
    {
        error = "an exception that is no std::exception";
    }

    {
        std::lock_guard lock( stats_.mutex );
        stats_.failedReads++;
    }

    // The read is one, and it counts one time. Each texture of the image reads the zeros, so the log has the
    // failure for each of them: the textures that are in the list of the image now. The image keeps the text of
    // its first read that failed, for a texture that comes into the list later: processTextureInfo() logs its
    // line. The text and the copy of the list are one step under the lock, so no texture is without its line.
    // No lock of the image is held at a log line.
    const std::string text =
        std::string( "a " ) + what + " could not be read and reads as zero" + ( error.empty() ? "" : ": " ) + error;
    std::vector<uint32_t> textureIds;
    {
        std::lock_guard lock( image.texturesMutex );
        if( image.readFailure.empty() )
            image.readFailure = text;
        textureIds.reserve( image.textures.size() );
        for( const DemandTextureImpl* texture : image.textures )
            textureIds.push_back( texture->id );
    }
    reportFailedRead( textureIds, text );
    return false;
}

// Returns whether the tile got a physical page of its own; false when it joined a shared white or black page.
bool DemandTextureLoaderImpl::processTile( hipStream_t stream, const Resource::Tile& t )
{
    throwIfAborted();
    ImageRecord&            image = *t.image;
    const DeviceTextureInfo info  = imageLayout( image );

    Tile tile{};
    tile.x      = t.tileX;
    tile.y      = t.tileY;
    tile.width  = info.tileWidth();
    tile.height = info.tileHeight();
    // A tile of a texel that is not a power of two in size (rgb8, rgb16, rgb32f) leaves the end of its page unused.
    const size_t tileBytes = static_cast<size_t>( tile.width ) * tile.height * info.bytesPerTexel();
    assert( tileBytes <= pageSystem_.pageBytes() );

    auto                   pageBuffer = uploadPool_.acquire<uint8_t>( pageSystem_.pageBytes(), stream );
    const HostSpan<uint8_t> tileSpan   = pageBuffer.span().subspan( 0, tileBytes );
    const bool              read       = readOrReport( image, "tile", [&] {
        return image.source->readTile( reinterpret_cast<char*>( tileSpan.ptr ), t.mipLevel, tile, stream );
    } );
    if( !read )
        std::memset( tileSpan.ptr, 0, tileBytes );
    // The read can take long. The mapping and the copy that follow are HIP calls.
    throwIfAborted();

    // A tile on the right or bottom edge of its level is cut by it.
    const uint32_t visibleTileWidth  = std::min( tile.width, info.levelWidth( t.mipLevel ) - t.tileX * tile.width );
    const uint32_t visibleTileHeight = std::min( tile.height, info.levelHeight( t.mipLevel ) - t.tileY * tile.height );
    const bool     insideLevel   = visibleTileWidth == tile.width && visibleTileHeight == tile.height;

    std::string key;
    if( options_.vmm.coalesceWhiteBlackTiles
        && whiteBlackTileKey( tileSpan.ptr, tile.width, visibleTileWidth, visibleTileHeight, info.format(), info.numChannels(), key ) )
    {
        std::lock_guard lock( whiteBlack_.mutex );
        const auto      shared = whiteBlack_.pages.find( key );
        if( shared != whiteBlack_.pages.end() )
        {
            pageSystem_.mapAlias( t.pageId, shared->second );
            pageBuffer.retire();
            return false;
        }

        // Only a tile inside its level starts a shared page: the page is read whole by the tiles that join it later.
        // An edge tile that finds none gets a page of its own.
        if( insideLevel )
        {
            const uint32_t physicalPageId = pageSystem_.map( t.pageId );
            pageSystem_.retain( physicalPageId );
            throwIfAborted();
            memcpyHtoD( pageSystem_.page( t.pageId ).subspan( 0, tileBytes ), tileSpan, stream );
            addTransferredBytes( tileBytes );
            whiteBlack_.pages.emplace( std::move( key ), physicalPageId );
            pageBuffer.retire();
            return true;
        }
    }

    pageSystem_.map( t.pageId );
    throwIfAborted();
    memcpyHtoD( pageSystem_.page( t.pageId ).subspan( 0, tileBytes ), tileSpan, stream );
    addTransferredBytes( tileBytes );
    // The end of the normal path. A retirement that fails is a failure of this request: the tile stays not
    // resident, with its page mapped, and the next request for it uses that page.
    pageBuffer.retire();
    return true;
}

void DemandTextureLoaderImpl::processMipTail( hipStream_t stream, ImageRecord& image, uint32_t pageId )
{
    throwIfAborted();
    const DeviceTextureInfo info = imageLayout( image );
    assert( info.mipTailFirstLevel() < info.mipCount() );

    assert( info.mipTailLevelOffset( info.mipCount() ) <= pageSystem_.pageBytes() );
    assert( info.mipCount() <= maxMipLevels );
    std::array<uint2, maxMipLevels> levelDims{};
    for( uint32_t level = info.mipTailFirstLevel(); level < info.mipCount(); ++level )
        levelDims[level] = make_uint2( info.levelWidth( level ), info.levelHeight( level ) );

    auto pageBuffer = uploadPool_.acquire<uint8_t>( pageSystem_.pageBytes(), stream );
    std::memset( pageBuffer.span().ptr, 0, pageBuffer.span().sizeInBytes() );
    const bool read = readOrReport( image, "mip tail", [&] {
        return image.source->readMipTail( reinterpret_cast<char*>( pageBuffer.span().ptr ), info.mipTailFirstLevel(),
                                          info.mipCount(), levelDims.data(), stream );
    } );
    if( !read )
        std::memset( pageBuffer.span().ptr, 0, pageBuffer.span().sizeInBytes() );
    throwIfAborted();

    pageSystem_.map( pageId );
    throwIfAborted();
    memcpyHtoD( pageSystem_.page( pageId ), pageBuffer.span(), stream );
    addTransferredBytes( pageBuffer.span().sizeInBytes() );
    pageBuffer.retire();
}

Statistics DemandTextureLoaderImpl::getStatistics() const
{
    std::lock_guard lock( mutex_ );

    Statistics stats{};
    {
        std::lock_guard statsLock( stats_.mutex );
        stats.bytesTransferredToDevice = stats_.bytesTransferredToDevice;
        stats.numDeniedRequests        = stats_.deniedRequests;
        stats.numFailedReads           = stats_.failedReads;
        stats.numFailedRequests        = stats_.failedRequests;
        stats.numUnloadedPages         = stats_.unloadedPages;
        stats.budgetExhausted          = stats_.budgetExhausted;
        stats.peakResidentTileBytes    = static_cast<size_t>( stats_.peakPagesInUse ) * pageSystem_.pageBytes();
    }
    stats.residentTileBytes = static_cast<size_t>( pageSystem_.pagesInUse() ) * pageSystem_.pageBytes();
    stats.numEvictions      = pageSystem_.unmappedPageCount();
    stats.deviceMemoryUsed = static_cast<size_t>( pageSystem_.physicalPageCount() ) * pageSystem_.pageBytes()
                             + deviceContext_.residenceBits.sizeInBytes() + deviceContext_.textureInfos.sizeInBytes()
                             + deviceContext_.referenceBits.sizeInBytes() + deviceContext_.requestedResources.sizeInBytes()
                             + deviceContext_.evictionCandidates.sizeInBytes() + deviceContext_.processedResources.sizeInBytes()
                             + deviceContext_.lru.sizeInBytes() + deviceContext_.counters.sizeInBytes();

    for( const auto& texture : textures_ )
    {
        if( texture->isEmpty() )
            continue;
        stats.numTextures++;
        // The open is one for the image. Each texture of an image that did not open counts.
        stats.numFailedOpens += texture->image->openState.load() == ImageRecord::OpenState::Failed ? 1 : 0;
    }
    // The image sources: each one has one record, so each one counts one time, also with two textures.
    for( const auto& [source, image] : images_ )
    {
        stats.numTilesRead += source->getNumTilesRead();
        stats.numBytesRead += source->getNumBytesRead();
        stats.readTime += source->getTotalReadTime();
        // The loader does not read the info of an image that did not open.
        if( image->openState.load() != ImageRecord::OpenState::Failed )
            stats.virtualTextureBytes += getTextureSizeInBytes( source->getInfo() );
    }
    stats.numImageSources = images_.size();
    // The fields of the hardware backend stay 0 and false.
    return stats;
}

uint32_t DemandTextureLoaderImpl::whiteBlackTileCount() const
{
    std::lock_guard lock( whiteBlack_.mutex );
    return static_cast<uint32_t>( whiteBlack_.pages.size() );
}

void DemandTextureLoaderImpl::unloadTexture( uint32_t textureId )
{
    if( aborted_.load() )
        return;

    std::lock_guard lock( mutex_ );

    if( textureId >= textures_.size() )
    {
        if( !unload_.unknownIdReported )
            logMessage( LogLevel::Error, "vmm loader: unloadTexture(): no texture has the id %u", textureId );
        unload_.unknownIdReported = true;
        return;
    }
    unload_.textures.push_back( textureId );
}

void DemandTextureLoaderImpl::unloadAll()
{
    if( aborted_.load() )
        return;

    std::lock_guard lock( mutex_ );

    unload_.textures.resize( textures_.size() );
    for( uint32_t textureId = 0; textureId < unload_.textures.size(); ++textureId )
        unload_.textures[textureId] = textureId;
}

uint32_t DemandTextureLoaderImpl::pendingUnloadCount() const
{
    std::lock_guard lock( mutex_ );
    return static_cast<uint32_t>( unload_.textures.size() );
}

// Unloads the textures of unloadTexture() and unloadAll(): their tiles and mip tails that are resident stop being
// so on the device and on the host and are unmapped. The records of the textures stay. launchPrepare() calls this
// with mutex_ held.
void DemandTextureLoaderImpl::unloadPendingTextures( hipStream_t stream )
{
    if( unload_.textures.empty() )
        return;

    // The workers of a pass map pages and queue copies to them, and its stream callback unmaps evicted pages.
    if( passesInWork() > 0 )
    {
        logMessage( LogLevel::Warn, "vmm loader: a request pass is in work, so %zu texture unloads wait for the next launchPrepare()",
                    unload_.textures.size() );
        return;
    }

    // A level has pages when it has a page range: an image with no layout has none, and an image with cascades
    // has them for its coarser levels only.
    // The pages belong to the image, and no texture owns them. So the unload of a texture frees the pages of its
    // image, for each texture of that image.
    std::vector<uint32_t> pageIds;
    {
        // The marks of the images of the list. They go at the end of this block, also when a step throws.
        struct Marks
        {
            std::vector<ImageRecord*> images;
            ~Marks()
            {
                for( ImageRecord* image : images )
                    image->unloadMarked = false;
            }
        } marks;
        marks.images.reserve( unload_.textures.size() );
        for( const uint32_t textureId : unload_.textures )
        {
            // An empty cell of a UDIM grid has no image.
            ImageRecord* const image = textures_[textureId]->image;
            if( !image || image->unloadMarked )
                continue;
            image->unloadMarked = true;
            marks.images.push_back( image );
        }

        std::scoped_lock locks( metadataMutex_, bits_.mutex );
        for( const PageRange& range : pageRanges_ )
        {
            if( !range.image->unloadMarked )
                continue;
            const DeviceTextureInfo& info      = range.image->layout;
            const bool               isMipTail = range.level >= info.mipTailFirstLevel();
            const uint32_t           pageCount = isMipTail ? 1 : info.getMipLevel( range.level ).pageCount();
            for( uint32_t pageId = range.startPage; pageId < range.startPage + pageCount; ++pageId )
            {
                if( bits_.residence.test( resourceTable_.textureTiles.getResourceId( pageId ) ) )
                    pageIds.push_back( pageId );
            }
        }
    }

    if( !pageIds.empty() )
    {
        // The last pass may have left copies to these pages on the stream, and the kernel that marks them resident.
        HIP_CHECK( hipStreamSynchronize( stream ) );

        // The device's list takes maxRequests resources at a time.
        const size_t chunkSize = deviceContext_.processedResources.len;
        for( size_t first = 0; first < pageIds.size(); first += chunkSize )
        {
            uint32_t count  = static_cast<uint32_t>( std::min( chunkSize, pageIds.size() - first ) );
            auto     upload = uploadPool_.acquire<uint32_t>( chunkSize, stream );
            for( uint32_t i = 0; i < count; ++i )
                upload.span().ptr[i] = resourceTable_.textureTiles.getResourceId( pageIds[first + i] );

            const uint32_t resourcesPerThread = 2;
            const uint32_t blockSize          = 256;
            const uint32_t gridSize           = ceilDiv( count, resourcesPerThread * blockSize );
            void*          args[]             = { &deviceContext_, &count };
            memcpyHtoD( deviceContext_.processedResources, upload.span(), count, stream );
            HIP_CHECK( hipModuleLaunchKernel( kernels_.updateUnloadedResources, gridSize, 1, 1, blockSize, 1, 1, 0, stream, args, nullptr ) );
            // On the thread of the caller: a retirement that fails throws to the caller of launchPrepare().
            upload.retire();
        }
        // The pages go in this call, so the device must not see them resident when it returns.
        HIP_CHECK( hipStreamSynchronize( stream ) );
        if( aborted_.load() )
            return;

        {
            std::lock_guard bitsLock( bits_.mutex );
            for( const uint32_t pageId : pageIds )
                bits_.residence.set( resourceTable_.textureTiles.getResourceId( pageId ), false );
        }
        pageSystem_.unmapPages( pageIds );

        // The pages are room for preloadTextures(). The next pass computes the allowance again.
        if( budget_.limited )
        {
            const uint64_t inUse = pageSystem_.pagesInUseAfterEvictions();
            mapAllowance_.store( static_cast<int64_t>( budget_.pages > inUse ? budget_.pages - inUse : 0 ) );
        }

        std::lock_guard statsLock( stats_.mutex );
        stats_.unloadedPages += pageIds.size();
    }

    unload_.textures.clear();
}

Resource DemandTextureLoaderImpl::decodeResource( uint32_t resourceId ) const
{
    std::lock_guard lock( metadataMutex_ );

    if( resourceTable_.textureInfos.contains( resourceId ) )
        return Resource( resourceTable_.textureInfos.getLocalId( resourceId ) );

    if( resourceTable_.cascades.contains( resourceId ) )
    {
        const uint32_t cascadeId = resourceTable_.cascades.getLocalId( resourceId );
        return Resource( Resource::Cascade{ cascadeId / MAX_TILED_MIP_LEVELS, cascadeId % MAX_TILED_MIP_LEVELS } );
    }

    // Find the level owning the page: the last range starting at or before it.
    const uint32_t pageId = resourceTable_.textureTiles.getLocalId( resourceId );
    const auto     next   = std::upper_bound( pageRanges_.cbegin(), pageRanges_.cend(), pageId,
                                              []( uint32_t page, const PageRange& range ) { return page < range.startPage; } );
    if( next == pageRanges_.cbegin() )
        throw std::out_of_range( "Cannot decode resourceId " + std::to_string( resourceId )
                                 + ": it does not belong to any registered texture" );

    const PageRange&         range = *std::prev( next );
    ImageRecord&             image = *range.image;
    const DeviceTextureInfo& info  = image.layout;
    if( range.level >= info.mipTailFirstLevel() )
    {
        if( pageId == info.mipTailPage )
            return Resource( Resource::MipTail{ &image, pageId } );
    }
    else
    {
        const DeviceMipLevel mip         = info.getMipLevel( range.level );
        const uint32_t       pageInLevel = pageId - mip.startPage;
        if( pageInLevel < mip.pageCount() )
            return Resource( Resource::Tile{ &image, range.level, pageInLevel % mip.tilesX, pageInLevel / mip.tilesX, pageId } );
    }

    // we should never be here!
    throw std::out_of_range( "Cannot decode resourceId " + std::to_string( resourceId )
                             + ": it is outside the mip ranges of its image" );
}

void DemandTextureLoaderImpl::updateProcessedResources( hipStream_t stream )
{
    if( aborted_.load() )
        return;

    std::lock_guard lock( processed_.mutex );
    if( processed_.count == 0 )
        return;

    // A failure leaves the list as it is: the count goes to 0 only after each HIP call of the publication.
    hipCalls_.faultPoint( internal::HipOperation::VmmPublish );
    publishResources( stream, processed_.resources, processed_.count );
    processed_.count = 0;
}

// Marks loaded resources resident on the device. resourceIds is pinned memory that stays as it is until the stream
// has copied it.
void DemandTextureLoaderImpl::publishResources( hipStream_t stream, const HostSpan<uint32_t>& resourceIds, uint32_t count )
{
    const uint32_t resourcesPerThread = 2;
    const uint32_t blockSize          = 256;
    const uint32_t gridSize           = ceilDiv( count, resourcesPerThread * blockSize );
    void*          args[]             = { &deviceContext_, &count };

    memcpyHtoD( deviceContext_.processedResources, resourceIds, count, stream );
    HIP_CHECK( hipModuleLaunchKernel( kernels_.updateProcessedResources, gridSize, 1, 1, blockSize, 1, 1, 0, stream, args, nullptr ) );
}

}  // namespace hip_demand::vmm
