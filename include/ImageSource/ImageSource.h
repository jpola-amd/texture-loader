#pragma once

/// @file ImageSource.h
/// @brief The interface of an image with mip levels, for both backends of the loader.
/// @note This header requires HIP types. Include <hip/hip_runtime.h> before this header.

#include "TextureInfo.h"

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>

namespace hip_demand {

/// One tile of one mip level, for ImageSource::readTile().
/// x and y count tiles. They do not count texels. The first texel of the tile is the texel
/// ( x * width, y * height ) of the level. The tile has width * height texels.
struct Tile
{
    unsigned int x;
    unsigned int y;
    unsigned int width;
    unsigned int height;
};

/// The interface of an image with mip levels. A client gives a source to DemandTextureLoader::createTexture(), and
/// the loader reads the image through it. The loader keeps the source until the loader is destroyed.
///
/// The read functions.
/// A source implements readMipLevel() for the hardware backend, and readTile() for the VMM backend.
/// A source for both implements both.
///  - The hardware backend calls readMipLevel(). It calls no other read function.
///  - The VMM backend calls readTile() and readMipTail(). It calls readMipLevel() only through the default of
///    readMipTail(). So a source for the VMM backend with no readMipLevel() needs a readMipTail() of its own.
///  - No backend calls close(), readBaseColor() or getHash().
/// createTexture() cannot see which read functions a source has. A source that returns false from the read
/// function of the backend is registered, and its read fails later: see "A read that fails".
/// TiledImageSource gives tiles to a source that has readMipLevel() only. MipMapImageSource gives a mip chain to a
/// source with one level. The client applies them. The loader does not.
///
/// The mip levels. Level 0 is the image. Level n has max( 1, width >> n ) by max( 1, height >> n ) texels. A
/// texture has the levels of its source: no backend builds a level.
///
/// A read that fails. A read fails when a read function returns false, or when it throws an exception of each
/// type, also std::bad_alloc. The request pass does not stop, and processRequests() does not throw for it. What
/// failed is resident and reads as zero. The loader logs the failure one time for each texture and counts it in
/// Statistics::numFailedReads.
///  - Hardware backend: the whole texture reads as zero, also when one level alone failed. In a load, each call
///    of the source is a part of the read: open(), isOpen(), getInfo() and readMipLevel(). Each of these is a
///    read that fails: an exception of one of them, a source that is not open after open(), and an info that is
///    not valid.
///  - VMM backend: the tile or the mip tail that failed reads as zero. Each other tile has its texels.
/// unloadTexture() frees what reads as zero, and a later request reads the image again.
///
/// Threads. Each function must be safe to call from more than one thread at the same time, also while another
/// function of the same object runs.
///  - Hardware backend. createTexture() calls open() and isOpen() on the thread of its caller. processRequests()
///    calls isOpen() and getInfo() on the thread of its caller. Then it loads. A pass that loads one texture loads
///    it on the thread of the caller. A pass that loads more gives each image to a thread of the pool of the
///    loader (Options::maxThreads). A load calls isOpen(), getInfo() and readMipLevel(), and open() for a source
///    that is not open. One thread at a time loads one pixel memory. A source that is not of
///    HIP_AD_FORMAT_UNSIGNED_INT8 has two: one for its ids with TextureDescriptor::sRGB, and one for its ids
///    without it. So two threads of the pool can call such a source at the same time.
///  - VMM backend. The worker threads of the loader (Options::maxThreads) call open(), isOpen(), readTile() and
///    readMipTail(). More than one worker reads tiles of one source at the same time. With
///    VmmOptions::preloadTextures, launchPrepare() calls open(), isOpen() and readMipTail() on the thread of its
///    caller. getStatistics() calls getInfo() and the three counters on the thread of its caller, also while a
///    worker reads.
///  - A source that two loaders have gets the calls of both.
///
/// After DemandTextureLoader::abort(). abort() waits for no thread. A call of a source that is in work goes on,
/// and it can return after abort() returned. A load of the hardware backend that is in work then still makes each
/// call of the source that it has left. A worker of the VMM backend examines the abort before each open and each
/// read, and starts none after it. After abort(), createTexture() of the hardware backend still opens a source
/// that the loader does not have. getStatistics() of the VMM backend still calls getInfo() and the three
/// counters. An aborted loader keeps each source until the process ends: the destructor of the source does not
/// run.
class ImageSource
{
  public:
    virtual ~ImageSource() = default;

    /// Opens the image, and writes its info to *info when info is not null. Throws when the image does not open.
    /// A call for a source that is open returns the info again: the loader calls open() also for a source that
    /// the client opened before. The loader gives a pointer that is not null, and it takes the info from *info.
    /// The loader serves an info with isValid set, a width and a height of 1 or more, and 1 to 4 channels. Its
    /// format is one that getBytesPerChannel() knows. The VMM backend also needs 1 mip level or more.
    /// Hardware backend: the first createTexture() with the source calls open(), on the thread of its caller. A
    /// later createTexture() with the same object makes no call of the source. createTexture() throws
    /// std::runtime_error when open() throws a std::exception, or when the source is not open after it. It throws
    /// std::invalid_argument for an info that the loader does not serve. std::bad_alloc, and an exception that is
    /// no std::exception, leave createTexture() as they are. A load calls open() again when the source is not
    /// open then, for example after close(): there, an open that fails is a read that fails.
    /// VMM backend: createTexture() makes no call of the source. The loader calls open() one time for the life
    /// of the loader: on a worker thread when a launch first samples a texture of the image, or in launchPrepare()
    /// with VmmOptions::preloadTextures. The image does not open in three cases: open() throws an exception of
    /// each type, the source is not open after it, or the loader does not serve the info. Each texture of the image
    /// is then empty until the loader is destroyed: a lookup returns zero and says "resident". The loader then
    /// makes no call of the source but that of the three counters in getStatistics(). See
    /// Statistics::numFailedOpens.
    virtual void open( TextureInfo* info ) = 0;

    /// Closes the image. No backend calls it.
    /// The loader can call the source after the client closed it. Hardware backend: a load opens a source that is
    /// not open. VMM backend: the loader does not open the image again, and it calls readTile() and readMipTail()
    /// also for a source that is closed.
    virtual void close() = 0;

    /// Returns whether the image is open. The function must not throw.
    /// Hardware backend: createTexture() calls it after open(), and processRequests() calls it for the memory
    /// estimate of the pass. Both calls are outside a handler: an exception leaves the function of the loader as
    /// it is. A load calls it too. VMM backend: the loader calls it one time, after open().
    virtual bool isOpen() const = 0;

    /// Returns the info of the image, as open() gave it. The function must not throw. The reference must be
    /// valid while the source lives, also before open() and while another thread is inside open().
    /// Hardware backend: createTexture() takes the info from open(), and not from this function. A load calls it
    /// for a source that is open, and takes the size, the format and the number of the mip levels from it.
    /// processRequests() calls it for the memory estimate of the pass, outside a handler. A source of
    /// HIP_AD_FORMAT_UNSIGNED_INT8 at its first createTexture() must keep that format: a load that gets another
    /// format is a read that fails.
    /// VMM backend: the loader takes the info from open(), and not from this function. getStatistics() calls it
    /// for each source whose open did not fail, also for a source that the loader did not open yet, outside a
    /// handler. An info with isValid set then counts in Statistics::virtualTextureBytes.
    virtual const TextureInfo& getInfo() const = 0;

    /// Reads one mip level into dest: expectedWidth * expectedHeight texels in rows, the first row first, with no
    /// padding. A texel has the channels and the format of getInfo(). dest has room for these texels.
    /// expectedWidth and expectedHeight are the size of the level as the caller computes it:
    /// max( 1, width >> mipLevel ) and max( 1, height >> mipLevel ).
    /// Returns true when dest has the level. The read is complete when the function returns: the loader uses
    /// dest at once.
    /// Hardware backend: this is the one read function that the backend calls. A load reads level 0 and then
    /// each other level of the texture, with one call for each. The loader gives no stream: stream is 0. When
    /// the pass loads one texture, the thread is that of the caller of processRequests(). When it loads more, the
    /// thread is one of the pool of the loader. The loader reads the image when a launch first requests the
    /// texture. It reads the image again after unloadTexture(), unloadAll(), an eviction, or a load that a HIP
    /// error ended.
    /// VMM backend: only the default of readMipTail() calls it, with the thread and the stream of that call.
    virtual bool readMipLevel( char*        dest,
                               unsigned int mipLevel,
                               unsigned int expectedWidth,
                               unsigned int expectedHeight,
                               hipStream_t  stream = 0 ) = 0;

    /// Reads one tile of a mip level into dest: tile.width * tile.height texels in rows, the first row first, with
    /// no padding. A row has tile.width texels, also for a tile that the level cuts. A texel has the channels and
    /// the format of the info of open(). dest has room for these texels.
    /// tile.x and tile.y count tiles. They do not count texels: the first texel of the tile is the texel
    /// ( tile.x * tile.width, tile.y * tile.height ) of the level.
    /// The texels outside the level. A tile at the right edge or at the last row of a level can go beyond the
    /// level. Its texels outside the level are no texels of the image. The loader copies them to the device with
    /// the tile, and no lookup reads them. So the source can write each value there, or none. The image sources
    /// of this library write zero.
    /// Returns true when dest has the tile. The read is complete when the function returns: the loader uses dest
    /// at once.
    /// Hardware backend: no call.
    /// VMM backend: the loader selects tile.width and tile.height. They are powers of two, and a tile is not
    /// more than one page of 65,536 bytes. They are not the tile size of a file. The loader asks for a tile that
    /// has one texel of the level or more, of a level before the mip tail: see readMipTail(). A worker thread of
    /// the loader makes the call, with the stream of the request pass: the stream that the client gave to
    /// processRequests(). More than one worker calls the function for one source at the same time, each for
    /// another tile. The loader reads a tile one time for all the ids of the source. It reads the tile again after
    /// unloadTexture(), unloadAll() or an eviction took it, and after a request for it that failed.
    virtual bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t stream ) = 0;

    /// Reads the mip tail into dest: the levels from mipTailFirstLevel to numMipLevels - 1, one after the other
    /// with no padding, the largest level first. Each level is as readMipLevel() writes it. mipLevelDims[level] has
    /// the width and the height of a level of the mip tail. The entries before mipTailFirstLevel are not set.
    /// Returns true when dest has each level.
    /// The function is optional. The default reads the levels one after the other with readMipLevel(), with the
    /// stream of the call. It returns false at the first level that fails. It is correct for each source that
    /// has readMipLevel(). A source can override it, for example to read the levels with one access of its file.
    /// Hardware backend: no call.
    /// VMM backend: the mip tail is the last levels of the image. It starts at the first level that fits into one
    /// page of 65,536 bytes together with each smaller level. dest is that page, and the loader set it to zero.
    /// The loader reads the levels before the mip tail with readTile(), and the mip tail with this function. An
    /// image can have no mip tail, for example when its last level does not fit into a page: the loader then makes
    /// no call of this function. A worker thread of the loader makes the call, with the stream of the request
    /// pass. With VmmOptions::preloadTextures, launchPrepare() makes the call for a new texture, on the thread and
    /// with the stream of its caller. The loader reads the mip tail one time for all the ids of the source, and
    /// again in the cases of readTile(). A mip tail whose read fails reads as zero in each of its levels.
    virtual bool readMipTail( char*        dest,
                              unsigned int mipTailFirstLevel,
                              unsigned int numMipLevels,
                              const uint2* mipLevelDims,
                              hipStream_t  stream );

    /// Reads the color of the mip level of 1 x 1 texels as float4. Returns true when dest has it.
    /// No backend calls it.
    virtual bool readBaseColor( float4& dest ) = 0;

    /// Returns the number of tiles read, counting a whole level as one. Zero when not tracked.
    /// VMM backend: getStatistics() adds the number of each source to Statistics::numTilesRead, on the thread of
    /// its caller and outside a handler, also while a worker reads. The function must not throw.
    /// Hardware backend: no call.
    virtual unsigned long long getNumTilesRead() const { return 0; }

    /// Returns the number of bytes read from disk.
    /// VMM backend: as getNumTilesRead(), for Statistics::numBytesRead. Hardware backend: no call.
    virtual unsigned long long getNumBytesRead() const = 0;

    /// Returns the time in seconds spent reading image data.
    /// VMM backend: as getNumTilesRead(), for Statistics::readTime. Hardware backend: no call.
    virtual double getTotalReadTime() const = 0;

    /// Returns a number that names the content of the image, or 0 for no number.
    /// The loader does not call this function, and it does not compare two image
    /// sources by it: see DemandTextureLoader::createTexture(). The default returns 0.
    virtual unsigned long long getHash( hipStream_t stream = 0 ) const
    {
        (void)stream;
        return 0;
    }
};

inline bool ImageSource::readMipTail( char* dest, unsigned int mipTailFirstLevel, unsigned int numMipLevels, const uint2* mipLevelDims, hipStream_t stream )
{
    const TextureInfo& info          = getInfo();
    const size_t       bytesPerPixel = static_cast<size_t>( getBytesPerChannel( info.format ) ) * info.numChannels;
    size_t             offset        = 0;
    for( unsigned int level = mipTailFirstLevel; level < numMipLevels; ++level )
    {
        const uint2 dims = mipLevelDims[level];
        if( !readMipLevel( dest + offset, level, dims.x, dims.y, stream ) )
            return false;
        offset += static_cast<size_t>( dims.x ) * dims.y * bytesPerPixel;
    }
    return true;
}

/// The number of mip levels of the full chain of an image of this size, down to the level of 1 x 1 texels.
inline unsigned int calculateNumMipLevels( unsigned int width, unsigned int height )
{
    unsigned int dim = ( width > height ) ? width : height;
    return 1 + static_cast<unsigned int>( std::log2f( static_cast<float>( dim ) ) );
}

/// Makes an image source for a file: an OIIOReader. It does not open the file.
/// The library has this function only in a build with USE_OIIO. No backend calls it for a source of the client.
std::unique_ptr<ImageSource> createImageSource( const std::string& filename );

}  // namespace hip_demand
