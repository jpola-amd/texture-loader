# The image source

## What it is

The loader reads each image through one interface: `hip_demand::ImageSource`, in
[ImageSource.h](../include/ImageSource/ImageSource.h). A client gives an image source to
`DemandTextureLoader::createTexture()`, and the loader reads the pixels when a launch requests the
texture. Both backends of the loader take the same object: the hardware backend
(`Backend::HardwareTextures`) and the VMM backend (`Backend::Vmm`).

The comments of `ImageSource.h` are the contract. This document is an overview. If the two differ,
the header is correct.

```
client code
    |  createTexture( source, descriptor )
    v
DemandTextureLoader
    |  hardware backend: readMipLevel()
    |  VMM backend:      readTile(), readMipTail()
    v
ImageSource   <-- a class of the client, OIIOReader, or an adapter around one of them
```

## The interface

```cpp
namespace hip_demand {

struct Tile
{
    unsigned int x;       // x and y count tiles. They do not count texels.
    unsigned int y;
    unsigned int width;   // The size of a tile, in texels.
    unsigned int height;
};

class ImageSource
{
  public:
    virtual ~ImageSource() = default;

    // The image and its info.
    virtual void               open( TextureInfo* info ) = 0;
    virtual void               close()                   = 0;
    virtual bool               isOpen() const            = 0;
    virtual const TextureInfo& getInfo() const           = 0;

    // The reads.
    virtual bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int expectedWidth,
                               unsigned int expectedHeight, hipStream_t stream = 0 ) = 0;
    virtual bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t stream ) = 0;
    virtual bool readMipTail( char* dest, unsigned int mipTailFirstLevel, unsigned int numMipLevels,
                              const uint2* mipLevelDims, hipStream_t stream );  // Optional: it has a default.
    virtual bool readBaseColor( float4& dest ) = 0;

    // The counters.
    virtual unsigned long long getNumTilesRead() const { return 0; }
    virtual unsigned long long getNumBytesRead() const  = 0;
    virtual double             getTotalReadTime() const = 0;

    // The loader does not call it. The default returns 0.
    virtual unsigned long long getHash( hipStream_t stream = 0 ) const;
};

unsigned int                 calculateNumMipLevels( unsigned int width, unsigned int height );
std::unique_ptr<ImageSource> createImageSource( const std::string& filename );  // Only with USE_OIIO.

}  // namespace hip_demand
```

The interface uses HIP types: `hipStream_t`, `float4`, `uint2` and `hipArray_Format`. Include
`<hip/hip_runtime.h>` before the header.

## Which backend calls which function

| Function | Hardware backend | VMM backend |
|---|---|---|
| `open()` | The first `createTexture()` with the source, on the thread of its caller. A load, for a source that is not open | One time for the life of the loader: a worker thread when a launch first samples a texture of the image, or `launchPrepare()` with `VmmOptions::preloadTextures` |
| `isOpen()` | `createTexture()`, after `open()`. `processRequests()`, for the memory estimate of the pass. A load | One time, after `open()` |
| `getInfo()` | `processRequests()`, for the memory estimate of the pass. A load | `getStatistics()` |
| `readMipLevel()` | A load: one call for each mip level, with no stream | Only through the default of `readMipTail()` |
| `readTile()` | No call | A worker thread, with the stream of the request pass |
| `readMipTail()` | No call | A worker thread, with the stream of the request pass. With `VmmOptions::preloadTextures` also `launchPrepare()`, on the thread and with the stream of its caller |
| `getNumTilesRead()`, `getNumBytesRead()`, `getTotalReadTime()` | No call | `getStatistics()`, on the thread of its caller |
| `close()`, `readBaseColor()`, `getHash()` | No call | No call |

A load of the hardware backend runs on the thread of the caller of `processRequests()` when the
pass loads one texture. When the pass loads more, each image loads on a thread of the pool of the
loader. `Options::maxThreads` sets the number of the pool threads and of the VMM worker threads.

## The rules for a source

### The read functions

A source implements `readMipLevel()` for the hardware backend, and `readTile()` for the VMM
backend. A source for both implements both.

- `readMipTail()` is optional. Its default reads the levels of the mip tail one after the other
  with `readMipLevel()`. The default is correct for each source that has `readMipLevel()`.
- A source for the VMM backend with no `readMipLevel()` needs a `readMipTail()` of its own.
- `createTexture()` cannot see which read functions a source has. A source that returns false
  from the read function of the backend is registered, and its read fails later.

### The info and the mip levels

`open()` gives the info of the image, a `TextureInfo` (see below). The loader serves an info with
these values:

- `isValid` is true.
- The width and the height are 1 or more.
- The image has 1 to 4 channels.
- The format is one that `getBytesPerChannel()` knows.
- VMM backend: the image has 1 mip level or more.

Level 0 is the image. Level n has `max( 1, width >> n )` by `max( 1, height >> n )` texels. A
texture has the mip levels of its source. No backend builds a level. For an image with one level
and a full chain, put the source into a `MipMapImageSource`.

### `open()` and an image that does not open

- `open()` throws when the image does not open.
- A call for a source that is open gives the info again. The loader calls `open()` also for a
  source that the client opened before.
- Hardware backend: `createTexture()` opens the image. It throws `std::runtime_error` when the
  image does not open, and `std::invalid_argument` for an info that the loader does not serve.
  The call then registers nothing. A later `createTexture()` with the same object makes no call
  of the source.
- VMM backend: `createTexture()` makes no call of the source. The loader opens the image later,
  one time. If the image does not open, each texture of the image is empty until the loader is
  destroyed: a lookup returns zero and says "resident". `Statistics::numFailedOpens` counts these
  textures.

### `readMipLevel()`

The function writes `expectedWidth * expectedHeight` texels into `dest`, in rows, the first row
first, with no padding. A texel has the channels and the format of the info.

### `readTile()` and a tile

The function writes `tile.width * tile.height` texels into `dest`, in rows, the first row first,
with no padding.

- `tile.x` and `tile.y` count tiles. They do not count texels. The first texel of the tile is the
  texel `( tile.x * tile.width, tile.y * tile.height )` of the level.
- The VMM backend selects `tile.width` and `tile.height`. They are powers of two, and one tile is
  not more than one page of 65,536 bytes. They are not the tile size of a file.
- A tile at the right edge or at the last row of a level can go beyond the level. The texels of
  the tile that are outside the level are no texels of the image, and no lookup reads them. The
  source can write each value there. The image sources of this library write zero.

### `readMipTail()` and the mip tail

The mip tail is the last mip levels of an image: all the levels that fit together into one page of
65,536 bytes. The VMM backend reads the levels before the mip tail with `readTile()`, and the mip
tail with one call of `readMipTail()`.

The function writes the levels from `mipTailFirstLevel` to `numMipLevels - 1` into `dest`, one
after the other with no padding, the largest level first. `mipLevelDims[level]` has the width and
the height of each of these levels.

### A read that fails

A read fails when a read function returns false, or when it throws an exception of each type.
The request pass does not stop, and `processRequests()` does not throw.

- What failed is resident and reads as zero. So no launch requests it again.
- Hardware backend: the whole texture reads as zero, also when one level alone failed.
- VMM backend: the tile or the mip tail that failed reads as zero.
- The loader logs the failure one time for each texture, and `Statistics::numFailedReads` counts
  it.
- `unloadTexture()` frees what reads as zero. A later request reads the image again.

### Threads

Each function of a source must be safe to call from more than one thread at the same time.

- The VMM backend reads different tiles of one source from more than one worker thread at the
  same time.
- `getStatistics()` calls the counters and `getInfo()` while a worker reads.
- `isOpen()`, `getInfo()` and the three counters must not throw: the loader calls them outside a
  handler.

### The life of a source

The loader keeps each source until the loader is destroyed. After `DemandTextureLoader::abort()`
the loader keeps each source until the process ends, and a read that is in work can return after
`abort()` returned. The code of a source must stay loaded for that time.

## `TextureInfo`

**File**: [TextureInfo.h](../include/ImageSource/TextureInfo.h)

```cpp
struct TextureInfo
{
    unsigned int    width        = 0;
    unsigned int    height       = 0;
    hipArray_Format format       = HIP_AD_FORMAT_UNSIGNED_INT8;  // The type of one channel.
    unsigned int    numChannels  = 0;
    unsigned int    numMipLevels = 0;
    bool            isValid      = false;
    bool            isTiled      = false;  // The source reads tiles itself, with no adapter.
};

unsigned int getBytesPerChannel( hipArray_Format format );  // 0 for a format that it does not know.
size_t       getTextureSizeInBytes( const TextureInfo& info );  // The bytes of each mip level.
```

`getBytesPerChannel()` knows the signed and the unsigned integer formats of 8, 16 and 32 bits,
`HIP_AD_FORMAT_HALF` and `HIP_AD_FORMAT_FLOAT`. No backend reads `isTiled`:
`createTiledImageSource()` reads it.

## The image sources of the library

### `OIIOReader`

**Files**: [OIIOReader.h](../include/ImageSource/OIIOReader.h), `src/ImageSource/OIIOReader.cpp`

`OIIOReader` reads an image file with OpenImageIO. The library has it only in a build with
`USE_OIIO=ON`. `createImageSource( filename )` makes one. The constructor does not open the file.

- It keeps the pixel format and the number of channels of the file.
- It gives the mip levels of the file. If a level of the file does not have the size
  `max( 1, size >> level )`, the source gives the levels before it only.
- It reads a tile of a tiled file directly from the file. The tile size of the file must divide
  the tile size of the loader. For another file `readTile()` throws, and that is a read that
  fails. For a file with no tiles it reads the rows of the tile.
- It counts the tiles, the bytes and the time of its reads.

A build with no OpenImageIO has no image source for a file. The client then writes a class of its
own: see the example below.

### The adapters

**Files**: [WrappedImageSource.h](../include/ImageSource/WrappedImageSource.h),
[TiledImageSource.h](../include/ImageSource/TiledImageSource.h),
[MipMapImageSource.h](../include/ImageSource/MipMapImageSource.h)

- `WrappedImageSource` gives each call to another image source. It is the base class of the
  adapters.
- `TiledImageSource` gives tiles to a source that has `readMipLevel()` only. At the first tile of
  a level it reads the whole level into host memory with `readMipLevel()`.
- `MipMapImageSource` gives a full mip chain to a source with one level. At the first read it
  reads level 0 into host memory and builds the other levels with a box filter.

`createTiledImageSource()` and `createMipMapImageSource()` make the adapters. Each one opens the
image if it is not open. Each one returns the image itself when the image has tiles, or mip
levels, already. The client applies the adapters. The loader does not.

An adapter is another object than the source inside it. For the loader, the same image source is
the same object: two `createTexture()` calls share one image only when they give the same object.

## Example: a source for both backends

This class makes its texels with a function, so it needs no file. It has `readMipLevel()` for the
hardware backend and `readTile()` for the VMM backend, and it takes the default `readMipTail()`.

```cpp
#include <hip/hip_runtime.h>

#include <DemandLoading/DemandTextureLoader.h>
#include <ImageSource/ImageSource.h>

#include <algorithm>
#include <atomic>
#include <memory>

// A checker pattern with 4 channels of 8 bits and a full mip chain.
class CheckerImage : public hip_demand::ImageSource
{
  public:
    CheckerImage( unsigned int width, unsigned int height )
    {
        info_.width        = width;
        info_.height       = height;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numChannels  = 4;
        info_.numMipLevels = hip_demand::calculateNumMipLevels( width, height );
        info_.isValid      = true;
        info_.isTiled      = true;
    }

    void open( hip_demand::TextureInfo* info ) override
    {
        open_ = true;
        if( info )
            *info = info_;
    }
    void                           close() override { open_ = false; }
    bool                           isOpen() const override { return open_; }
    const hip_demand::TextureInfo& getInfo() const override { return info_; }

    // The hardware backend: one whole level.
    bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int expectedWidth, unsigned int expectedHeight,
                       hipStream_t /*stream*/ = 0 ) override
    {
        if( mipLevel >= info_.numMipLevels || expectedWidth != levelWidth( mipLevel ) || expectedHeight != levelHeight( mipLevel ) )
            return false;
        for( unsigned int y = 0; y < expectedHeight; ++y )
            for( unsigned int x = 0; x < expectedWidth; ++x )
                dest = writeTexel( dest, mipLevel, x, y );
        bytesRead_ += 4ull * expectedWidth * expectedHeight;
        return true;
    }

    // The VMM backend: one tile. tile.x and tile.y count tiles.
    bool readTile( char* dest, unsigned int mipLevel, const hip_demand::Tile& tile, hipStream_t /*stream*/ ) override
    {
        if( mipLevel >= info_.numMipLevels )
            return false;
        for( unsigned int row = 0; row < tile.height; ++row )
        {
            for( unsigned int column = 0; column < tile.width; ++column )
            {
                const unsigned int x = tile.x * tile.width + column;
                const unsigned int y = tile.y * tile.height + row;
                // A texel outside the level gets zero. No lookup reads it.
                if( x < levelWidth( mipLevel ) && y < levelHeight( mipLevel ) )
                    dest = writeTexel( dest, mipLevel, x, y );
                else
                    dest = std::fill_n( dest, 4, char( 0 ) );
            }
        }
        ++tilesRead_;
        bytesRead_ += 4ull * tile.width * tile.height;
        return true;
    }

    // No readMipTail(): the default reads the levels of the mip tail with readMipLevel().

    bool               readBaseColor( float4& /*dest*/ ) override { return false; }
    unsigned long long getNumTilesRead() const override { return tilesRead_; }
    unsigned long long getNumBytesRead() const override { return bytesRead_; }
    double             getTotalReadTime() const override { return 0.0; }

  private:
    unsigned int levelWidth( unsigned int level ) const { return std::max( 1u, info_.width >> level ); }
    unsigned int levelHeight( unsigned int level ) const { return std::max( 1u, info_.height >> level ); }

    // Squares of 8 x 8 texels of level 0: white and dark gray.
    static char* writeTexel( char* dest, unsigned int level, unsigned int x, unsigned int y )
    {
        const bool white = ( ( ( x << level ) / 8 + ( y << level ) / 8 ) % 2 ) == 0;
        const char value = static_cast<char>( white ? 255 : 64 );
        dest[0] = dest[1] = dest[2] = value;
        dest[3] = static_cast<char>( 255 );
        return dest + 4;
    }

    hip_demand::TextureInfo         info_{};
    std::atomic<bool>               open_{ false };
    std::atomic<unsigned long long> tilesRead_{ 0 };
    std::atomic<unsigned long long> bytesRead_{ 0 };
};

uint32_t registerChecker( hip_demand::DemandTextureLoader& loader )
{
    // The same code for a loader of each backend.
    return loader.createTexture( std::make_shared<CheckerImage>( 1024, 1024 ), hip_demand::TextureDescriptor{} );
}
```

## Example: a source with whole levels only

`createMipMapImageSource()` and `createTiledImageSource()` make a source for both backends from a
source that has `readMipLevel()` only. Both functions open the image, and `open()` can throw.

```cpp
#include <ImageSource/MipMapImageSource.h>
#include <ImageSource/TiledImageSource.h>

std::shared_ptr<hip_demand::ImageSource> forBothBackends( std::shared_ptr<hip_demand::ImageSource> image )
{
    image = hip_demand::createMipMapImageSource( std::move( image ) );  // A full mip chain, if the image has one level.
    image = hip_demand::createTiledImageSource( std::move( image ) );   // Tiles, if the image has none.
    return image;
}
```

## Example: an image file

This example needs a library with `USE_OIIO=ON`.

```cpp
#include <ImageSource/OIIOReader.h>

uint32_t registerFile( hip_demand::DemandTextureLoader& loader, const std::string& filename )
{
    std::shared_ptr<hip_demand::ImageSource> image = hip_demand::createImageSource( filename );
    return loader.createTexture( forBothBackends( std::move( image ) ), hip_demand::TextureDescriptor{} );
}
```

## Example: a read with no loader

A client can call a source directly, for example in a test of the source.

```cpp
#include <cstdio>
#include <vector>

void printLevelZero( hip_demand::ImageSource& image )
{
    hip_demand::TextureInfo info;
    image.open( &info );  // Throws when the image does not open.

    const size_t texelBytes = static_cast<size_t>( hip_demand::getBytesPerChannel( info.format ) ) * info.numChannels;
    std::vector<char> level( static_cast<size_t>( info.width ) * info.height * texelBytes );
    if( image.readMipLevel( level.data(), 0, info.width, info.height ) )
        std::printf( "%u x %u texels, %llu bytes read in %.3f s\n", info.width, info.height, image.getNumBytesRead(),
                     image.getTotalReadTime() );
    image.close();
}
```

## Build with OpenImageIO

`USE_OIIO` is OFF by default. [BUILD.md](../BUILD.md) has the commands for a build with
OpenImageIO, for Windows and for Linux.
