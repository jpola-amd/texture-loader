// SPDX-License-Identifier: MIT
// Helpers of the examples that sample hardware textures through hip_demand::DemandTextureLoader.
#pragma once

// The headers of the loader need the HIP types. This include stays first.
#include <hip/hip_runtime.h>

#include <DemandLoading/DemandTextureLoader.h>
#include <ImageSource/ImageSource.h>
#include <ImageSource/MipMapImageSource.h>

#include "hip_check.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace examples {

/// An image source for the pixels that an example made in memory: 8 bits for each channel, 4 channels, one level.
/// The loader takes its images from image sources only. A client that has pixels in memory gives them in a class as
/// this one.
/// getHash() returns 0, so each object is an image of its own for the loader.
class MemoryImage : public hip_demand::ImageSource
{
  public:
    MemoryImage( std::vector<uint8_t> rgba, unsigned int width, unsigned int height )
        : pixels_( std::move( rgba ) )
    {
        if( width == 0 || height == 0 || pixels_.size() != static_cast<size_t>( width ) * height * 4 )
            throw std::invalid_argument( "MemoryImage: the pixels are not width * height * 4 bytes" );
        info_.width        = width;
        info_.height       = height;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numChannels  = 4;
        info_.numMipLevels = 1;
        info_.isValid      = true;
        info_.isTiled      = false;
    }

    void open( hip_demand::TextureInfo* info ) override
    {
        open_.store( true );
        if( info )
            *info = info_;
    }
    void                           close() override { open_.store( false ); }
    bool                           isOpen() const override { return open_.load(); }
    const hip_demand::TextureInfo& getInfo() const override { return info_; }

    bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int expectedWidth, unsigned int expectedHeight, hipStream_t /*stream*/ = 0 ) override
    {
        if( mipLevel != 0 || expectedWidth != info_.width || expectedHeight != info_.height )
            return false;
        std::memcpy( dest, pixels_.data(), pixels_.size() );
        bytesRead_.fetch_add( pixels_.size() );
        return true;
    }

    bool readTile( char* dest, unsigned int mipLevel, const hip_demand::Tile& tile, hipStream_t /*stream*/ ) override
    {
        // The sums are in 64 bits, so that a tile outside the image cannot pass with a sum that wrapped.
        if( mipLevel != 0 || static_cast<uint64_t>( tile.x ) + tile.width > info_.width
            || static_cast<uint64_t>( tile.y ) + tile.height > info_.height )
            return false;
        const size_t rowBytes = static_cast<size_t>( tile.width ) * 4;
        for( unsigned int row = 0; row < tile.height; ++row )
        {
            const size_t source = ( static_cast<size_t>( tile.y + row ) * info_.width + tile.x ) * 4;
            std::memcpy( dest + row * rowBytes, pixels_.data() + source, rowBytes );
        }
        bytesRead_.fetch_add( rowBytes * tile.height );
        return true;
    }

    /// This image has no level of 1 x 1.
    bool               readBaseColor( float4& /*dest*/ ) override { return false; }
    unsigned long long getNumBytesRead() const override { return bytesRead_.load(); }
    double             getTotalReadTime() const override { return 0.0; }

  private:
    std::vector<uint8_t>            pixels_;
    hip_demand::TextureInfo         info_{};
    std::atomic<bool>               open_{ false };
    std::atomic<unsigned long long> bytesRead_{ 0 };
};

/// The pixels of an example as an image with a full mip chain.
/// The loader builds no mip level: a texture has the levels of its image. hip_demand::MipMapImageSource builds the
/// levels of an image that has one level, in host memory, when the loader first reads the image.
inline std::shared_ptr<hip_demand::ImageSource> makeMipMappedImage( std::vector<uint8_t> rgba, unsigned int width, unsigned int height )
{
    return hip_demand::createMipMapImageSource( std::make_shared<MemoryImage>( std::move( rgba ), width, height ) );
}

/// The image of a file that an earlier run of the example wrote, with a full mip chain.
/// Only a build with OpenImageIO has an image source for a file: hip_demand::createImageSource(). In a build without
/// it, and for a file that is not there, the function returns no image. The example then makes the pixels again.
/// Throws when the file is there and does not open.
inline std::shared_ptr<hip_demand::ImageSource> openExistingImage( const std::string& filename )
{
#ifdef USE_OIIO
    if( std::filesystem::exists( filename ) )
        return hip_demand::createMipMapImageSource(
            std::shared_ptr<hip_demand::ImageSource>( hip_demand::createImageSource( filename ) ) );
#else
    (void)filename;
#endif
    return {};
}

/// The stream of the launches of an example. The destructor synchronizes the stream and then destroys it.
/// Declare the object after the loader. Its destructor then runs first, also when an exception leaves the scope: the
/// work that the loader queued on the stream ran before the destructor of the loader frees the memory of that work.
struct LaunchStream
{
    LaunchStream() { HIP_CHECK( hipStreamCreate( &stream ) ); }
    ~LaunchStream()
    {
        HIP_WARN( hipStreamSynchronize( stream ) );
        HIP_WARN( hipStreamDestroy( stream ) );
    }
    LaunchStream( const LaunchStream& )            = delete;
    LaunchStream& operator=( const LaunchStream& ) = delete;

    hipStream_t stream = nullptr;
};

/// Throws when the block that launchPrepare() filled does not hold the context of the hardware backend. The kernels
/// of these examples sample with DemandLoading/TextureSampling.h: a launch with another block must not start.
inline void requireHardwareBlock( const hip_demand::DeviceContextBlock& block )
{
    if( !hip_demand::matches( block, hip_demand::Backend::HardwareTextures ) )
        throw std::runtime_error( "the block of the loader does not hold the context of the hardware backend" );
}

}  // namespace examples
