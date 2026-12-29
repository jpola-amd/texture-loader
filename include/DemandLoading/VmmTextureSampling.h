#pragma once

#include "SrgbDecoding.h"
#include "VmmDeviceContext.h"
#include "VmmDeviceUtils.h"
#if defined( __HIPCC__ )
#include "CubicFilter.h"
#include "LinearMipFootprint.h"
#endif
#include <algorithm>
#include <cmath>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <limits>
#include <type_traits>


namespace hip_demand::vmm {

HIP_DEMAND_INLINE void recordRequest( const DeviceContext& context, uint32_t resourceId )
{
    const uint64_t activeLanes   = __activemask();
    const uint64_t matchingLanes = __match_any_sync( activeLanes, resourceId );
    const uint32_t leaderLane    = static_cast<uint32_t>( __ffsll( static_cast<long long>( matchingLanes ) ) - 1 );
    if( static_cast<uint32_t>( __lane_id() ) != leaderLane )
        return;

    atomicSetBit( context.referenceBits, resourceId );
}

HIP_DEMAND_INLINE bool referenceResource( const DeviceContext& context, uint32_t resourceId, bool resident )
{
    if( !resident || context.requestIfResident )
        recordRequest( context, resourceId );
    return resident;
}

HIP_DEMAND_INLINE uint32_t loadPageResidenceWord( const DeviceContext& context, uint32_t pageId )
{
    return context.residenceBits.ptr[context.resourceTable.textureTiles.getResourceId( pageId ) >> 5];
}

HIP_DEMAND_INLINE bool referencePage( const DeviceContext& context, uint32_t pageId, uint32_t residenceWord )
{
    const uint32_t resourceId = context.resourceTable.textureTiles.getResourceId( pageId );
    return referenceResource( context, resourceId, ( residenceWord >> ( resourceId & 31u ) ) & 1u );
}

HIP_DEMAND_INLINE bool referencePage( const DeviceContext& context, uint32_t pageId )
{
    return referencePage( context, pageId, loadPageResidenceWord( context, pageId ) );
}

// The page size is a power of two, so page offsets are computed with shifts.
HIP_DEMAND_INLINE uint32_t pageSizeShift( const DeviceContext& context )
{
    return static_cast<uint32_t>( __builtin_ctzll( context.pageSize ) );
}

HIP_DEMAND_INLINE void referenceTextureInfo( const DeviceContext& context, uint32_t textureId )
{
    if( context.requestIfResident )
        recordRequest( context, context.resourceTable.textureInfos.getResourceId( textureId ) );
}

HIP_DEMAND_INLINE void requestCascade( const DeviceContext& context, uint32_t textureId, uint32_t level )
{
    recordRequest( context, context.resourceTable.cascades.getResourceId( textureId * MAX_TILED_MIP_LEVELS + level ) );
}

// Reads a value from device global memory through a global address space pointer. A generic pointer loaded from memory
// can only be read with flat loads, which the compiler never turns into scalar loads, even for wave-uniform addresses.
template <class T>
HIP_DEMAND_INLINE T loadGlobal( const T* pointer )
{
    static_assert( std::is_trivially_copyable<T>::value && sizeof( T ) % sizeof( uint32_t ) == 0,
                   "loadGlobal copies whole 32-bit words" );
    using GlobalWord = const __attribute__( ( address_space( 1 ) ) ) uint32_t;

    constexpr uint32_t wordCount = sizeof( T ) / sizeof( uint32_t );
    GlobalWord*        source    = (GlobalWord*)pointer;
    uint32_t           words[wordCount];
    for( uint32_t word = 0; word < wordCount; ++word )
        words[word] = source[word];

    T value;
    __builtin_memcpy( &value, words, sizeof( T ) );
    return value;
}

// Texture metadata as read by the sampler: a local copy of the descriptor plus the location of the per-level page
// descriptors, which are loaded only for the sampled levels.
//
// Metadata from the loader lives in global memory and is not written while kernels run. The sampler reads all of it
// before referencing any resource: the compiler cannot prove that memory read after an atomic is unchanged, and would
// then fall back from scalar to vector loads for wave-uniform textures.
struct TextureMetadata
{
    DeviceTextureInfo info;
    const uint32_t*   mips = nullptr;
    uint32_t          id   = INVALID_TEXTURE;

    HIP_DEMAND_INLINE DeviceMipLevel mipLevel( uint32_t level ) const
    {
        // info.mips must not be indexed.
        // The page descriptor is read from global memory rather than from the local copy in info.mips. That copy
        // lives in registers, and a register array cannot be indexed by a runtime value: the compiler would store the
        // whole array to scratch memory and read the entry back through it, on every sample. A direct load of the one
        // entry is a single scalar load for a wave-uniform level. The copy of info.mips is never read, so the compiler
        // drops those loads from loadGlobal() and nothing is loaded twice.
        // A tail level has no entry: its page is info.mipTailPage, and its index may exceed the array.
        const uint32_t startPage = level < info.mipTailFirstLevel() ? loadGlobal( mips + level ) : INVALID_PAGE;
        return info.getMipLevel( level, startPage );
    }
};

// Reads a texture's metadata and reports whether it is resident, requesting it otherwise. The metadata array is
// always allocated, so the descriptor is read first; it is resident once the loader has copied it, which is visible
// as the loaded bit because the copy and every kernel that can read it are ordered on the same stream.
// The function does not compare the id with the number of textures: the caller does that.
// A texture that is loaded and empty (info.isEmpty()) is resident, and it has no texel: it is an empty cell of a UDIM
// grid, or a texture whose image did not open. Its record says so: width, height, mipCount(), mipTailFirstLevel()
// and maxAnisotropy() are 0, and mipTailPage is INVALID_PAGE. It has no mip level and no page, so the caller must
// not select a level of it. Each public lookup below returns zero for it.
HIP_DEMAND_INLINE TextureMetadata loadTextureMetadata( const DeviceContext& context, uint32_t textureId, bool& resident )
{
    const DeviceTextureInfo* texture  = context.textureInfos.ptr + textureId;
    const TextureMetadata    metadata = { loadGlobal( texture ), texture->mips, textureId };

    resident = metadata.info.isLoaded();
    if( !resident )
        recordRequest( context, context.resourceTable.textureInfos.getResourceId( textureId ) );
    return metadata;
}

HIP_DEMAND_INLINE int wrapCoordinate( int coordinate, int extent )
{
    coordinate %= extent;
    return coordinate < 0 ? coordinate + extent : coordinate;
}

HIP_DEMAND_INLINE int mirrorCoordinate( int coordinate, int extent )
{
    const int period = extent * 2;
    coordinate %= period;
    if( coordinate < 0 )
        coordinate += period;
    return coordinate < extent ? coordinate : period - coordinate - 1;
}

// Applies an address mode to the texel coordinates that a footprint has on one axis: neighbouring columns or rows.
// Returns a bit per coordinate that is outside the level in the border mode. Such a texel reads as zero. Its
// coordinate is clamped, so that the tap still has the address of a texel of the level. When the footprint has a
// texel inside the level, that is the address of one of its own texels, so the tap adds no page to the footprint.
template <uint32_t Count>
HIP_DEMAND_INLINE uint32_t applyAddressMode( int ( &coordinates )[Count], int extent, uint32_t mode )
{
    uint32_t outside = 0;
    switch( static_cast<hipTextureAddressMode>( mode ) )
    {
        case hipAddressModeWrap:
            for( uint32_t i = 0; i < Count; ++i )
                coordinates[i] = wrapCoordinate( coordinates[i], extent );
            break;
        case hipAddressModeMirror:
            for( uint32_t i = 0; i < Count; ++i )
                coordinates[i] = mirrorCoordinate( coordinates[i], extent );
            break;
        case hipAddressModeBorder:
            for( uint32_t i = 0; i < Count; ++i )
                outside |= ( static_cast<uint32_t>( coordinates[i] ) >= static_cast<uint32_t>( extent ) ? 1u : 0u ) << i;
            [[fallthrough]];
        case hipAddressModeClamp:
        default:
            for( uint32_t i = 0; i < Count; ++i )
                coordinates[i] = std::clamp( coordinates[i], 0, extent - 1 );
            break;
    }
    return outside;
}

// ---------------------------------------------------------------------------------------------------------------------
// Footprints
//
// A footprint holds the page and in-page byte offset of every texel a filter reads from one mip level. Footprints are
// computed for all mip levels of a sample before any memory access, so that residence checks and texel loads of
// different levels are issued together instead of as a chain of dependent loads.
// ---------------------------------------------------------------------------------------------------------------------

template <uint32_t NumTaps>
struct Footprint
{
    static constexpr uint32_t numTaps = NumTaps;

    uint32_t pageId[NumTaps];
    uint32_t texelOffset[NumTaps];  // Low 32 bits of the byte offset from the level's first page; see texelOffsetInLevel().
    bool  singlePage = true;  // All taps are in pageId[0].
    float fracX      = 0.0f;  // Bilinear weights of the right column and the bottom row.
    float fracY      = 0.0f;
    // A bit per tap whose texel is outside the level in the border address mode. The tap reads as zero: it has no
    // weight, see tapWeights(). Its page and offset are those of a texel of the level, see applyAddressMode().
    uint32_t outside = 0;

    // No texel of the footprint is inside the level.
    HIP_DEMAND_INLINE bool allOutside() const { return outside == ( 1u << NumTaps ) - 1u; }
};

using PointFootprint    = Footprint<1>;
using BilinearFootprint = Footprint<4>;

// Texel addresses are kept as 32-bit offsets from the first page of their mip level, so that loads can use a
// wave-uniform base address with a 32-bit per-lane offset instead of 64-bit address arithmetic per tap. Levels have
// pages of their own because a texture may get them level by level (see DeviceTextureInfo::cascadeLevel). For a level
// whose pages span more than 4 GiB (DeviceTextureInfo::wideOffsets) the upper 32 bits are recovered from the page id
// when filtering.
HIP_DEMAND_INLINE uint32_t texelOffsetInLevel( const DeviceMipLevel& mip, uint32_t pageShift, uint32_t pageId, uint32_t byteOffset )
{
    return ( ( pageId - mip.startPage ) << pageShift ) + byteOffset;
}

// Texel address for the low offset bits in a footprint. The in-page offset never carries into the page bits, so the
// upper 32 bits of the full offset are simply the upper bits of the page offset.
template <bool Wide>
HIP_DEMAND_INLINE const uint8_t* texelAddress( const uint8_t*        levelMemory,
                                               const DeviceMipLevel& mip,
                                               uint32_t              pageShift,
                                               uint32_t              pageId,
                                               uint32_t              texelOffset )
{
    if constexpr( Wide )
    {
        const size_t high = static_cast<size_t>( ( pageId - mip.startPage ) >> ( 32 - pageShift ) );
        return levelMemory + ( ( high << 32 ) | texelOffset );
    }
    else
        return levelMemory + texelOffset;
}

HIP_DEMAND_INLINE float2 texelCoordinates( const DeviceTextureInfo& texture, const DeviceMipLevel& mip, float x, float y )
{
    if( texture.normalizedCoords() )
        return make_float2( x * static_cast<float>( mip.width ), y * static_cast<float>( mip.height ) );
    return make_float2( x, y );
}

HIP_DEMAND_INLINE PointFootprint
makePointFootprint( const DeviceTextureInfo& texture, const DeviceMipLevel& mip, uint32_t pageShift, float x, float y )
{
    const float2   coords = texelCoordinates( texture, mip, x, y );
    int            xs[1]  = { static_cast<int>( floorf( coords.x ) ) };
    int            ys[1]  = { static_cast<int>( floorf( coords.y ) ) };
    const uint32_t outside = applyAddressMode( xs, static_cast<int>( mip.width ), texture.addressMode( 0 ) )
                             | applyAddressMode( ys, static_cast<int>( mip.height ), texture.addressMode( 1 ) );
    const uint32_t texelX = static_cast<uint32_t>( xs[0] );
    const uint32_t texelY = static_cast<uint32_t>( ys[0] );

    uint32_t pageId = texture.mipTailPage;
    // Within the page, so it fits 32 bits: a mip tail level is at most one page.
    uint32_t byteOffset = mip.mipTailOffset + ( texelY * mip.width + texelX ) * texture.bytesPerTexel();
    if( !mip.mipTail )
    {
        const uint2 tile  = texture.getTileCoords( texelX, texelY );
        const uint2 local = texture.getLocalCoords( texelX, texelY );
        pageId            = mip.startPage + tile.y * mip.tilesX + tile.x;
        byteOffset        = ( local.y * texture.tileWidth() + local.x ) * texture.bytesPerTexel();
    }

    PointFootprint footprint{};
    footprint.pageId[0]      = pageId;
    footprint.texelOffset[0] = texelOffsetInLevel( mip, pageShift, pageId, byteOffset );
    footprint.outside        = outside;
    return footprint;
}

HIP_DEMAND_INLINE BilinearFootprint
makeBilinearFootprint( const DeviceTextureInfo& texture, const DeviceMipLevel& mip, uint32_t pageShift, float x, float y )
{
    const float2 coords = texelCoordinates( texture, mip, x, y );
    const float  fx     = coords.x - 0.5f;
    const float  fy     = coords.y - 0.5f;
    const float  floorX = floorf( fx );
    const float  floorY = floorf( fy );
    int          x0     = static_cast<int>( floorX );
    int          y0     = static_cast<int>( floorY );

    BilinearFootprint footprint{};
    footprint.fracX = fx - floorX;
    footprint.fracY = fy - floorY;

    const uint32_t bytesPerTexel = texture.bytesPerTexel();
    const bool     footprintInBounds =
        x0 >= 0 && y0 >= 0 && static_cast<uint32_t>( x0 ) + 1 < mip.width && static_cast<uint32_t>( y0 ) + 1 < mip.height;

    // Fast path for four taps inside one tile: in-bounds coordinates need no address-mode handling.
    if( !mip.mipTail && footprintInBounds )
    {
        const uint2 local = texture.getLocalCoords( static_cast<uint32_t>( x0 ), static_cast<uint32_t>( y0 ) );
        // The 2x2 footprint fits in one tile only if its top-left texel is before the last column and row.
        if( local.x < texture.tileWidthMask() && local.y < texture.tileHeightMask() )
        {
            const uint2    tile     = texture.getTileCoords( static_cast<uint32_t>( x0 ), static_cast<uint32_t>( y0 ) );
            const uint32_t pageId   = mip.startPage + tile.y * mip.tilesX + tile.x;
            const uint32_t rowBytes = texture.tileWidth() * bytesPerTexel;
            const uint32_t offset   = local.y * rowBytes + local.x * bytesPerTexel;

            const uint32_t texel00 = texelOffsetInLevel( mip, pageShift, pageId, offset );
            footprint.pageId[0] = footprint.pageId[1] = footprint.pageId[2] = footprint.pageId[3] = pageId;
            footprint.texelOffset[0]                                                              = texel00;
            footprint.texelOffset[1] = texel00 + bytesPerTexel;
            footprint.texelOffset[2] = texel00 + rowBytes;
            footprint.texelOffset[3] = texel00 + rowBytes + bytesPerTexel;
            return footprint;
        }
    }

    int x1 = x0 + 1;
    int y1 = y0 + 1;
    if( !footprintInBounds )
    {
        int            xs[2]    = { x0, x1 };
        int            ys[2]    = { y0, y1 };
        const uint32_t outsideX = applyAddressMode( xs, static_cast<int>( mip.width ), texture.addressMode( 0 ) );
        const uint32_t outsideY = applyAddressMode( ys, static_cast<int>( mip.height ), texture.addressMode( 1 ) );
        x0                      = xs[0];
        x1                      = xs[1];
        y0                      = ys[0];
        y1                      = ys[1];
        // A tap is outside when its column or its row is. The taps are (x0, y0), (x1, y0), (x0, y1), (x1, y1).
        footprint.outside = ( outsideX * 0x5u ) | ( ( outsideY & 1u ) * 0x3u ) | ( ( outsideY >> 1 ) * 0xCu );
    }

    if( mip.mipTail )
    {
        // The whole mip tail is one page with row-major levels.
        const uint32_t rowBytes = mip.width * bytesPerTexel;
        const uint32_t row0     = mip.mipTailOffset + static_cast<uint32_t>( y0 ) * rowBytes;
        const uint32_t row1     = mip.mipTailOffset + static_cast<uint32_t>( y1 ) * rowBytes;
        const uint32_t column0  = static_cast<uint32_t>( x0 ) * bytesPerTexel;
        const uint32_t column1  = static_cast<uint32_t>( x1 ) * bytesPerTexel;

        footprint.pageId[0] = footprint.pageId[1] = footprint.pageId[2] = footprint.pageId[3] = texture.mipTailPage;
        footprint.texelOffset[0]                                                              = row0 + column0;
        footprint.texelOffset[1]                                                              = row0 + column1;
        footprint.texelOffset[2]                                                              = row1 + column0;
        footprint.texelOffset[3]                                                              = row1 + column1;
        return footprint;
    }

    // The footprint crosses a tile edge or the texture border and may touch up to four pages. Tile and in-tile
    // coordinates are separable per axis, so those of the two corner taps (x0, y0) and (x1, y1) give the other two
    // taps as well: tap (x1, y0) is in tile (tile11.x, tile00.y), tap (x0, y1) in tile (tile00.x, tile11.y).
    const uint2    tile00   = texture.getTileCoords( static_cast<uint32_t>( x0 ), static_cast<uint32_t>( y0 ) );
    const uint2    tile11   = texture.getTileCoords( static_cast<uint32_t>( x1 ), static_cast<uint32_t>( y1 ) );
    const uint2    local00  = texture.getLocalCoords( static_cast<uint32_t>( x0 ), static_cast<uint32_t>( y0 ) );
    const uint2    local11  = texture.getLocalCoords( static_cast<uint32_t>( x1 ), static_cast<uint32_t>( y1 ) );
    const uint32_t rowBytes = texture.tileWidth() * bytesPerTexel;
    const uint32_t row0     = local00.y * rowBytes;
    const uint32_t row1     = local11.y * rowBytes;
    const uint32_t column0  = local00.x * bytesPerTexel;
    const uint32_t column1  = local11.x * bytesPerTexel;
    const uint32_t pageRow0 = mip.startPage + tile00.y * mip.tilesX;
    const uint32_t pageRow1 = mip.startPage + tile11.y * mip.tilesX;

    footprint.pageId[0]      = pageRow0 + tile00.x;  // tap (x0, y0)
    footprint.pageId[1]      = pageRow0 + tile11.x;  // tap (x1, y0)
    footprint.pageId[2]      = pageRow1 + tile00.x;  // tap (x0, y1)
    footprint.pageId[3]      = pageRow1 + tile11.x;  // tap (x1, y1)
    footprint.texelOffset[0] = texelOffsetInLevel( mip, pageShift, footprint.pageId[0], row0 + column0 );
    footprint.texelOffset[1] = texelOffsetInLevel( mip, pageShift, footprint.pageId[1], row0 + column1 );
    footprint.texelOffset[2] = texelOffsetInLevel( mip, pageShift, footprint.pageId[2], row1 + column0 );
    footprint.texelOffset[3] = texelOffsetInLevel( mip, pageShift, footprint.pageId[3], row1 + column1 );
    footprint.singlePage     = tile00.x == tile11.x && tile00.y == tile11.y;
    return footprint;
}

// Checks and references every distinct page of a footprint, given the residence word of its first page.
template <uint32_t NumTaps>
HIP_DEMAND_INLINE bool referenceFootprint( const DeviceContext& context, const Footprint<NumTaps>& footprint, uint32_t residenceWord )
{
    bool resident = referencePage( context, footprint.pageId[0], residenceWord );
    if( !footprint.singlePage )
    {
        for( uint32_t tap = 1; tap < NumTaps; ++tap )
        {
            bool repeated = false;
            for( uint32_t previous = 0; previous < tap; ++previous )
                repeated = repeated || footprint.pageId[previous] == footprint.pageId[tap];
            if( !repeated )
                resident = referencePage( context, footprint.pageId[tap] ) && resident;
        }
    }
    return resident;
}

// ---------------------------------------------------------------------------------------------------------------------
// Cubic footprints
//
// The 4x4 texels that a cubic filter reads from one mip level. The address of a texel is the sum of a term of its row
// and a term of its column, so the footprint keeps the four rows and the four columns: 12 words stay in registers
// from the residence checks to the loads, in place of a page and an offset for each of the 16 taps.
// ---------------------------------------------------------------------------------------------------------------------

struct CubicFootprint
{
    // The page of a texel is the level's first page + rowPage + ( column >> pageShift ). Its byte offset from the
    // level's first page is ( rowPage << pageShift ) + rowOffset + column.
    uint32_t rowPage[4];    // Tiled level: the tiles before the row's row of tiles. Mip tail: 0.
    uint32_t rowOffset[4];  // Byte offset of the row in its tile. Mip tail: in the tail's page.
    uint32_t column[4];     // The column's tile << pageShift, plus the byte offset of the column in a row.

    bool singlePage  = true;  // All texels are in the page of the first one.
    bool cornerPages = true;  // Every texel is in the page of one of the four corner texels.
    float fracX      = 0.0f;  // Position of the filter between the second and the third column, and row.
    float fracY      = 0.0f;
    // A bit per column and per row that is outside the level in the border address mode. Its texels read as zero:
    // they have no weight, see CubicWeights. Their addresses are those of texels of the level, see applyAddressMode().
    uint32_t outsideColumns = 0;
    uint32_t outsideRows    = 0;

    // No texel of the footprint is inside the level.
    HIP_DEMAND_INLINE bool allOutside() const { return outsideColumns == 0xFu || outsideRows == 0xFu; }

    HIP_DEMAND_INLINE uint32_t pageId( const DeviceMipLevel& mip, uint32_t pageShift, uint32_t row, uint32_t col ) const
    {
        return mip.startPage + rowPage[row] + ( column[col] >> pageShift );
    }
};

HIP_DEMAND_INLINE CubicFootprint
makeCubicFootprint( const DeviceTextureInfo& texture, const DeviceMipLevel& mip, uint32_t pageShift, float x, float y )
{
    const float2 coords = texelCoordinates( texture, mip, x, y );
    const float  fx     = coords.x - 0.5f;
    const float  fy     = coords.y - 0.5f;
    const float  floorX = floorf( fx );
    const float  floorY = floorf( fy );
    const int    x0     = static_cast<int>( floorX ) - 1;
    const int    y0     = static_cast<int>( floorY ) - 1;

    CubicFootprint footprint{};
    footprint.fracX = fx - floorX;
    footprint.fracY = fy - floorY;

    // In-bounds coordinates need no address-mode handling.
    int        xs[4]    = { x0, x0 + 1, x0 + 2, x0 + 3 };
    int        ys[4]    = { y0, y0 + 1, y0 + 2, y0 + 3 };
    const bool inBounds = x0 >= 0 && y0 >= 0 && static_cast<uint32_t>( x0 ) + 3 < mip.width && static_cast<uint32_t>( y0 ) + 3 < mip.height;
    if( !inBounds )
    {
        footprint.outsideColumns = applyAddressMode( xs, static_cast<int>( mip.width ), texture.addressMode( 0 ) );
        footprint.outsideRows    = applyAddressMode( ys, static_cast<int>( mip.height ), texture.addressMode( 1 ) );
    }

    const uint32_t bytesPerTexel = texture.bytesPerTexel();
    if( mip.mipTail )
    {
        // The whole mip tail is one page with row-major levels.
        const uint32_t rowBytes = mip.width * bytesPerTexel;
        for( uint32_t i = 0; i < 4; ++i )
        {
            footprint.rowPage[i]   = 0;
            footprint.rowOffset[i] = mip.mipTailOffset + static_cast<uint32_t>( ys[i] ) * rowBytes;
            footprint.column[i]    = static_cast<uint32_t>( xs[i] ) * bytesPerTexel;
        }
        return footprint;
    }

    const uint32_t rowBytes = texture.tileWidth() * bytesPerTexel;
    uint32_t       tileX[4];
    for( uint32_t i = 0; i < 4; ++i )
    {
        const uint2 tile       = texture.getTileCoords( static_cast<uint32_t>( xs[i] ), static_cast<uint32_t>( ys[i] ) );
        const uint2 local      = texture.getLocalCoords( static_cast<uint32_t>( xs[i] ), static_cast<uint32_t>( ys[i] ) );
        tileX[i]               = tile.x;
        footprint.rowPage[i]   = tile.y * mip.tilesX;
        footprint.rowOffset[i] = local.y * rowBytes;
        footprint.column[i]    = ( tile.x << pageShift ) + local.x * bytesPerTexel;
    }

    // Neighbouring texels are in one tile or in two, so the corner texels have every page of the footprint. The
    // exception is a level whose last tile is one or two texels wide, read across that edge in the wrap or the mirror
    // mode: the texels between the corners are then in a third tile.
    const uint32_t* rowPage = footprint.rowPage;
    footprint.singlePage    = tileX[1] == tileX[0] && tileX[2] == tileX[0] && tileX[3] == tileX[0] && rowPage[1] == rowPage[0]
                              && rowPage[2] == rowPage[0] && rowPage[3] == rowPage[0];
    footprint.cornerPages = ( tileX[1] == tileX[0] || tileX[1] == tileX[3] ) && ( tileX[2] == tileX[0] || tileX[2] == tileX[3] )
                            && ( rowPage[1] == rowPage[0] || rowPage[1] == rowPage[3] )
                            && ( rowPage[2] == rowPage[0] || rowPage[2] == rowPage[3] );
    return footprint;
}

// Checks and references every page of a cubic footprint, given the residence word of its first page.
HIP_DEMAND_INLINE bool referenceFootprint( const DeviceContext&  context,
                                           const DeviceMipLevel& mip,
                                           uint32_t              pageShift,
                                           const CubicFootprint& footprint,
                                           uint32_t              residenceWord )
{
    bool resident = referencePage( context, footprint.pageId( mip, pageShift, 0, 0 ), residenceWord );
    if( footprint.singlePage )
        return resident;

    if( footprint.cornerPages )
    {
        const bool otherColumn = ( footprint.column[3] >> pageShift ) != ( footprint.column[0] >> pageShift );
        const bool otherRow    = footprint.rowPage[3] != footprint.rowPage[0];
        if( otherColumn )
            resident = referencePage( context, footprint.pageId( mip, pageShift, 0, 3 ) ) && resident;
        if( otherRow )
            resident = referencePage( context, footprint.pageId( mip, pageShift, 3, 0 ) ) && resident;
        if( otherColumn && otherRow )
            resident = referencePage( context, footprint.pageId( mip, pageShift, 3, 3 ) ) && resident;
        return resident;
    }

    // Every texel whose row and column both differ from the ones before them. A page may be referenced twice.
    for( uint32_t row = 0; row < 4; ++row )
    {
        const bool newRow = row == 0 || footprint.rowPage[row] != footprint.rowPage[row - 1];
        for( uint32_t col = 0; col < 4; ++col )
        {
            const bool newColumn = col == 0 || ( footprint.column[col] >> pageShift ) != ( footprint.column[col - 1] >> pageShift );
            if( newRow && newColumn && ( row | col ) != 0 )
                resident = referencePage( context, footprint.pageId( mip, pageShift, row, col ) ) && resident;
        }
    }
    return resident;
}

// ---------------------------------------------------------------------------------------------------------------------
// Texel formats
//
// Texels are loaded as "filterable" floats and normalized once per sample. Unsigned normalized channels stay in integer
// scale until then, which saves one multiply per channel and texel when filtering. Other formats are fully decoded on
// load: signed channels must be clamped to -1 per texel, before blending, and the curve of an sRGB channel is not
// linear, so a filter must weight its decoded values.
// ---------------------------------------------------------------------------------------------------------------------

template <class Storage_>
struct UnsignedNormalizedChannel
{
    using Storage                = Storage_;
    static constexpr float scale = 1.0f / static_cast<float>( std::numeric_limits<Storage>::max() );

    HIP_DEMAND_INLINE static float toFilterable( Storage value ) { return static_cast<float>( value ); }
};

template <class Storage_>
struct SignedNormalizedChannel
{
    using Storage                = Storage_;
    static constexpr float scale = 1.0f;

    HIP_DEMAND_INLINE static float toFilterable( Storage value )
    {
        constexpr float inverseMax = 1.0f / static_cast<float>( std::numeric_limits<Storage>::max() );
        return fmaxf( -1.0f, static_cast<float>( value ) * inverseMax );
    }
};

struct HalfChannel
{
    using Storage                = unsigned short;
    static constexpr float scale = 1.0f;

    HIP_DEMAND_INLINE static float toFilterable( Storage value ) { return __half2float( __ushort_as_half( value ) ); }
};

struct FloatChannel
{
    using Storage                = float;
    static constexpr float scale = 1.0f;

    HIP_DEMAND_INLINE static float toFilterable( Storage value ) { return value; }
};

// An 8-bit channel of an sRGB texture (DeviceTextureInfo::sRGB). A color channel is decoded to its linear value by
// a table, which is exact for the 256 codes and costs a load. The curve as arithmetic was measured too: a polynomial
// takes 50 more VGPRs in a kernel, and powf() makes the sampler three times larger. The fourth channel of a texel is
// alpha: it is linear, and only scaled.
struct SrgbChannel
{
    using Storage                = uint8_t;
    static constexpr float scale = 1.0f;

    HIP_DEMAND_INLINE static float toFilterable( Storage value )
    {
        return ::hip_demand::detail::SRGB8_TO_LINEAR[value];
    }

    HIP_DEMAND_INLINE static float alphaToFilterable( Storage value )
    {
        return static_cast<float>( value ) * ( 1.0f / 255.0f );
    }
};

// The filterable value of the fourth channel of a texel. Only an sRGB format has another rule for it than for its
// color channels.
template <class Channel>
HIP_DEMAND_INLINE float alphaToFilterable( typename Channel::Storage value )
{
    if constexpr( std::is_same<Channel, SrgbChannel>::value )
        return SrgbChannel::alphaToFilterable( value );
    else
        return Channel::toFilterable( value );
}

template <class Channel_, uint32_t NumChannels>
struct TexelFormat
{
    using Channel = Channel_;
    using Packed  = HIP_vector_type<typename Channel::Storage, NumChannels>;

    using Storage = typename Channel::Storage;

    // A 3-channel texel of 1- or 2-byte channels is loaded as one 4- or 8-byte word instead of three channel loads.
    // The word extends 1 or 2 bytes past the texel, which is always inside the same page: a tile holds a power-of-two
    // number of texels and the mip tail a multiple of 3 channels, and neither byte size can equal the page size.
    static constexpr bool loadAsWord = NumChannels == 3 && sizeof( Storage ) <= 2;
    using Word                       = std::conditional_t<sizeof( Storage ) == 1, uint32_t, uint64_t>;

    // Channels missing from the format read as zero.
    HIP_DEMAND_INLINE static float4 load( const uint8_t* texel )
    {
        if constexpr( loadAsWord )
        {
            Word word;
            __builtin_memcpy( &word, texel, sizeof( Word ) );
            return make_float4( Channel::toFilterable( static_cast<Storage>( word ) ),
                                Channel::toFilterable( static_cast<Storage>( word >> ( 8 * sizeof( Storage ) ) ) ),
                                Channel::toFilterable( static_cast<Storage>( word >> ( 16 * sizeof( Storage ) ) ) ), 0.0f );
        }
        else
        {
            const Packed packed = *reinterpret_cast<const Packed*>( texel );
            float4       value  = make_float4( Channel::toFilterable( packed.x ), 0.0f, 0.0f, 0.0f );
            if constexpr( NumChannels > 1 )
                value.y = Channel::toFilterable( packed.y );
            if constexpr( NumChannels > 2 )
                value.z = Channel::toFilterable( packed.z );
            if constexpr( NumChannels > 3 )
                value.w = alphaToFilterable<Channel>( packed.w );
            return value;
        }
    }

    // Converts loaded or blended filterable values to the sampled result.
    HIP_DEMAND_INLINE static float4 normalize( float4 value )
    {
        if constexpr( Channel::scale != 1.0f )
            value *= Channel::scale;
        return value;
    }
};

// The key of the sRGB format in the switch of dispatchChannelFormat(): a value that no hipArray_Format has.
constexpr uint32_t SRGB8_FORMAT_KEY = 0x04;

// Calls fn( TexelFormat<...>{} ) for the runtime format, or returns Result{} for an unsupported one. An sRGB texture
// has 8-bit unsigned channels (DeviceTextureInfo::sRGB) and a format of its own, which decodes them. That format is
// one more case of the switch. As a branch, inside the 8-bit case or before the switch, it made lookups in textures
// without the flag up to 5% slower in a kernel of lookups only.
template <class Result, uint32_t NumChannels, class Fn>
HIP_DEMAND_INLINE Result dispatchChannelFormat( hipArray_Format format, bool sRGB, Fn&& fn )
{
    switch( sRGB ? SRGB8_FORMAT_KEY : static_cast<uint32_t>( format ) )
    {
        case SRGB8_FORMAT_KEY:
            return fn( TexelFormat<SrgbChannel, NumChannels>{} );
        case HIP_AD_FORMAT_UNSIGNED_INT8:
            return fn( TexelFormat<UnsignedNormalizedChannel<uint8_t>, NumChannels>{} );
        case HIP_AD_FORMAT_SIGNED_INT8:
            return fn( TexelFormat<SignedNormalizedChannel<int8_t>, NumChannels>{} );
        case HIP_AD_FORMAT_UNSIGNED_INT16:
            return fn( TexelFormat<UnsignedNormalizedChannel<uint16_t>, NumChannels>{} );
        case HIP_AD_FORMAT_SIGNED_INT16:
            return fn( TexelFormat<SignedNormalizedChannel<int16_t>, NumChannels>{} );
        case HIP_AD_FORMAT_UNSIGNED_INT32:
            return fn( TexelFormat<UnsignedNormalizedChannel<uint32_t>, NumChannels>{} );
        case HIP_AD_FORMAT_SIGNED_INT32:
            return fn( TexelFormat<SignedNormalizedChannel<int32_t>, NumChannels>{} );
        case HIP_AD_FORMAT_HALF:
            return fn( TexelFormat<HalfChannel, NumChannels>{} );
        case HIP_AD_FORMAT_FLOAT:
            return fn( TexelFormat<FloatChannel, NumChannels>{} );
        default:
            return Result{};
    }
}

template <class Result, class Fn>
HIP_DEMAND_INLINE Result dispatchTexelFormat( const DeviceTextureInfo& texture, Fn&& fn )
{
    const hipArray_Format format = texture.format();
    const bool            sRGB   = texture.sRGB();
    switch( texture.numChannels() )
    {
        case 1:
            return dispatchChannelFormat<Result, 1>( format, sRGB, fn );
        case 2:
            return dispatchChannelFormat<Result, 2>( format, sRGB, fn );
        case 3:
            return dispatchChannelFormat<Result, 3>( format, sRGB, fn );
        case 4:
            return dispatchChannelFormat<Result, 4>( format, sRGB, fn );
        default:
            return Result{};
    }
}

template <class Sample>
HIP_DEMAND_INLINE Sample toSample( float4 value )
{
    if constexpr( std::is_same<Sample, float>::value )
        return value.x;
    else if constexpr( std::is_same<Sample, float2>::value )
        return make_float2( value.x, value.y );
    else if constexpr( std::is_same<Sample, float3>::value )
        return make_float3( value.x, value.y, value.z );
    else
    {
        static_assert( std::is_same<Sample, float4>::value, "Unsupported texture sample type" );
        return value;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Filtering
// ---------------------------------------------------------------------------------------------------------------------

// The weight of each tap of a footprint, times the weight of its mip level in the sample. A tap outside the level in
// the border mode has none, so its texel reads as zero. The weights are computed once, before the dispatch on the
// texel format: the code of each format is then loads and a weighted sum only.
template <uint32_t NumTaps>
struct TapWeights
{
    float weight[NumTaps];
};

HIP_DEMAND_INLINE TapWeights<1> tapWeights( const PointFootprint& footprint, float levelWeight )
{
    return { { footprint.outside ? 0.0f : levelWeight } };
}

HIP_DEMAND_INLINE TapWeights<4> tapWeights( const BilinearFootprint& footprint, float levelWeight )
{
    const float   fracX = footprint.fracX;
    const float   fracY = footprint.fracY;
    TapWeights<4> weights;
    weights.weight[0] = ( footprint.outside & 1u ) ? 0.0f : ( 1.0f - fracX ) * ( 1.0f - fracY ) * levelWeight;
    weights.weight[1] = ( footprint.outside & 2u ) ? 0.0f : fracX * ( 1.0f - fracY ) * levelWeight;
    weights.weight[2] = ( footprint.outside & 4u ) ? 0.0f : ( 1.0f - fracX ) * fracY * levelWeight;
    weights.weight[3] = ( footprint.outside & 8u ) ? 0.0f : fracX * fracY * levelWeight;
    return weights;
}

// The weighted sum of the texels of a footprint, in the filterable scale of the format: TexelFormat::normalize()
// converts the sum over the levels. levelMemory is the address of the mip level's first page.
template <class Format, bool Wide>
HIP_DEMAND_INLINE float4 filterFootprint( const uint8_t*        levelMemory,
                                          const DeviceMipLevel& mip,
                                          uint32_t              pageShift,
                                          const PointFootprint& footprint,
                                          const TapWeights<1>&  weights )
{
    return weights.weight[0]
           * Format::load( texelAddress<Wide>( levelMemory, mip, pageShift, footprint.pageId[0], footprint.texelOffset[0] ) );
}

template <class Format, bool Wide>
HIP_DEMAND_INLINE float4 filterFootprint( const uint8_t*           levelMemory,
                                          const DeviceMipLevel&    mip,
                                          uint32_t                 pageShift,
                                          const BilinearFootprint& footprint,
                                          const TapWeights<4>&     weights )
{
    const uint8_t* texels[4];
    for( uint32_t tap = 0; tap < 4; ++tap )
        texels[tap] = texelAddress<Wide>( levelMemory, mip, pageShift, footprint.pageId[tap], footprint.texelOffset[tap] );

    const float4 value00 = Format::load( texels[0] );
    const float4 value10 = Format::load( texels[1] );
    const float4 value01 = Format::load( texels[2] );
    const float4 value11 = Format::load( texels[3] );
    return weights.weight[0] * value00 + weights.weight[1] * value10 + weights.weight[2] * value01 + weights.weight[3] * value11;
}

#if defined( __HIPCC__ )
// The weights of the columns and of the rows of a cubic footprint: those of the cubic B-spline. A column or a row
// outside the level in the border mode has none, so its texels read as zero. Computed once, before the dispatch on
// the texel format, as TapWeights.
struct CubicWeights
{
    float column[4];
    float row[4];
};

HIP_DEMAND_INLINE CubicWeights cubicWeights( const CubicFootprint& footprint )
{
    const float4 splineX = ::hip_demand::detail::cubicWeights( footprint.fracX );
    const float4 splineY = ::hip_demand::detail::cubicWeights( footprint.fracY );
    CubicWeights weights;
    weights.column[0] = ( footprint.outsideColumns & 1u ) ? 0.0f : splineX.x;
    weights.column[1] = ( footprint.outsideColumns & 2u ) ? 0.0f : splineX.y;
    weights.column[2] = ( footprint.outsideColumns & 4u ) ? 0.0f : splineX.z;
    weights.column[3] = ( footprint.outsideColumns & 8u ) ? 0.0f : splineX.w;
    weights.row[0]    = ( footprint.outsideRows & 1u ) ? 0.0f : splineY.x;
    weights.row[1]    = ( footprint.outsideRows & 2u ) ? 0.0f : splineY.y;
    weights.row[2]    = ( footprint.outsideRows & 4u ) ? 0.0f : splineY.z;
    weights.row[3]    = ( footprint.outsideRows & 8u ) ? 0.0f : splineY.w;
    return weights;
}

// The weighted sum of the 4x4 texels of a cubic footprint, in the filterable scale of the format. rowMemory has the
// address of each row's term: see CubicFootprint.
template <class Format>
HIP_DEMAND_INLINE float4 filterFootprint( const uint8_t* const ( &rowMemory )[4], const CubicFootprint& footprint, const CubicWeights& weights )
{
    float4 value = make_float4( 0.0f, 0.0f, 0.0f, 0.0f );
    for( uint32_t row = 0; row < 4; ++row )
    {
        const float4 rowValue = weights.column[0] * Format::load( rowMemory[row] + footprint.column[0] )
                                + weights.column[1] * Format::load( rowMemory[row] + footprint.column[1] )
                                + weights.column[2] * Format::load( rowMemory[row] + footprint.column[2] )
                                + weights.column[3] * Format::load( rowMemory[row] + footprint.column[3] );
        value += weights.row[row] * rowValue;
    }
    return value;
}
#endif

template <class Footprint>
HIP_DEMAND_INLINE Footprint makeFootprint( const DeviceTextureInfo& texture, const DeviceMipLevel& mip, uint32_t pageShift, float x, float y )
{
    if constexpr( Footprint::numTaps == 1 )
        return makePointFootprint( texture, mip, pageShift, x, y );
    else
        return makeBilinearFootprint( texture, mip, pageShift, x, y );
}

template <class Sample, class Footprint, uint32_t NumLevels, bool Wide>
HIP_DEMAND_INLINE Sample filterLevels( const DeviceContext&     context,
                                       const DeviceTextureInfo& texture,
                                       uint32_t                 pageShift,
                                       const DeviceMipLevel ( &mips )[NumLevels],
                                       const Footprint ( &footprints )[NumLevels],
                                       float t )
{
    static_assert( NumLevels == 1 || NumLevels == 2, "A sample blends at most two mip levels" );

    const uint8_t* levelMemory[NumLevels];
    for( uint32_t level = 0; level < NumLevels; ++level )
        levelMemory[level] = context.pageMemory.ptr + ( static_cast<size_t>( mips[level].startPage ) << pageShift );

    // One level has all the weight. Two levels are blended linearly.
    TapWeights<Footprint::numTaps> weights[NumLevels];
    if constexpr( NumLevels == 1 )
        weights[0] = tapWeights( footprints[0], 1.0f );
    else
    {
        weights[0] = tapWeights( footprints[0], 1.0f - t );
        weights[1] = tapWeights( footprints[1], t );
    }

    return dispatchTexelFormat<Sample>( texture, [&]( auto texelFormat ) {
        using Format = decltype( texelFormat );
        float4 value = filterFootprint<Format, Wide>( levelMemory[0], mips[0], pageShift, footprints[0], weights[0] );
        if constexpr( NumLevels == 2 )
            value += filterFootprint<Format, Wide>( levelMemory[1], mips[1], pageShift, footprints[1], weights[1] );
        return toSample<Sample>( Format::normalize( value ) );
    } );
}

template <class Sample, class Footprint, uint32_t NumLevels>
HIP_DEMAND_INLINE Sample sampleMipLevels( const DeviceContext&   context,
                                          const TextureMetadata& texture,
                                          uint32_t               mipLevel,
                                          float                  t,
                                          float                  x,
                                          float                  y,
                                          uint32_t               requestedLevel,
                                          bool&                  resident )
{
    const uint32_t pageShift = pageSizeShift( context );

    // The page descriptors of all levels are loaded first, so that the scalar loads are issued together.
    DeviceMipLevel mips[NumLevels];
    for( uint32_t level = 0; level < NumLevels; ++level )
        mips[level] = texture.mipLevel( mipLevel + level );

    Footprint footprints[NumLevels];
    uint32_t  residenceWords[NumLevels];
    for( uint32_t level = 0; level < NumLevels; ++level )
        footprints[level] = makeFootprint<Footprint>( texture.info, mips[level], pageShift, x, y );

    // A lookup with every tap outside the texture in the border mode is zero. It needs no page and no finer level.
    // When one of two levels has a tap inside, the other level keeps the pages of its taps, which have no weight:
    // they are tiles at the edge of the texture, which the lookups next to this one read.
    bool allOutside = true;
    for( uint32_t level = 0; level < NumLevels; ++level )
        allOutside = allOutside && footprints[level].allOutside();
    if( allOutside )
    {
        resident = true;
        return Sample{};
    }

    for( uint32_t level = 0; level < NumLevels; ++level )
        residenceWords[level] = loadPageResidenceWord( context, footprints[level].pageId[0] );

    // Requests, for the missing level and for the pages of every footprint, are recorded only after every load of the
    // metadata: the compiler does not reorder loads across an atomic, and would read the metadata with per-lane loads
    // afterwards. Every level must be referenced, so the residence results are combined without short-circuiting.
    const bool fallback = requestedLevel < texture.info.cascadeLevel;
    if( fallback )
        requestCascade( context, texture.id, requestedLevel );

    bool pagesResident = true;
    for( uint32_t level = 0; level < NumLevels; ++level )
        pagesResident = referenceFootprint( context, footprints[level], residenceWords[level] ) && pagesResident;
    resident = pagesResident && !fallback;
    if( !pagesResident )
        return Sample{};

    if( texture.info.wideOffsets() )
        return filterLevels<Sample, Footprint, NumLevels, true>( context, texture.info, pageShift, mips, footprints, t );
    return filterLevels<Sample, Footprint, NumLevels, false>( context, texture.info, pageShift, mips, footprints, t );
}

template <class Sample, class Footprint>
HIP_DEMAND_INLINE Sample sampleLod( const DeviceContext& context, const TextureMetadata& texture, float x, float y, float lod, bool& resident )
{
    const uint32_t mipCount = texture.info.mipCount();
    lod                     = std::clamp( lod, 0.0f, static_cast<float>( mipCount - 1 ) );

    const bool pointMipmap = texture.info.mipmapFilterMode() == hipFilterModePoint;
    uint32_t   mipLevel    = static_cast<uint32_t>( floorf( pointMipmap ? lod + 0.5f : lod ) );
    float      t           = pointMipmap ? 0.0f : lod - static_cast<float>( mipLevel );

    // The finest level the filter reads is the one the texture must have pages for. Without them, the sample comes
    // from the finest level that has pages, as a fallback, and the loader is asked to extend the texture.
    const uint32_t requestedLevel = mipLevel;
    if( mipLevel < texture.info.cascadeLevel )
    {
        mipLevel = texture.info.cascadeLevel;
        t        = 0.0f;
    }

    // The next mip level cannot affect an exact-level sample or its residency.
    if( mipLevel + 1 >= mipCount || t == 0.0f )
        return sampleMipLevels<Sample, Footprint, 1>( context, texture, mipLevel, 0.0f, x, y, requestedLevel, resident );
    return sampleMipLevels<Sample, Footprint, 2>( context, texture, mipLevel, t, x, y, requestedLevel, resident );
}

template <class Sample>
HIP_DEMAND_INLINE Sample sampleTexture( const DeviceContext& context, const TextureMetadata& texture, float x, float y, float lod, bool& resident )
{
    if( texture.info.filterMode() == hipFilterModePoint )
        return sampleLod<Sample, PointFootprint>( context, texture, x, y, lod, resident );
    return sampleLod<Sample, BilinearFootprint>( context, texture, x, y, lod, resident );
}

// Samples one point of a texture without inlining, for the anisotropic loop of tex2DGrad(). Inlined into a loop with a
// runtime trip count, the sampler costs the kernel about 35 VGPRs more than in tail position, because the results of
// the format dispatch merge at the loop instead of returning; a call keeps that pressure out of the kernel, so only
// anisotropic samples pay for it.
template <class Sample>
__device__ __attribute__( ( noinline ) ) Sample
sampleTextureNoInline( const DeviceContext& context, TextureMetadata metadata, float x, float y, float lod, bool& resident )
{
    return sampleTexture<Sample>( context, metadata, x, y, lod, resident );
}

#if defined( __HIPCC__ )
// The lookup of tex2DGradLinearMip() in a texture whose metadata is loaded. One tap is inlined, or with
// InlineOneTap false it is a call as the other taps are, for a caller that blends the result: see
// sampleTextureNoInline().
template <class Sample, bool InlineOneTap = true>
HIP_DEMAND_INLINE Sample sampleGradLinearMip( const DeviceContext&   context,
                                              const TextureMetadata& metadata,
                                              float                  x,
                                              float                  y,
                                              float2                 ddx,
                                              float2                 ddy,
                                              float                  maxAnisotropy,
                                              bool&                  resident )
{
    const bool pointMips = metadata.info.mipmapFilterMode() == hipFilterModePoint;
    const ::hip_demand::detail::LinearMipFootprint footprint = ::hip_demand::detail::selectLinearMipFootprint(
        static_cast<int>( metadata.info.width ), static_cast<int>( metadata.info.height ),
        static_cast<int>( metadata.info.mipCount() ), pointMips, ddx, ddy, maxAnisotropy );

    if( footprint.taps == 1 )
    {
        if constexpr( InlineOneTap )
            return sampleTexture<Sample>( context, metadata, x, y, footprint.mipLevel, resident );
        else
            return sampleTextureNoInline<Sample>( context, metadata, x, y, footprint.mipLevel, resident );
    }

    // Every tap is taken, also after one missed its pages: each records what it needs.
    resident = true;
    Sample      sample{};
    const float tapScale = 1.0f / static_cast<float>( footprint.taps );
    for( int i = 0; i < footprint.taps; ++i )
    {
        const float offset      = ( static_cast<float>( i ) + 0.5f ) * tapScale - 0.5f;
        bool        tapResident = false;
        sample += sampleTextureNoInline<Sample>( context, metadata, x + footprint.axis.x * offset,
                                                 y + footprint.axis.y * offset, footprint.mipLevel, tapResident );
        resident = resident && tapResident;
    }
    return sample * tapScale;
}

// The cubic filter on one mip level that has pages. requestedLevel is the level the filter was selected for, which is
// finer than mipLevel when the texture has no pages for it yet: the loader is then asked to extend the texture.
// Not inlined: a bicubic lookup filters two levels, and its code for every texel format would be there twice.
template <class Sample>
__device__ __attribute__( ( noinline ) ) Sample sampleCubicLevelNoInline( const DeviceContext& context,
                                                                          TextureMetadata      texture,
                                                                          uint32_t             mipLevel,
                                                                          uint32_t             requestedLevel,
                                                                          float                x,
                                                                          float                y,
                                                                          bool&                resident )
{
    const uint32_t       pageShift = pageSizeShift( context );
    const DeviceMipLevel mip       = texture.mipLevel( mipLevel );
    const CubicFootprint footprint = makeCubicFootprint( texture.info, mip, pageShift, x, y );

    // A footprint outside the texture in the border mode is zero. It needs no page and no finer level.
    if( footprint.allOutside() )
    {
        resident = true;
        return Sample{};
    }
    const uint32_t residenceWord = loadPageResidenceWord( context, footprint.pageId( mip, pageShift, 0, 0 ) );

    const bool fallback = requestedLevel < mipLevel;
    if( fallback )
        requestCascade( context, texture.id, requestedLevel );

    const bool pagesResident = referenceFootprint( context, mip, pageShift, footprint, residenceWord );
    resident                 = pagesResident && !fallback;
    if( !pagesResident )
        return Sample{};

    // A level may be larger than 4 GiB, so a row's address is computed in 64 bits. A column's term fits 32 bits.
    const uint8_t* levelMemory = context.pageMemory.ptr + ( static_cast<size_t>( mip.startPage ) << pageShift );
    const uint8_t* rowMemory[4];
    for( uint32_t row = 0; row < 4; ++row )
        rowMemory[row] = levelMemory + ( static_cast<size_t>( footprint.rowPage[row] ) << pageShift ) + footprint.rowOffset[row];
    const CubicWeights weights = cubicWeights( footprint );

    return dispatchTexelFormat<Sample>( texture.info, [&]( auto texelFormat ) {
        using Format = decltype( texelFormat );
        return toSample<Sample>( Format::normalize( filterFootprint<Format>( rowMemory, footprint, weights ) ) );
    } );
}
#endif

template <class Sample>
HIP_DEMAND_INLINE Sample
sampleTextureGrad( const DeviceContext& context, const TextureMetadata& metadata, float x, float y, float2 ddx, float2 ddy, bool& resident )
{
    // Footprint axes in level-0 texels; the caller's units are kept for stepping along the major axis.
    float2 axisX = ddx;
    float2 axisY = ddy;
    if( metadata.info.normalizedCoords() )
    {
        const float width  = static_cast<float>( metadata.info.width );
        const float height = static_cast<float>( metadata.info.height );
        axisX              = make_float2( ddx.x * width, ddx.y * height );
        axisY              = make_float2( ddy.x * width, ddy.y * height );
    }
    const float  lengthXSquared = axisX.x * axisX.x + axisX.y * axisX.y;
    const float  lengthYSquared = axisY.x * axisY.x + axisY.y * axisY.y;
    const bool   xIsMajor       = lengthXSquared >= lengthYSquared;
    const float  majorSquared   = xIsMajor ? lengthXSquared : lengthYSquared;
    const float  minorSquared   = xIsMajor ? lengthYSquared : lengthXSquared;
    const float2 majorStep      = xIsMajor ? ddx : ddy;

    // Number of samples: the axis ratio rounded up, capped by the texture. A footprint within one texel needs one.
    uint32_t samples = 1;
    if( metadata.info.maxAnisotropy() > 1 && majorSquared > 1.0f )
    {
        const float ratio = sqrtf( majorSquared / fmaxf( minorSquared, 1e-20f ) );
        samples           = std::clamp( static_cast<uint32_t>( ceilf( ratio ) ), 1u, metadata.info.maxAnisotropy() );
    }
    const float samplesScale = 1.0f / static_cast<float>( samples );
    const float lod          = 0.5f * log2f( fmaxf( majorSquared * samplesScale * samplesScale, 1.0f ) );

    if( samples == 1 )
        return sampleTexture<Sample>( context, metadata, x, y, lod, resident );

    resident = true;
    Sample sum{};
    for( uint32_t i = 0; i < samples; ++i )
    {
        const float t              = ( static_cast<float>( i ) + 0.5f ) * samplesScale - 0.5f;
        bool        sampleResident = false;
        sum += sampleTextureNoInline<Sample>( context, metadata, x + t * majorStep.x, y + t * majorStep.y, lod, sampleResident );
        resident = resident && sampleResident;
    }
    return sum * samplesScale;
}

HIP_DEMAND_INLINE void splitUdimCoordinate( float x, uint32_t cells, uint32_t addressMode, uint32_t& cell, float& local )
{
    const float extent = static_cast<float>( cells );
    switch( static_cast<hipTextureAddressMode>( addressMode ) )
    {
        case hipAddressModeWrap:
            x -= floorf( x / extent ) * extent;
            break;
        case hipAddressModeMirror:
        {
            const float period = 2.0f * extent;
            x -= floorf( x / period ) * period;
            x = x > extent ? period - x : x;
            break;
        }
        default:
            break;
    }
    x = std::clamp( x, 0.0f, extent );

    cell  = min( static_cast<uint32_t>( x ), cells - 1 );
    local = x - static_cast<float>( cell );
}

// ---------------------------------------------------------------------------------------------------------------------
// Public sampling API
//
// Two lookups return zero and say "resident", with no request, so that nothing waits for them:
//  - A lookup with an id that no texture has: an id at or above the number of textures of the context. With an empty
//    block that is each id.
//  - A lookup of a texture that is loaded and empty: an empty cell of a UDIM grid, or a texture whose image did not
//    open. Such a texture has no mip level and no page. Each lookup examines isEmpty() before it selects a level.
// ---------------------------------------------------------------------------------------------------------------------

template <class Sample>
HIP_DEMAND_INLINE Sample tex2DLod( const DeviceContext& context, uint32_t textureId, float x, float y, float lod, bool& resident )
{
    // Invalid texture ids are reported as resident so that callers do not wait for them.
    resident = true;
    if( textureId >= context.textureInfos.len )
        return Sample{};

    const TextureMetadata metadata = loadTextureMetadata( context, textureId, resident );
    if( !resident || metadata.info.isEmpty() )
        return Sample{};

    const Sample sample = sampleTexture<Sample>( context, metadata, x, y, lod, resident );
    referenceTextureInfo( context, textureId );
    return sample;
}

template <class Sample>
HIP_DEMAND_INLINE Sample tex2D( const DeviceContext& context, uint32_t textureId, float x, float y, bool& resident )
{
    return tex2DLod<Sample>( context, textureId, x, y, 0.0f, resident );
}

template <class Sample>
HIP_DEMAND_INLINE Sample tex2DGrad( const DeviceContext& context, uint32_t textureId, float x, float y, float2 ddx, float2 ddy, bool& resident )
{
    resident = true;
    if( textureId >= context.textureInfos.len )
        return Sample{};

    const TextureMetadata metadata = loadTextureMetadata( context, textureId, resident );
    if( !resident || metadata.info.isEmpty() )
        return Sample{};

    const Sample sample = sampleTextureGrad<Sample>( context, metadata, x, y, ddx, ddy, resident );
    referenceTextureInfo( context, textureId );
    return sample;
}

#if defined( __HIPCC__ )
/// tex2DGrad() with the mip level and the taps of hip_demand::tex2DGradLinearMip() (TextureSampling.h), so that a
/// renderer gets the same filtering from both loaders: the level from the footprint's minor axis for maxAnisotropy,
/// that many taps at most along the longer gradient, and one tap in a texture without mips. maxAnisotropy is the
/// caller's; the texture's own is not used. Requires normalized coordinates.
template <class Sample>
HIP_DEMAND_INLINE Sample tex2DGradLinearMip( const DeviceContext& context,
                                             uint32_t             textureId,
                                             float                x,
                                             float                y,
                                             float2               ddx,
                                             float2               ddy,
                                             float                maxAnisotropy,
                                             bool&                resident )
{
    resident = true;
    if( textureId >= context.textureInfos.len )
        return Sample{};

    const TextureMetadata metadata = loadTextureMetadata( context, textureId, resident );
    if( !resident || metadata.info.isEmpty() )
        return Sample{};

    const Sample sample = sampleGradLinearMip<Sample>( context, metadata, x, y, ddx, ddy, maxAnisotropy, resident );
    referenceTextureInfo( context, textureId );
    return sample;
}

/// tex2DGrad() with the cubic filters of hip_demand::tex2DCubic() (TextureSampling.h), so that a renderer gets the
/// same filtering from both loaders. filterMode 2 is bicubic: the cubic B-spline over 4x4 texels, on the mip level of
/// the footprint or blended from two levels. filterMode 3 is smart bicubic: the cubic filter on level 0 where the
/// texture is magnified, the lookup of tex2DGradLinearMip() for 16:1 anisotropy where the footprint is two texels or
/// more, and a blend of the two between. Another filterMode gives that linear lookup. See CubicFilter.h.
/// The gradients are fixed as in the other loader: not zero, not shorter than a texel, at most 16:1.
/// Requires normalized coordinates.
template <class Sample>
HIP_DEMAND_INLINE Sample tex2DCubic( const DeviceContext& context,
                                     uint32_t             textureId,
                                     float                x,
                                     float                y,
                                     float2               ddx,
                                     float2               ddy,
                                     uint32_t             filterMode,
                                     bool&                resident )
{
    resident = true;
    if( textureId >= context.textureInfos.len )
        return Sample{};

    const TextureMetadata metadata = loadTextureMetadata( context, textureId, resident );
    if( !resident || metadata.info.isEmpty() )
        return Sample{};

    const bool pointMips = metadata.info.mipmapFilterMode() == hipFilterModePoint;
    const ::hip_demand::detail::CubicFilter filter = ::hip_demand::detail::selectCubicFilter(
        static_cast<int>( metadata.info.width ), static_cast<int>( metadata.info.height ),
        static_cast<int>( metadata.info.mipCount() ), pointMips, filterMode, ddx, ddy );

    // The linear and the cubic part are both taken, also after one missed its pages: each records what it needs.
    // The linear part has no weight where the cubic part has all of it. Its texels are not read then.
    Sample sample{};
    if( filter.cubicBlend < 1.0f )
        sample = sampleGradLinearMip<Sample, false>( context, metadata, x, y, ddx, ddy,
                                                     ::hip_demand::detail::CUBIC_MAX_ANISOTROPY, resident );
    if( filter.cubicBlend > 0.0f )
    {
        // The finest level the filter reads is the one the texture must have pages for. Without them the cubic part
        // comes from the finest level that has pages, as a fallback.
        const uint32_t requestedLevel = static_cast<uint32_t>( filter.level );
        const bool     fallback       = requestedLevel < metadata.info.cascadeLevel;
        const uint32_t mipLevel       = fallback ? metadata.info.cascadeLevel : requestedLevel;

        bool   levelResident = false;
        Sample cubic = sampleCubicLevelNoInline<Sample>( context, metadata, mipLevel, requestedLevel, x, y, levelResident );
        resident     = resident && levelResident;
        if( filter.blendNextLevel && !fallback )
        {
            const Sample next = sampleCubicLevelNoInline<Sample>( context, metadata, mipLevel + 1, mipLevel + 1, x, y, levelResident );
            resident          = resident && levelResident;
            cubic             = next + ( cubic - next ) * ( static_cast<float>( mipLevel + 1 ) - filter.mipLevel );
        }
        sample = sample + ( cubic - sample ) * filter.cubicBlend;
    }
    referenceTextureInfo( context, textureId );
    return sample;
}
#endif

template <class Sample>
HIP_DEMAND_INLINE Sample tex2DGradUdim( const DeviceContext& context,
                                        uint32_t             textureId,
                                        uint32_t             channel,
                                        float                x,
                                        float                y,
                                        float2               ddx,
                                        float2               ddy,
                                        bool&                resident )
{
    resident = true;
    if( textureId >= context.textureInfos.len )
        return Sample{};

    const TextureMetadata entry = loadTextureMetadata( context, textureId, resident );
    if( !resident )
        return Sample{};

    Sample sample{};
    if( !entry.info.isUdim() )
    {
        // A texture that is not in a grid. An empty one has no texel.
        if( !entry.info.isEmpty() )
            sample = sampleTextureGrad<Sample>( context, entry, x, y, ddx, ddy, resident );
    }
    else if( channel < entry.info.udimChannels() )
    {
        uint32_t u, v;
        float    localX, localY;
        splitUdimCoordinate( x, entry.info.udim(), entry.info.addressMode( 0 ), u, localX );
        splitUdimCoordinate( y, entry.info.vdim(), entry.info.addressMode( 1 ), v, localY );
        const uint32_t subTextureId =
            entry.info.udimStartTexture + ( v * entry.info.udim() + u ) * entry.info.udimChannels() + channel;

        const TextureMetadata subTexture = loadTextureMetadata( context, subTextureId, resident );
        if( resident && !subTexture.info.isEmpty() )
        {
            sample = sampleTextureGrad<Sample>( context, subTexture, localX, localY, ddx, ddy, resident );
            referenceTextureInfo( context, subTextureId );
        }
    }

    referenceTextureInfo( context, textureId );
    return sample;
}

}  // namespace hip_demand::vmm
