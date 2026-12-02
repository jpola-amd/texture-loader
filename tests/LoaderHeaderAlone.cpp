// SPDX-License-Identifier: MIT
// This source includes <hip/hip_runtime.h> and DemandTextureLoader.h, and no other header, as a client does. It shows
// that the header of the loader class compiles with these two, and that the code of a client is the same for both
// backends. Add no other include to this file.

#include <hip/hip_runtime.h>

#include <DemandLoading/DemandTextureLoader.h>

// The code of a client for one launch that requests nothing. LoaderClassTests.cpp calls this function for each
// backend. Returns 0, or the number of the step that did not give what a client expects. An exception of the loader
// leaves the function.
int loaderHeaderAloneClient( bool useVmm, hipStream_t stream )
{
    hip_demand::Options options;
    options.backend             = useVmm ? hip_demand::Backend::Vmm : hip_demand::Backend::HardwareTextures;
    options.maxTextures         = 4;
    options.maxRequests         = 16;
    options.maxThreads          = 1;
    options.vmm.maxVirtualPages = 256;
    hip_demand::DemandTextureLoader loader( options );

    hip_demand::DeviceContextBlock block;
    loader.launchPrepare( stream, block );
    if( !hip_demand::matches( block, options.backend ) )
        return 1;
    // The launch of the client is here: its shaders sample through the block.
    if( hipStreamSynchronize( stream ) != hipSuccess )
        return 2;
    hip_demand::Ticket ticket = loader.processRequests( stream, block );
    ticket.wait();
    if( ticket.numTasksTotal() != 0 || ticket.numTasksRemaining() != 0 )
        return 3;

    const hip_demand::Statistics statistics = loader.getStatistics();
    if( statistics.numTextures != 0 || statistics.numFailedRequests != 0 )
        return 4;
    loader.unloadTexture( hip_demand::InvalidTextureId );
    loader.unloadAll();
    if( loader.isAborted() )
        return 5;

    // The end of a loader: each ticket is complete, and the stream is synchronized.
    if( hipStreamSynchronize( stream ) != hipSuccess )
        return 6;
    return 0;
}
