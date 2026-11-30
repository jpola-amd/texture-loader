#pragma once
#include <cstddef>

namespace hip_demand::vmm {

// The code object of VmmTextureLoaderKernels.hip, for each GPU architecture of the build.
// The build writes the definition into the build folder with cmake/EmbedCodeObject.cmake.
// The loader reads its kernels from this array only. It reads no code object file.
extern const unsigned char kernelsCodeObject[];
extern const std::size_t   kernelsCodeObjectSize;

}  // namespace hip_demand::vmm
