---
paths:
  - "include/ImageSource/**"
  - "src/ImageSource/**"
  - "src/DemandLoading/Internal/ImageData.h"
  - "src/DemandLoading/stb_image_impl.cpp"
  - "docs/ImageSource.md"
---
# Image sources

The loader reads every image through `hip_demand::ImageSource` (`include/ImageSource/ImageSource.h`).
The comments of that header and `docs/ImageSource.md` are the contract: which backend calls which
function, from which thread, and what a failed read means. Keep both true in the same slice as the
code.

## Rules

- The hardware backend calls `readMipLevel()`; the VMM backend calls `readTile()` and
  `readMipTail()`. No backend builds a mip level: a texture has the levels of its source.
  `createMipMapImageSource()` builds a chain only when the client asks for it.
- Each function of a source is safe to call from several threads at once. A change of who calls
  what, or on which thread, changes the header comment and the "Threads" part of
  `docs/ImageSource.md`.
- A read that fails (the function returns false or throws) does not throw out of the loader. What
  failed reads as zero and is resident; `Statistics::numFailedReads` counts it, and the log has it
  one time per texture. A source that does not open: see the backend table of `README.md`.
- Keep coordinate, channel format, color space (sRGB) and authored mip semantics
  (`.claude/rules/hip.instructions.md` "Sampling semantics").
- Sizes, channel counts and level counts from a file or a source are untrusted. Compute byte sizes
  in 64 bits and reject an overflow before an allocation (`security-reviewer` trigger).
- `STB_IMAGE_IMPLEMENTATION` is defined only in `src/DemandLoading/stb_image_impl.cpp`.

## Build configurations

- stb is always in the build; OpenImageIO only with `USE_OIIO=ON` (`OIIOReader`). A change here
  builds and tests both: the default (stb only) and `USE_OIIO=ON`. `OIIOReaderTests.cpp` builds
  only with OpenImageIO.
- If OpenImageIO is not available on the machine, say "not verified with USE_OIIO=ON".

## Tests

`ImageSourceAdapterTests`, `TextureLevelsTests`, `OIIOReaderTests` (in `texture_loader_tests`)
and `ImageDataTests` (in `image_data_tests`). A failed read is tested with a source that returns
false and with one that throws, in both backends.
