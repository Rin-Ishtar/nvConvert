# Third-party notices

This file documents third-party components used by nvConvert. It is not a
license for nvConvert's own source code.

Third-party components are not relicensed by the project license in `LICENSE`.

The Windows package includes the `copyright` files installed by vcpkg for the
exact FFmpeg build and its transitive dependencies under `licenses/<package>/`.
Those files contain the applicable notices and license terms; retain them when
redistributing the package.

- **FFmpeg** is provided under LGPL 2.1 or later for the configured build.
  The current vcpkg manifest does not enable FFmpeg's GPL feature. See
  <https://ffmpeg.org/legal.html> and the packaged `licenses/ffmpeg/copyright`.
- **OpenH264** is a transitive FFmpeg dependency, licensed under BSD-2-Clause.
  Copyright (c) 2013, Cisco Systems. See the packaged
  `licenses/openh264/copyright`.
- **NVIDIA CUDA Toolkit** and the **NVIDIA Video Effects SDK** are governed by
  NVIDIA's separate license terms, not this project's license. They are not
  included as runtime files in the CI package. Builds using the Video Effects
  SDK also link NVIDIA-provided proxy source; check the SDK license before
  redistributing those builds. See <https://docs.nvidia.com/cuda/eula/index.html>
  and the license files supplied with the SDK.
