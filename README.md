# nvConvert

nvConvert allows you to process videos offline by leveraging the NVIDIA Video Effects SDK. You can use VSR for
upscaling, VFG for frame interpolation, or TrueHDR to convert SDR video into HDR video. Check the
[NVIDIA Video Effects documentation](https://docs.nvidia.com/maxine/vfx/latest/index.html)
for supported GPUs and SDK requirements.

## Setup

Prepare the Release build along with the Video Effects SDK libraries from NVIDIA NGC. Keep the required runtime DLLs
beside `nvConvert.exe`, the release directory should look
roughly like this:

```text
nvConvert/
├── cudart64_12.dll
├── nvConvert.exe
├── NVCVImage.dll
├── nvngx_truehdr.dll
├── nvngx_vsr.dll
├── nvngxruntime.dll
├── nvVFXTrueHDR.dll
├── nvVFXVideoFrameGeneration.dll
├── nvVFXVideoSuperRes.dll
├── nvVideoEffects.dll
└── ...
```

The exact DLLs depend on the SDK version and the effects you plan to
use. For a source build, extract the SDK into `VideoFX/` at the repository root,
or set `VFXSDK_ROOT` to its location.

## Usage

```shell
# Upscale a video to 1440p
nvConvert input.mp4 output.mp4 --vsr -scale 1440p

# Generate frames and convert the result to HDR
nvConvert input.mp4 output.mp4 --vfg --hdr
```

When you enable multiple effects, nvConvert applies them in its built-in
priority order. Run `nvConvert --help` to see all available options.

## Copyright

Copyright (c) 2026 Rin-Ishtar. The project source is licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Third-party components retain
their own licenses, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Maintained by Rin-Ishtar with assistance from GitHub Copilot.
