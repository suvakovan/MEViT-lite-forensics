# Third-Party Notices & License Review — ConvFormer-Nano v1.0.0

**Review Status: `INCOMPLETE` — unresolved redistribution blockers must be cleared before any public release.**

## Original Application License

- **ConvFormer-Nano application source & weights:** **PENDING** — no authorized open-source or commercial license (MIT, Apache, GPL, etc.) has been selected or granted yet.

## Runtime & Build Component Inventory (Inspected from Desktop Build Environment)

| Component | Version | Declared License (metadata) | Notes |
| --- | --- | --- | --- |
| Python Runtime | `3.12.10` | PSF-2.0 | Preserve PSF notice |
| PyInstaller | `6.22.3` | GPL-2.0-or-later w/ bootloader exception | Build tool; bootloader exception permits distributing frozen apps |
| NSIS | `3.13` | zlib/libpng | Installer build tool |
| Streamlit | `1.60.0` | Apache-2.0 | Preserve NOTICE/LICENSE |
| PyWebView | `6.2.1` | BSD-3-Clause | Preserve notice |
| pythonnet | `3.2.1` | MIT | Preserve notice |
| clr-loader | `0.3.1` | **UNSPECIFIED in metadata** | Manual upstream verification required |
| ONNX Runtime | `1.21.1` | MIT | CPU build only |
| opencv-contrib-python | `4.11.0.86` | Apache-2.0 | Check bundled contrib modules |
| MediaPipe | `0.10.21` | Apache-2.0 | Preserve NOTICE |
| NumPy | `1.26.4` | BSD-3-Clause | Preserve notice |
| Pillow | `12.3.0` | MIT-CMU | Preserve notice |
| ReportLab | `4.5.1` | BSD | Preserve `license.txt` |
| ExifRead | `3.5.1` | BSD (Gene Cash) | Verify exact text |
| Starlette | `1.3.1` | BSD-3-Clause | Preserve notice |
| Uvicorn | `0.58.0` | BSD-3-Clause | Preserve notice |
| AnyIO | `4.17.0` | MIT | Preserve notice |
| Protobuf | `4.25.9` | BSD-3-Clause | Preserve notice |
| PyArrow | `24.0.0` | Apache-2.0 | Preserve NOTICE |
| pandas | `3.0.6` | BSD-3-Clause | Preserve notice |
| altair | `6.4.0` | BSD-3-Clause | Preserve notice |
| pydeck | `0.9.4` | Apache-2.0 | Preserve NOTICE |
| requests | `2.34.2` | Apache-2.0 | Preserve NOTICE |
| certifi | `2026.11.20` | **MPL-2.0** | Preserve Mozilla CA bundle license notice |
| scipy | `1.17.1` | BSD-3-Clause | Preserve notice |
| matplotlib | `3.11.2` | Matplotlib License (PSF-based) | Preserve notice |
| jax / jaxlib | `0.7.1` | Apache-2.0 | Preserve NOTICE |
| sounddevice | `0.5.6` | MIT | Preserve notice |
| sentencepiece | `0.2.3` | Apache-2.0 | Preserve NOTICE |
| sympy | `1.14.0` | BSD | Preserve notice |
| humanfriendly / coloredlogs | `10.1` / `15.0.2` | MIT | Preserve notice |
| pyreadline3 | `5.0.5` | BSD-3-Clause | Preserve notice |
| **PyAV** | `16.1.0` | BSD-3-Clause | **Bundles FFmpeg native DLLs (see critical blocker below)** |

## Unresolved Redistribution Blockers (MUST Resolve Before Public Release)

1. **Bundled FFmpeg / GPL Codec DLLs inside `av.libs/` (CRITICAL):**
   The PyAV `16.1.0` Windows wheel inside `_internal/av.libs/` bundles **`libx264-165` (GPL-2.0+)**, **`libx265` (GPL-2.0+)**, **`avcodec-62` / `avformat-62` / `avfilter-11` / `avdevice-62` / `avutil-60`**, and **`libopencore-amrnb` / `libopencore-amrwb` (Apache-2.0)** alongside `libopenh264`, `libaom`, `libSvtAv1Enc`, `libdav1d`, `libvpx`, `libopus`, `libmp3lame`, `libvorbis`, `libwebp`, and MinGW runtime DLLs (`libstdc++-6`, `libgcc_s_seh-1`, `libwinpthread-1`). Distributing GPL-linked codecs imposes copyleft source-offer obligations and potential GPLv2/Apache-2.0 compatibility conflicts unless replaced with an LGPL-only FFmpeg build or fully compliant licensing/source distribution.
2. **Training Dataset Redistribution Terms (CRITICAL):**
   The model was trained on FaceForensics++ (`FF++`) crops plus synthetic AI-generated face crops (`FLUX.1`, `SDXL`). Research access terms for FF++ **do not automatically grant commercial or public model-weight redistribution rights**. Written verification of dataset terms is required prior to public distribution.
3. **Missing License Metadata:** `clr-loader` (`0.3.1`) metadata does not declare a license string and requires upstream verification.
4. **ConvFormer-Nano License Decision:** Project owner has not yet selected an authorized license for original code and model weights.
5. **Code Signing:** Installer is unsigned.
