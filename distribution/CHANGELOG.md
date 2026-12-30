# Changelog — ConvFormer-Nano

## v1.0.0-rc (Release Candidate — Phase 11E)

- Prepared controlled offline release directory, complete 3,768-file SHA-256 inventory, third-party license inventory, model card, SourceForge description, and release metadata.
- Built branded NSIS 3.13 offline Windows x64 installer (`ConvFormer-Nano-Setup-v1.0.0-x64.exe`, `345.59 MiB`, `/SOLID lzma` 64 MB) with per-user install, upgrade/downgrade protection, and safe manifest-based uninstall (Phase 11C).
- Packaged standalone PyInstaller one-directory distribution (`dist/ConvFormer-Nano/`, `1,006.19 MiB`, `3,768` files) with Lynx icon and honest version metadata (Phase 11B).
- Applied Lynx branding and GitHub-dark monochrome UI theme; added PyWebView / Edge WebView2 desktop shell, splash screen, single-instance lock, owned server lifecycle, and `%LOCALAPPDATA%\ConvFormer-Nano\` user data separation (Phase 11A).
- Verified offline CPU inference, evidence data-URI rendering, explicit two-step PDF reporting, release integrity checks, and versioned `phase8b_v1` ONNX parity gates (Phases 8A–10B).
