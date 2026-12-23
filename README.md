# Local Typeless

**100% on-device, Typeless-style voice dictation & spoken-text cleanup for iPhone — powered by `Qwen3-ASR-1.7B` and `Qwen3.5-0.8B-Base` running directly on the Apple Neural Engine (ANE).**

**100% 本地端运行的 iPhone Typeless 风格语音输入与口语整理工具 —— 基于 `Qwen3-ASR-1.7B` + `Qwen3.5-0.8B-Base`，全程在 Apple 神经引擎（ANE）上离线推理，提供轻量未签名 IPA 供自签安装。**

---

## Highlights · 核心特性

- **Dual-Model ANE Pipeline / 双模型全 ANE 流水线** — Streaming `Qwen3-ASR-1.7B` transcription + `Qwen3.5-0.8B-Base` spoken cleanup (removes fillers, repeats, and self-corrections; normalizes numbers). Zero cloud calls, zero audio upload.
- **Fast & Low-Power / 低延迟低功耗** — ~201 ms ASR + ~64 ms Tidy (59–103 ms), **0.28 s** end-of-speech lag, and **63% lower cleanup energy** vs MLX GPU on iPhone 17 Pro Max.
- **Typeless Keyboard + Warm Background Session / 自定义键盘 + 后台常驻热会话** — Custom lightweight UIKit keyboard extension (<15 MB footprint) communicates with the host app over App Group + Darwin notifications. Once warm, tapping the mic transcribes & inserts text **without leaving your current app**.
- **Raw vs Tidied Diff & Word Alternatives / 原文对照与候选词一键替换** — Compare raw vs cleaned output and tap uncertain words to swap zero-cost top-K alternatives.
- **Dynamic Island, Lock Screen & Action Button / 灵动岛、锁屏实时活动与操作按钮** — Local-only `ActivityKit` Live Activity (no APNs needed) + `AppIntents` Shortcuts for Action Button / Back Tap.
- **Bilingual Few-Shot Presets / 中英双语整理预设** — Built-in English Clean, 中英混说, 中文整理, 简洁书面, and Passthrough presets with cached prompt prefixes, plus custom prompt & hotwords support.
- **Tiny Unsigned IPA + In-App Model Store / 轻量 IPA + 应用内断点续传模型管理** — Models (~3.00 GiB / 3.22 GB) are **not** bundled in the IPA. Download in-app with resume, streaming SHA-256 verification, and `hf-mirror.com` mirror switching.
- **Graceful Sideload Fallbacks / 自签兼容与优雅降级** — Dynamic `embedded.mobileprovision` App Group discovery, 3-target free-Apple-ID limit compatibility, ASR-only low-memory mode, and standalone in-app copy/share fallback when Full Access or extensions are disabled.

---

## Architecture · 架构设计

iOS restricts custom keyboard extensions to **~48–65 MB** of memory and forbids microphone access, and kills background GPU jobs after **~15 s**. Local Typeless keeps both ANE models inside the companion host app, using silent background audio (`UIBackgroundModes: audio`) so ANE inference keeps running even with the screen locked.

```mermaid
flowchart TD
    subgraph KB["LocalTypelessKeyboard.appex (UIKit, thin IPC)"]
        KBtn["Mic Pill / Status Bar"]
        KProxy["textDocumentProxy.insertText()"]
    end

    subgraph WG["LocalTypelessWidgets.appex (ActivityKit)"]
        LA["Dynamic Island & Lock Screen Live Activity"]
    end

    subgraph IPC["Shared App Group + Darwin Notifications"]
        AG["Dynamic App Group Container (state.json / command.json)"]
        DN["CFNotificationCenterGetDarwinNotifyCenter"]
    end

    subgraph APP["LocalTypeless.app (Host App, ANE Engine)"]
        Mic["AVAudioEngine (16 kHz) + Silent Audio Keep-Alive"]
        Mel["Accelerate Slaney Log-Mel (8 s window)"]
        Enc["Qwen3-ASR-1.7B Encoder (Core ML FP16, ANE)"]
        Dec["Qwen3-ASR-1.7B Decoder (Core AI 4-bit LUT, ANE)"]
        Tidy["Qwen3.5-0.8B-Base Tree Tidy (Core AI 4-bit LUT, ANE)"]
        Store["ModelDownloader (HF / hf-mirror.com, Resume + SHA-256)"]
        Intents["AppIntents (Action Button / Shortcuts)"]
    end

    KBtn -- "Cold: localtypeless://dictate" --> APP
    KBtn -- "Warm: command + notify" --> IPC
    Intents --> APP
    IPC --> APP
    Mic --> Mel --> Enc --> Dec --> Tidy
    Tidy -- "streamed text + alternatives" --> IPC
    IPC --> KProxy
    APP -- "local Activity.update()" --> LA
```

**Targets (3 App IDs total — fits Free Apple ID limits / 共 3 个 App ID，兼容免费 Apple ID):**
1. `LocalTypeless` (`com.localtypeless.app`) — Main app, Core AI / Core ML inference, microphone, model downloader, App Intents.
2. `LocalTypelessKeyboard` (`com.localtypeless.app.keyboard`) — Custom keyboard extension (depends on `LocalTypelessIPC` **only**; zero ML/audio frameworks).
3. `LocalTypelessWidgets` (`com.localtypeless.app.widgets`) — Local Live Activity / Dynamic Island extension (depends on `LocalTypelessIPC` **only**).

---

## Performance Benchmarks · 实测性能参考

Numbers below are measured by Luoke Labs on **iPhone 17 Pro Max (A19 Pro, 12 GB RAM, iOS 27.3.0 / 27.2.1)** using the same pre-converted 4-bit models and public Core AI / Core ML APIs:

- Source blogs:
  - LN-0012 (ASR + Tidy ANE vs GPU): [English](https://luoke.ai/blog/iphone-asr-tidy-ane-vs-gpu) · [中文](https://luoke.ai/zh/blog/iphone-asr-tidy-ane-vs-gpu)
  - LN-0008 (Qwen3-ASR-1.7B ANE): [English](https://luoke.ai/blog/qwen3-asr-ane-mac-iphone) · [中文](https://luoke.ai/zh/blog/qwen3-asr-ane-mac-iphone)

### Qwen3.5-0.8B Cleanup Ablation (4 EN clips, 9-run median)

| Tier | ANE (Core AI tree) | GPU (MLX Swift) | ANE vs GPU |
|---|---:|---:|---|
| Baseline (plain greedy) | 214–269 ms (mean 248.1) | 292–322 ms (mean 306.2) | 16–27% faster |
| Transcript-suffix draft | 171–217 ms (mean 183.1) | 281–316 ms (mean 292.7) | 31–40% faster |
| 386-token prefix cache | 101–156 ms (mean 134.9) | 121–191 ms (mean 164.4) | 17–19% faster |
| **Draft + prefix cache** | **59–103 ms (mean 70.0)** | 126–175 ms (mean 147.4) | **1.7–2.5× faster** |
| Sustained 60 s unplugged | **852/min · 0.48 J/run** | 356/min · 1.31 J/run | **−63% energy** |

### Live E2E Streaming (24 clips / 151.5 s audio, ~0.3 s refresh, 24/24 exact)

| Config | ASR mean / p90 | Tidy mean / p90 | Post-speech lag | Gross power | Energy / clip | Mem steady / peak | CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full ANE (ASR + 0.8B)** | **201 / 348 ms** | **64 / 88 ms** | **0.28 s** | **5.62 W** | **40.0 J** | **2.40 / 2.57 GB** | **0.09 cores** |
| Half-ANE (ASR ANE + 0.8B GPU) | 209 / 342 ms | 106 / 141 ms | 0.47 s | 7.08 W | 52.4 J | 2.5 / 3.2 GB | — |
| Full GPU (paired w/ Full ANE) | 305 / 459 ms | 112 / 162 ms | 0.55 s | 8.39 W | 64.8 J | 1.95 / 2.54 GB | 0.35 cores |

- **Lock-screen background test (LN-0008):** With silent audio keep-alive (`UIBackgroundModes: audio`), **ANE keeps running uninterrupted** (90 s, 21/21 exact). MLX GPU is killed by iOS after **~15 s**.
- **First-run AOT compile time:** ASR decoder **~31.4 s** (warm reload **0.36 s**); Qwen3.5-0.8B tree **~88.1 s** (warm reload **77.2 ms**).

> Note: Upstream LN-0012 benchmarked spoken cleanup on short English clips. This app includes Chinese & bilingual few-shot prompt presets (the underlying 4-bit weights were GPTQ-calibrated on both EN and ZH data), and automatically normalizes full-width CJK punctuation to ASCII when the transcript has no CJK characters to avoid 4-bit punctuation drift.

---

## Requirements · 设备与系统要求

| Item | Requirement |
|---|---|
| Device / 机型 | **iPhone with A17 Pro or newer** (iPhone 15 Pro+, 16/17 series; tested upstream on A19 Pro 12 GB) |
| OS / 系统 | **iOS 27.0 or later** (Apple `CoreAI.framework` starts at iOS 27.0) |
| RAM / 内存 | **8 GB+** required; **12 GB** recommended for concurrent ASR + Tidy (8 GB devices can toggle **ASR-Only Mode** if needed) |
| Storage / 存储空间 | **≥15 GB free advised** (~3.00 GiB / 3.22 GB models + Core AI compilation cache; Core AI may evict cache when free space drops below ~15 GB) |
| Build (from source) | macOS 27+, **Xcode 27+**, `xcodegen` |

> Desktop testing note: Upstream reports that **M3 Pro** rejects Qwen3.5-0.8B's 6144-group DeltaNet `conv1d` on ANE (compiler limit 4096). A19 Pro and M6 work natively on ANE.

---

## Sideloading Guide · 自签安装指南

Download the latest `LocalTypeless-<version>-unsigned.ipa` (and `.sha256`) from [GitHub Releases](https://github.com/hyc1743/local-typeless/releases) or GitHub Actions artifacts.

Verify checksum (optional / 校验完整性):
```bash
shasum -a 256 -c LocalTypeless-0.1.1-unsigned.ipa.sha256
```

### Supported Installers · 支持的安装方式

| Tool | Free Apple ID | Extensions (Keyboard + Widget) | `increased-memory-limit` | Notes |
|---|:---:|---|---|---|
| **SideStore** | ✅ (7-day refresh) | Choose **Keep App Extensions** | Usually stripped | Uses only 3 App IDs (fits 10 App IDs / 7 days & 3-app cap). |
| **AltStore** | ✅ (7-day refresh) | Choose **Keep App Extensions** | Usually stripped | Rewrites App Group automatically; handled dynamically at runtime. |
| **Feather** | Paid cert / P12 | Preserved | Depends on profile | Ideal with paid/ad-hoc distribution certs. |
| **Sideloadly** | ✅ (7-day refresh) | Preserved when enabled | Usually stripped | Check "Remove limitations" / extension options as needed. |
| **TrollStore** | Permanent (no cert) | Preserved | **Preserved** (ad-hoc embedded) | Release IPA is ad-hoc signed with `entitlements` embedded specifically for TrollStore! |
| **Xcode** | ✅ (Personal Team) | Preserved | Optional | Open generated `.xcodeproj`, pick your Team & Bundle ID prefix, Run. |

### Important Sideload Notes · 自签必读事项

1. **3-Target Free Apple ID Compatibility / 免费 Apple ID 兼容性:**
   The IPA contains **exactly 3 targets** (`LocalTypeless` + `LocalTypelessKeyboard` + `LocalTypelessWidgets`), consuming **3 App IDs**. Enable **Developer Mode** on iOS before launching a sideloaded app.
2. **Dynamic App Group Resolution / 动态 App Group 解析:**
   SideStore/AltStore rewrite or strip `group.com.localtypeless.shared` when re-signing with a personal Team. At runtime, Local Typeless parses `embedded.mobileprovision` via public Foundation APIs to discover the active App Group ID automatically. Check **Settings → Signing & Diagnostics** to verify the resolved Group ID and available RAM.
3. **Allow Full Access / 开启「允许完全访问」:**
   After enabling the keyboard in **iOS Settings → General → Keyboard → Keyboards → Local Typeless**, toggle **Allow Full Access**. iOS requires Full Access for the keyboard extension to communicate with the host app over the shared App Group. Audio never leaves your device.
   - If you prefer **not** to enable Full Access (or stripped extensions during sideloading), **standalone in-app dictation** (with auto-copy) and **Action Button / Shortcuts** still work 100%.
4. **Memory Entitlement (`increased-memory-limit`):**
   Included on the main app for TrollStore and paid developer certificates (~6 GB ceiling on 12 GB iPhones). On free Apple IDs where this entitlement is dropped, the default ~3.4 GB limit on 12 GB devices still fits Full ANE (**2.40 GB steady / 2.57 GB peak**). On 8 GB devices or tight memory, turn on **ASR-Only Mode** in Settings (~1.8 GB).
5. **Warm Session Tip ("Skip App Switching" / 后台常驻免跳转技巧):**
   - First tap on the keyboard mic opens the host app once to start the audio session + silent keep-alive + Dynamic Island Live Activity.
   - Swipe back (or tap the top-left return pill). While the keyboard status dot is **emerald (warm)**, subsequent taps start/stop dictation and insert text **without switching apps**!
   - Adjust the **Warm Session Idle Timeout** (5 / 15 / 30 / 60 min) in Settings to balance responsiveness and battery.
6. **Live Activities:**
   Uses **local-only** `ActivityKit` updates (no APNs push entitlements required), so it works on free Apple IDs too.
7. **First Compile `nilError` Recovery:**
   If Core AI compilation fails after low disk space or reinstall with `nilError`, tap **Models → Clear Core AI Cache** and retry once (make sure ≥15 GB is free).

---

## Models & `hf-mirror.com` · 模型下载与镜像加速

Both pre-converted model repos are **public, non-gated, and Apache-2.0 licensed**. Combined download size: **`3,219,669,520` bytes (2.999 GiB / 3.220 GB)**.

| Model | Hugging Face Repo | Size | Files |
|---|---|---:|---:|
| Speech Recognition (ASR) | [`luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE`](https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE) | 2.144 GiB (2.302 GB) | 33 |
| Spoken Cleanup (Tidy) | [`luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE`](https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE) | 0.855 GiB (0.918 GB) | 23 |

- Open the **Models** tab inside the app to download both models directly with **HTTP Range resume** and streaming **SHA-256 verification** (excluded from iCloud backup).
- **China Mainland / 国内网络加速:** In the **Models** tab, switch the download source from `https://huggingface.co` to **`https://hf-mirror.com`** (or enter any compatible custom mirror URL).
- On first launch after downloading, allow ~31 s (ASR) + ~88 s (Tidy) for one-time Core AI ANE compilation. Subsequent warm loads take <0.5 s.

---

## Build from Source · 从源码构建

### Prerequisites

- macOS 27.0+ with **Xcode 27.0+** (iOS 27 SDK)
- [`xcodegen`](https://github.com/yonaskolb/XcodeGen) (`brew install xcodegen`)

### Local Commands

```bash
# 1. Generate Xcode project
xcodegen generate --spec project.yml

# 2. Run Swift package unit tests
(cd Packages/LocalTypelessCore && xcodebuild test -scheme LocalTypelessCore -destination 'platform=macOS' CODE_SIGNING_ALLOWED=NO)

# 3. Archive unsigned Release build (iphoneos arm64)
xcodebuild archive \
  -project LocalTypeless.xcodeproj \
  -scheme LocalTypeless \
  -configuration Release \
  -sdk iphoneos \
  -destination 'generic/platform=iOS' \
  -archivePath build/LocalTypeless.xcarchive \
  ARCHS=arm64 ONLY_ACTIVE_ARCH=NO \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" DEVELOPMENT_TEAM=""

# 4. Package & verify deterministic IPA (ad-hoc signed w/ entitlements embedded; add --no-adhoc-sign to skip)
./scripts/package_ipa.sh \
  --app build/LocalTypeless.xcarchive/Products/Applications/LocalTypeless.app \
  --version 0.1.1 \
  --out-dir build
```

### GitHub Actions CI

[`.github/workflows/ios-release.yml`](.github/workflows/ios-release.yml) builds on the GitHub-hosted **`xcode-27`** (`arm64`, macOS 27) runner:
- Push to `main` / PRs: generates project, runs `LocalTypelessCoreTests`, archives unsigned Release build, verifies `Info.plist` / extensions / `otool -L` via `scripts/package_ipa.sh`, uploads `.ipa` + `.sha256` artifact.
- Push tag `v*` or manual `workflow_dispatch` with `release_tag`: also publishes a GitHub Release with the `.ipa` and checksum.

---

## Privacy & License · 隐私与开源协议

- **100% On-Device:** All recording, transcription, spoken cleanup, and dictation history stay locally on your iPhone. Network access is used **only** when you explicitly download models from Hugging Face (or your configured mirror).
- **License:** Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Clean-Room Notice:** **No source code was copied, vendored, or derived from `luokelabs/roundtable-demo`** (which carries no open-source license and is marked for internal use only). This project is an independent clean-room Swift implementation informed by the Apache-2.0 Python specifications in [`luokelabs/qwen3-asr-ane`](https://github.com/luokelabs/qwen3-asr-ane) and [`luokelabs/qwen3.5-0.8b-ane`](https://github.com/luokelabs/qwen3.5-0.8b-ane), plus the MIT-licensed public `CoreAI` bridge pattern from [`Anemll/anemll-forge`](https://github.com/Anemll/anemll-forge).
