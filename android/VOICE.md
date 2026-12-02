# Original Spidy phone voice

SPIDY Phone 0.7 can use the earlier laptop phone-call voice, **Piper
en_US-lessac-high**, on Android. No cloud TTS key or laptop is required for playback.
The desktop's separately configured custom ElevenLabs Gwen voice is not this voice.

Install `spidy-original-piper-voice.apk`, then in SPIDY Phone select
**Controls > Choose call voice > Original Spidy phone voice · Piper**.
This selects the engine for Spidy only; it does not change Android's global voice.
The engine may take longer to load on the first call. Android system voice remains
an explicit alternative.

This unmodified ARM64 APK is the official Sherpa-ONNX project's prebuilt Piper
Lessac High TTS engine, version 1.12.22. Its installed application name is
**TTS Engine: Next-gen Kaldi**, package `com.k2fsa.sherpa.onnx.tts.engine`.
It is a separate app containing the offline voice model, about 124 MiB.

Official listing: https://k2-fsa.github.io/sherpa/onnx/tts/apk-engine.html

Original download:
https://huggingface.co/csukuangfj/sherpa-onnx-apk/resolve/main/tts-engine-new/1.12.22/sherpa-onnx-1.12.22-arm64-v8a-en-tts-engine-vits-piper-en_US-lessac-high.apk

Downloaded APK SHA-256:
`248c6702b52d0161e0742cd5d5799b3bcf106c99e4d7023a542f385a143fa5e9`

Sherpa-ONNX code is Apache-2.0. Voice models have their own licenses; see the
project's official listing and the Piper model card before redistribution.
The APK is kept as a local installation artifact and excluded from Git.
