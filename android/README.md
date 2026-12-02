# SPIDY Phone 0.5

Chat message bubbles use an explicit width based on the conversation viewport,
so nested wrap-content layouts cannot collapse them into unreadable strips.
Existing stored conversations are retained and rendered with the corrected width.

Opening the incoming notification, touching the incoming app screen, or pressing
a volume button on that screen silences the ringtone while the call still waits
for Answer. A Silence action is also available in the incoming notification
while using other apps. Silencing does not answer or decline the call and never
mutes the connected microphone. The next incoming call rings normally.

Tapping an incoming notification, including its Open call button, opens an
incoming-call screen. The microphone is activated only after pressing Answer
inside the app. The dashboard uses a compact welcome panel and coding shortcuts.
Your bundled Spider-Man ringtone and pairing survive this update.

Local Windows work is enabled by the owner's policy in
`%APPDATA%/Spidy/control_policy.json`. Recognized termination requests are
blocked in the Brain, planner execution, permission checks and desktop tools.
Windows account permissions and UAC still apply. File repairs require the
source path, save a backup, and check Python/JSON/JavaScript syntax when available.
Syntax checks do not prove that every application feature works; run the
project's tests for that. Website builds write real files and report failures
instead of claiming success for an empty model response or invalid project plan.

Native Android app with Chat, Calls and Connection tabs, a conversation menu,
saved local messages, typed replies, call transcripts, mute, speaker/earpiece,
and call history. Incoming calls use the bundled `spidy_ringtone.mp3` only;
the phone's system ringtone is never modified.

A foreground service keeps the private connection running when the screen is
closed or another app is open. Allow notifications for incoming call alerts,
and microphone access when answering or starting a call. Calls speak a greeting
immediately, then use automatic speech turns. Wait for Spidy to finish before
speaking again; simultaneous talk-over is not supported. Android force-stop,
reboots, and manufacturer battery restrictions can stop the service. Reopen
the app after a reboot/force-stop; allow background battery use if needed.

The phone call button uses Tailscale for private signaling and voice turns.
After you answer, SPIDY Phone captures short speech turns, sends 16 kHz mono
audio over the tailnet, and plays Spidy's locally synthesized reply. The phone
keeps the microphone off while Spidy is answering, then listens again.

## First connection

1. Install Tailscale on the desktop and phone. Sign both devices into the same
   personal tailnet and leave Tailscale connected.
2. Build and install `app/build/outputs/apk/debug/app-debug.apk` on Android.
3. On the desktop, click **Call my phone**. SPIDY starts a local HTTP service
   bound only to the laptop's Tailscale IPv4 address and displays the address.
4. Copy that `http://100.x.x.x:port` address into SPIDY Phone and tap **Connect**.
5. Click **Call my phone** again on the desktop and enter the 32-character
   pairing key shown by the phone. Spidy rings the phone.
6. Answer, allow microphone access, and listen for Spidy's greeting. Speak
   normally and pause after each turn. You can also start calls from the phone's
   Calls tab. Tap **End call** when finished.

The pairing key is generated on the phone and stays in its private app storage.
The desktop relay binds only to the laptop's Tailscale IPv4 address, not its
ordinary LAN or public interfaces. Tailscale encrypts traffic between devices,
and the relay also requires the phone's bearer key on its call endpoints. The
bridge uses port 47831. The laptop saves its pairing key using Windows DPAPI
encryption and starts the bridge again when the dashboard starts. Pairing is
preserved across app updates; normal desktop restarts do not require a new
address. Stopping SPIDY closes the private bridge. The laptop must stay awake,
online, and running Spidy to answer calls.

Speech recognition and speech synthesis run on the laptop with Spidy's existing
local Whisper and Piper models. Piper is explicitly selected for phone calls,
even when the desktop voice uses an online provider. Tailscale supplies the
encrypted device connection and may relay packets when a direct link cannot
be established. No additional paid speech or calling service is used. Spidy's response
still uses the AI provider already configured in the desktop app.

## Low memory build

Set `ANDROID_HOME` to your local SDK and run:

    .\gradlew.bat assembleDebug --no-daemon --max-workers=1 -Dorg.gradle.jvmargs=-Xmx512m

No emulator is needed to build the APK. Install over 0.2 without uninstalling
to retain the pairing key and address. Update a previous random port to 47831
once after installing 0.3.

## Checks

`python -m pytest tests/unit/test_phone_conversation.py` checks the private
protocol, incoming/outgoing call lifecycle, input validation, PCM/WAV contract,
silent recognition errors, local speaker suppression and encrypted pairing.
`python scripts/verify_phone_audio.py` runs actual local synthesis, recognition,
Brain processing and response synthesis with a safe creator question. It does
not call an AI or speech API or use the laptop microphone. Its saved reply and
transcript are in `android/qa/`.
