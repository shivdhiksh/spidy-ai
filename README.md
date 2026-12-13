# Spidy

**A voice-first AI companion for Windows, with an animated desktop pet, an Android app, and a coding agent in VS Code.**

Say **“Hey Spidy”** or type in the dashboard to open an app, find a file, start a coding task, or pick up a conversation. Spidy can stay in the tray while its pet roams the desktop.

[Quick start](#quick-start) · [What you can do](#what-you-can-do) · [Desktop pet](#desktop-pet) · [Companion apps](#companion-apps) · [Configuration and privacy](#configuration-and-privacy)

![Spidy desktop dashboard with red holographic eyes, voice and text controls, and the conversation panel](docs/media/desktop.png)

## What you can do

| Feature | Try it |
| --- | --- |
| Voice and chat | Say “Hey Spidy, open VS Code.” Say “Spidy stop” during playback or send a new message to interrupt a reply. |
| Windows tasks | Ask Spidy to open a website, find a file, set a timer, or show system information. |
| Screen and PDFs | Ask “What’s on my screen?” or right-click the pet and choose **Study a PDF**. |
| Coding | Open a trusted local folder in VS Code, then ask Spidy to edit files or run project checks. Review changes in VS Code’s diff view. |
| Memory | Say “Remember that I prefer concise replies,” then ask “What do you remember about me?” in a later session. |
| Desktop pet | Click the pet to open the dashboard or right-click it and choose **Games → Rock Paper Scissors**. The pet reacts to wins, losses, and ties. |

## Desktop pet

When the dashboard is hidden, Spidy’s animated pet can walk around your desktop, swing on webs, or settle into a web hammock. Click the pet to open the dashboard and watch it turn into the red holographic eyes.

| Control | What happens |
| --- | --- |
| **Left-click** | Open the desktop dashboard. |
| **Drag and release** | Move the pet or toss it across the screen. |
| **Right-click → Wave! / Swing on a web** | Trigger a pet animation. |
| **Right-click → Sit calm / Walk around** | Switch between sitting and roaming. |
| **Right-click → Study a PDF** | Choose a PDF and open Spidy to discuss it. |
| **Right-click → Games → Rock Paper Scissors** | Pick a move, wait for the reveal, and track wins and draws. Reset the score at any time between rounds. |

The pet reacts on the desktop after each round. Its win triggers a confetti dance, its loss brings dramatic tears, and a tie gets a confused wobble.

| Spidy wins | Spidy loses | Tie |
| --- | --- | --- |
| ![Pet surrounded by confetti with a victory dance caption](docs/media/pet-win.png) | ![Pet shedding cartoon tears after losing](docs/media/pet-loss.png) | ![Pet with floating question marks after a tie](docs/media/pet-tie.png) |

<img src="docs/media/pet-game.png" alt="Rock Paper Scissors with Spidy, showing move buttons and the scoreboard" width="420">

## Quick start

The screenshots and feature guide reflect ongoing development. For the published Android and cloud code, use the [development branch](https://github.com/shivdhiksh/spidy-ai/tree/perf/reduce-ram-usage).

You’ll need **Windows 10 or 11**, **Python 3.11+**, and Git. A microphone and speakers are needed for voice mode. Speech recognition supports CPU operation and can use compatible NVIDIA GPUs.

**1. Install dependencies** in PowerShell.

```powershell
git clone https://github.com/shivdhiksh/spidy-ai.git
cd spidy-ai
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

**2. Download the voice models.** The repository includes the custom wake-word models. The setup script downloads their dependencies, Whisper, and the offline Piper voice.

```powershell
.\.venv\Scripts\python.exe scripts/setup_models.py --wake-word
.\.venv\Scripts\python.exe scripts/setup_models.py --stt
.\.venv\Scripts\python.exe scripts/setup_models.py --tts --voice en_US-lessac-high
```

**3. Configure a model provider.** Copy the example environment file, then set `NVIDIA_API_KEY` and/or `OPENROUTER_API_KEY` for AI chat and coding tasks. Keep your keys in the ignored `.env` file.

```powershell
Copy-Item .env.example .env
```

**4. Launch Spidy.**

```powershell
.\.venv\Scripts\python.exe -m spidy.main
```

Use `--background` to start hidden, `--text-mode` to start in text mode, or `--quit` to stop a running instance. Use `--install-autostart` to start Spidy at Windows sign-in, and `--status-autostart` or `--uninstall-autostart` to manage that setting.

## Companion apps

| Component | What it adds | Setup |
| --- | --- | --- |
| **Spidy Phone** | Android chat and two-way in-app voice calls. Pair with the Windows app for access to desktop tasks. | [Android guide](https://github.com/shivdhiksh/spidy-ai/blob/perf/reduce-ram-usage/android/README.md) |
| **Spidy Cloud** | Optional Cloudflare deployment for phone chat and calls while the laptop is off, plus scheduled reminders and Google account integration. Windows actions require a running desktop instance. | [Cloud setup](https://github.com/shivdhiksh/spidy-ai/blob/perf/reduce-ram-usage/cloud/README.md) |
| **Spidy for VS Code** | A coding chat sidebar with native edits, diffs, and terminal output. It uses the local Spidy installation and its configured AI provider. | Development preview |

## Spidy Phone

Spidy Phone brings the companion to Android. Use **Home** for shortcuts, **Chat** for written requests, **Calls** for two-way voice conversations, and **Controls** for scheduled calls and email alerts. **Settings** groups connection details, voice preferences, notification permissions, and privacy controls.

| Phone conversation screen | Home and Settings design |
| --- | --- |
| <img src="docs/media/android-conversation.png" alt="Earlier Spidy Phone build showing the conversation screen, message box, and voice call button" width="250"> | <img src="docs/media/android-design.png" alt="Spidy Phone design preview showing the Home shortcuts and Settings categories" width="540"> |
| Screenshot from an earlier Android build. | Design preview of the newer layout. |

### Choose a connection

| | Private connection | Cloud connection |
| --- | --- | --- |
| **Setup** | Connect your phone and PC to the same Tailscale network, then pair them in Spidy. | Deploy the optional Cloudflare backend and point the phone app to your deployment. |
| **Chat and calls** | Handled by Spidy on your running Windows PC. | Cloud chat and calls can work when the PC is off. |
| **Windows actions** | Run on the connected PC. | Still require the Windows PC and desktop Spidy to be reachable. |
| **Gmail and Calendar** | Requires cloud setup. | Available after connecting your Google account to the cloud deployment. |

### Pair your phone with your PC

1. Build and install the Android app on Android 8.0 or later using the [Android setup guide](https://github.com/shivdhiksh/spidy-ai/blob/perf/reduce-ram-usage/android/README.md#first-connection).
2. Sign in to Tailscale on both devices and connect them to the same network.
3. In the desktop dashboard, select **Call my phone**. Enter the displayed connection address in Spidy Phone and tap **Connect**.
4. Select **Call my phone** again on Windows and enter the pairing key shown by the phone. Keep that key private.
5. Open the incoming call, tap **Answer**, and grant microphone access. You can also start a call from the phone’s **Calls** tab.

### Calls, reminders, and Google

- **Incoming calls.** Allow Android notifications to receive alerts while using other apps. Opening a call notification brings up the call screen, where you can answer or decline. Choose an available audio output from the in-call menu.
- **Scheduled calls.** With cloud mode configured, open **Controls → Scheduled calls** or ask Spidy to call at a specific time. For example, say “Call me tomorrow at 9 AM.”
- **Calendar and email.** Connect Google through Settings to ask about upcoming events or look up a specific email. Use **Controls → Email alerts** to manage proactive alerts separately from searches you ask for yourself.
- **Call voice.** Choose a voice in Settings. Cloud playback can use Natasha, and the Piper option requires the compatible Android voice engine.

Calls ring inside Spidy Phone over the internet. For cloud credentials, deployment steps, and Google permissions, see the [Spidy Cloud guide](https://github.com/shivdhiksh/spidy-ai/blob/perf/reduce-ram-usage/cloud/README.md).

## How Spidy works

1. The desktop wake-word detector listens for “Hey Spidy.” You can also use the dashboard or the default `Ctrl+Space` shortcut.
2. Whisper transcribes speech locally. Spidy routes the request to a desktop action or the configured AI provider.
3. The dashboard displays the response. Voice mode reads it aloud with Natasha, with Piper available offline.
4. The Android app connects to the desktop or your optional Cloudflare deployment. Cloud chat and calls can run independently, while Windows actions run on the laptop.

## Configuration and privacy

- **Voice.** Edit [Spidy’s configuration](config/spidy_config.yaml) to change wake sensitivity, enable or disable speaking interruptions, or choose a voice. The supplied configuration uses online Natasha speech with an offline Piper fallback. Wake-word detection and desktop speech recognition run locally.
- **AI providers.** AI requests use your configured provider. Screen questions can send a screenshot to the vision provider. Coding requests can send relevant project code and command output.
- **Memory.** Spidy stores personal memory in a local SQLite database. Cloud sync is available when configured.
- **Phone and Google data.** Cloud conversations and connected Gmail and Calendar lookups are processed by your configured deployment. See the [cloud guide](https://github.com/shivdhiksh/spidy-ai/blob/perf/reduce-ram-usage/cloud/README.md) for setup and access scopes.

If “Hey Spidy” doesn’t respond, check Windows microphone permissions and look for `[WAKE VERIFY]` in `%APPDATA%\Spidy\logs`. You can also open the dashboard and use the mic button or text input.

## Development

The Python application lives in `spidy/`. The Android app, Cloudflare Worker, and VS Code extension live in `android/`, `cloud/`, and `vscode-extension/`.

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest tests/unit -q
```

MIT © Shiva
