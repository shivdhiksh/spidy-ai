<div align="center">

# Spidy

**A Windows AI companion you can talk to, a desktop pet you can play with, and an Android app you can call.**

[Windows dashboard](#windows-dashboard) · [Build a project](#build-a-project-with-spidy) · [Desktop pet](#desktop-pet) · [Spidy Phone](#spidy-phone) · [Get started](#quick-start)

Windows 10/11 · Python 3.11+ · Android 8+ · MIT

</div>

## Windows dashboard

[![Spidy's current Windows dashboard with red holographic eyes, voice controls, and a conversation panel](./docs/media/windows-dashboard.png)](./docs/media/windows-dashboard.png)

*Current development build of the Windows dashboard, shown with a sample conversation.*

Open an app, find a project folder, ask about a PDF, or start a voice conversation with **“Hey Spidy.”** When you close the dashboard, the pet can roam your desktop. On Android, you can message Spidy or call her through the companion app.

## What you can do

| Task | Try asking |
| --- | --- |
| Open apps and websites | “Open VS Code and YouTube.” |
| Find local files | “Find my Birthday project.” |
| Get help with a PDF | Choose **Study a PDF** from the pet menu, then ask “What are the main points?” |
| Ask about the screen | “What’s on my screen?” |
| Work on a project | Open a trusted folder in VS Code and ask for an edit or a project check. Review changes in the diff view. |
| Save a preference | “Remember that I prefer concise replies.” |
| Set a timer | “Set a timer for five minutes.” |

## Build a project with Spidy

Open **Code** in the Windows dashboard, then choose **New Project** or **Open Folder**. Use **Spidy Conversation** to describe what you want to build, which stack to use, and what should pass when the work is done. The screenshots below and the workflow here show the current development build.

[![Spidy Code Assistant showing a portfolio project in the file explorer, source editor, terminal, and conversation panel](./docs/media/code-assistant.png)](./docs/media/code-assistant.png)

*Code Assistant with a sample portfolio project.*

| Stage | What Spidy actually does |
| --- | --- |
| **Understand the project** | Sends the request, active file name, and workspace file list to the configured AI model. In an existing project, the model can read and search files before proposing edits. |
| **Design and write** | The model decides which files to create or edit. Spidy’s workspace tools apply those changes to disk. For a small static site in an empty folder, a fast path can generate `index.html`, CSS, and JavaScript together in one model request. |
| **Build and debug** | With **Allow commands and project installs** enabled, Spidy can run short commands in the project folder, stream their output and exit codes, and use errors to guide another edit. The agent runs one coding task at a time and limits each command to 120 seconds. |
| **Review and preview** | Open **Changes** to review diffs and undo an edit when the file still matches what Spidy wrote. Open static HTML in the browser or use the terminal to start a development server yourself. The fast site preview does not automatically test browser behavior. |
| **Prepare to deploy** | Ask for a build command, a deployment guide, or host configuration files. When the project has the required tools installed, Spidy can run a local production build. You handle publishing, hosting credentials, and the final push or deploy. |

| Example request | Typical deliverables |
| --- | --- |
| “Build a responsive portfolio with no dependencies and preview it.” | HTML, CSS, optional JavaScript, and a local browser preview. |
| “Write a Python CSV summarizer with sample input and tests.” | A script, sample CSV, tests, and terminal results if you allow execution. |
| “Add a health endpoint to this app and run its tests.” | Focused edits to the existing app, a diff, and the checks that ran. |
| “Prepare this frontend for deployment and explain the steps.” | A local build where supported, hosting instructions, and any configuration files you request. |

### Coding architecture

```mermaid
flowchart LR
    UI["Code Assistant or VS Code"] --> Agent["Python coding agent"]
    Agent <-->|"Request and tool results"| Model["Configured AI model"]
    Agent --> Tools["Workspace tools"]
    Tools --> Files["Read, search, and edit project files"]
    Tools --> Shell["Run build and test commands"]
    Agent --> Review["Diffs, terminal output, and preview"]
```

The model proposes the next action. The Python agent runs it and returns real file or terminal results for the next step. The desktop workbench can write through the workspace tools, while the VS Code integration can apply changes through the editor. File tools keep paths inside the selected project. Terminal commands run with your local Windows permissions, so enable command execution only for projects you trust.

## Desktop pet

Click the pet to open the dashboard with a particle animation. Drag and release to toss her, or right-click to access games and pet controls. She can swing on webs, nap in a web hammock, and react to your game results.

| On the desktop | Mid-swing | Web hammock |
| --- | --- | --- |
| ![Current red-and-black Spidy pet standing with dark brown hair](./docs/media/desktop-pet-standing.png) | ![Current Spidy pet swinging from a web](./docs/media/desktop-pet-swing.png) | ![Current Spidy pet reclining in a woven web hammock](./docs/media/desktop-pet-hammock.png) |

### Snack break

Spidy lifts the lower edge of her mask for a bite. She takes occasional snack breaks on her own, or you can pick a snack under **Right-click → More Actions → Eat a snack** in the current build.

| Burger | Cookie | Apple |
| --- | --- | --- |
| ![Spidy taking a bite of a burger](docs/media/pet-snack-burger.png) | ![Spidy holding a cookie to her mouth](docs/media/pet-snack-cookie.png) | ![Spidy taking a bite of a red apple](docs/media/pet-snack-apple.png) |

### Pet games and reactions

| Spidy wins | Spidy loses | It’s a tie |
| --- | --- | --- |
| ![Current Spidy pet celebrating with confetti](./docs/media/desktop-pet-win.png) | ![Current Spidy pet shedding cartoon tears](./docs/media/desktop-pet-loss.png) | ![Current Spidy pet surrounded by question marks](./docs/media/desktop-pet-tie.png) |

<img src="docs/media/pet-game.png" alt="Rock Paper Scissors with Spidy, showing move buttons and a scoreboard" width="380">

### Latest development features

These features are in the development checkout and may differ from the public `main` branch.

| Feature | How it works |
| --- | --- |
| **Spidy Block Puzzle** | Right-click the pet and choose **Games → Spidy Block Puzzle**. Drag pieces onto an 8×8 board. A preview highlights the nearest valid spot and the piece snaps into place on release. Fill rows or columns to clear them. Clear multiple lines for a combo bonus. |
| **Scores and themes** | The puzzle tracks your score, lines cleared, and all-time high score. The palette changes every 500 points through Midnight, Ice, Sand, Grass, Ember, and Aurora. When none of the remaining pieces fit, the game shows your final score and the pet announces the end of the round. |
| **More pet games** | Choose **Coin Flip**, **Guess the Number**, or **Rock Paper Scissors** from the pet’s Games menu. |
| **Multiple monitors** | The pet can walk or swing between adjacent displays. A throw can carry her across the shared edge, and startup or long-idle cobwebs cover both monitors. |
| **Pet controls** | Choose **Sit Calm** or **Walk Around**, move the pet to another display, or pause animations while keeping click-to-launch available. |
| **Live Screen** | Start or stop Live Screen from the pet or dashboard. Capture stays active during the session so you can ask about what is currently visible. |

<img src="docs/media/block-puzzle.png" alt="Spidy Block Puzzle in the Ice theme with an eight-by-eight board, a piece tray, and a score bar" width="390">

## Quick start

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

**3. Configure a model provider.** Set `NVIDIA_API_KEY` and/or `OPENROUTER_API_KEY` for AI chat and coding tasks. Store the selected provider's key in a local `.env` file at the project root using `NAME=value` format.

**4. Launch Spidy.**

```powershell
.\.venv\Scripts\python.exe -m spidy.main
```

Use `--background` to start hidden, `--text-mode` for the terminal text interface, or `--quit` to stop a running instance. Use `--install-autostart` to start Spidy at Windows sign-in, and `--status-autostart` or `--uninstall-autostart` to manage that setting.

## Companion apps

| Component | What it adds | Setup |
| --- | --- | --- |
| **Spidy Phone** | Android chat and two-way in-app voice calls. Pair with the Windows app for access to desktop tasks. | [Android source and setup guide](https://github.com/shivdhiksh/spidy-ai/tree/perf/reduce-ram-usage/android) |
| **Spidy Cloud** | Optional Cloudflare deployment for phone chat and calls while the laptop is off, plus scheduled reminders and Google account integration. Windows actions require a running desktop instance. | [Cloud setup](https://github.com/shivdhiksh/spidy-ai/tree/perf/reduce-ram-usage/cloud) |
| **Spidy for VS Code** | A coding chat sidebar with native edits, diffs, and terminal output. It uses the local Spidy installation and its configured AI provider. | Development preview |

## Spidy Phone

Open Spidy Phone to start a voice call, chat from your phone, or ask Spidy to call you later. The current Android build uses a midnight-blue interface with red accents, holographic eyes, and bottom navigation.

**[Download Spidy Phone 0.21 for Android](https://raw.githubusercontent.com/shivdhiksh/spidy-ai/main/downloads/spidy-phone-0.21.apk)** · Android 8.0+ · Debug-signed preview

| Home | Chat | Controls |
| --- | --- | --- |
| <img src="docs/media/phone-home.png" alt="Spidy Phone home screen with red holographic eyes and voice-call shortcut" width="260"> | <img src="docs/media/phone-chat.png" alt="Spidy Phone chat screen with messages and composer" width="260"> | <img src="docs/media/phone-controls.png" alt="Spidy Phone controls for calendar, scheduled calls and email alerts" width="260"> |

*Home, Chat, and Controls captured from Spidy Phone 0.21 on an Android emulator. Chat shows a sample conversation.*

| Screen | What you can do |
| --- | --- |
| **Home** | Start a voice call, open Chat, or schedule a call. With Cloud configured, see upcoming events and reminder calls. |
| **Chat** | Message Spidy and open an in-app call directly from the conversation. |
| **Calls** | Start or answer a voice call and choose an available audio output. |
| **Controls** | Manage scheduled calls, view the calendar, and configure important-email alerts. |
| **Settings** | Manage your connection, voice preferences, permissions, and privacy controls. |

### Choose a connection

| | Private connection | Cloud connection |
| --- | --- | --- |
| **Setup** | Connect your phone and PC to the same Tailscale network, then pair them in Spidy. | Deploy the optional Cloudflare backend and point the phone app to your deployment. |
| **Chat and calls** | Handled by Spidy on your running Windows PC. | Cloud chat and calls can work when the PC is off. |
| **Windows actions** | Run on the connected PC. | Still require the Windows PC and desktop Spidy to be reachable. |
| **Gmail and Calendar** | Requires cloud setup. | Available after connecting your Google account to the cloud deployment. |

### Pair your phone with your PC

1. Download the APK on your Android phone and open it. If Android prompts you to allow installs from the app that opened the APK, grant that permission to continue. The APK is distributed directly through this repository.
2. Sign in to Tailscale on both devices and connect them to the same network.
3. In the desktop dashboard, select **Call my phone**. In Spidy Phone, open **Settings → Connection**, enter the address from the desktop, and tap **Connect**.
4. Select **Call my phone** again on Windows and enter the pairing key shown by the phone. Keep that key private.
5. Open the incoming call, tap **Answer**, and grant microphone access. You can also start a call from the phone’s **Calls** tab.

If you already have Spidy Phone installed, Android only accepts an in-place update signed with the same certificate. Keep your existing installation if Android reports a signature conflict so you retain your local history and pairing.

APK SHA-256

```text
ac4406553daa6783eb62eb13c692718b57307e4ab2b864a0ad605ea28a671565
```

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

## Troubleshooting

| If you run into this | Check |
| --- | --- |
| Voice does not wake Spidy | Confirm Windows microphone access and the selected input. Use dashboard text input to check whether the issue is specific to voice. |
| Chat or coding requests fail | Confirm that a provider key is configured and valid, then inspect the desktop logs under `%APPDATA%\Spidy\logs`. |
| The phone cannot reach the desktop | Check that Spidy is running, both devices are on the same Tailscale network, and the phone has the current desktop address and pairing key. |
| Phone chat works while the PC is off, but Windows tasks fail | Start the Windows PC and Spidy before sending a desktop request. |

## Development

The Python application lives in `spidy/`. The Android app, Cloudflare Worker, and VS Code extension live in `android/`, `cloud/`, and `vscode-extension/`.

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m pytest tests/unit -q
```

MIT © Shiva
