# Spidy Cloud (personal free-plan deployment)

This is an optional backend for SPIDY Phone 0.6. The existing private Tailscale
connection is kept until a deployed cloud address is explicitly configured.
**This source alone does not connect a Google account or activate cloud calls.**

## Behavior

- Authenticated in-app incoming/outgoing calls and text conversations, even when
  the Windows laptop is off. These are internet app calls, not cellular/PSTN calls.
- Cloudflare-hosted Whisper and Gemma for recognition and conversation; Android
  text-to-speech plays replies on the phone. No laptop speech model is needed.
- Google OAuth with PKCE, single-use expiring state, read-only Gmail and primary
  calendar scopes. Refresh/access tokens are AES-GCM encrypted before D1 storage.
- Recent inbox sender, subject and snippet queries; upcoming calendar events.
  Mail/calendar data used for an answer is processed in your Cloudflare account.
- Optional checks every ten minutes queue a ringing call for new inbox messages
  and events starting within fifteen minutes. The first inbox pass establishes a
  baseline, so connecting does not ring for all old emails. Enable alerts in the app.
- The signed-in phone can ask the online laptop to do Windows work. No success is
  claimed while the laptop is off. Commands originate in authenticated user requests,
  never from email contents. Existing Windows termination-command policy still applies.

Keep **Workers Free**, **D1 Free** and free Workers AI allocation. Do not add paid
models, upgrade Workers, or enable a paid inference fallback. The free AI allocation
is limited; exhaustion stops inference rather than authorizing charges. This is not
unlimited or guaranteed real-time calling. Android must keep SPIDY Phone's foreground
connection running with notifications allowed. Force-stop or an offline phone prevents
calls until it reconnects. Spidy voice remains turn-based, not simultaneous talk-over.

## Activation checklist

1. In this folder use Wrangler 4: `npx wrangler login`. Account authorization must
   be completed by the owner. Verify the account uses Workers Free before deployment.
2. Create the free D1 database: `npx wrangler d1 create spidy-companion`. Put the
   returned database ID in `wrangler.jsonc` (this personal workspace already contains
   the deployed Spidy database ID).
3. Initialize it with `npx wrangler d1 execute spidy-companion --remote --file=schema.sql`.
4. Set Worker secrets via Wrangler (never commit these or put them in the APK):
   `PHONE_KEY` = this phone's existing 32-character pairing key;
   `TOKEN_KEY` = base64 encoding of 32 cryptographically random bytes;
   `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` = Google's web OAuth client.
5. Deploy with `npx wrangler deploy` and note its stable HTTPS `workers.dev` URL.
6. In the owner's Google Cloud project enable **Gmail API** and **Google Calendar
   API**. Configure the OAuth audience/consent screen and a **Web application** client
   with redirect URI `https://YOUR-WORKER.YOUR-ACCOUNT.workers.dev/oauth/callback`.
   Personal/test accounts must be allowed in Google's audience settings. Google's
   testing mode may expire refresh access and require consent again; do not promise
   permanent Google access. Production/public Gmail access may require verification.
7. Update the Worker secrets with that OAuth client and deploy if needed. The Google
   password is entered only in Google's own browser consent flow.
8. Install the built SPIDY Phone 0.6 APK over the existing app to preserve pairing.
   Set its Connection address to the HTTPS cloud URL. Open **Google account** in the
   menu, connect, approve Google's read permissions, and enable mail/calendar calls.
9. On the laptop run `python -m scripts.configure_spidy_cloud --url HTTPS-URL`, then
   restart Spidy. This saves only the URL locally and reuses the DPAPI-encrypted key.
   The outbound laptop bridge starts only when that file exists. The phone and worker
   must have matching pairing keys. Never paste keys into this chat or source control.

Disconnecting Google in the app removes Spidy's stored cloud token and stops checks.
The owner may also remove the app's Google consent in Google Account > third-party
connections. Neither operation deletes mail or calendar events.

## This personal installation

Cloud address: `https://spidy-companion.spidy-cloud.workers.dev`.
The Google project is **Spidy Companion** (`spidy-companion`), with a web OAuth
client named **Spidy Cloud Phone** and the exact callback
`https://spidy-companion.spidy-cloud.workers.dev/oauth/callback`.
The consent screen is in testing mode with the owner's account allowed; Google
may require consent again after seven days while using these scopes in testing.
No Google billing trial or paid Cloudflare upgrade is required for this setup.

SPIDY Phone 0.6 preserves the existing pairing key on upgrade. Set its Connection
address to the cloud address above. Tailscale is still available for the direct
laptop connection, but is not required when using this HTTPS cloud address.
The phone needs internet and its foreground connection service running to ring.

On Windows the outbound bridge uses the native certificate trust store through
`truststore`, with certificate and hostname checks enabled. Redirects are refused.
Cloud voice explicitly disables Gemma's reasoning mode so the bounded response
budget produces speech; Android reads only the final answer using its TTS engine.

## Phone 0.7 controls and reminder calls

The phone now opens Home from the launcher. Home displays upcoming calendar
events, cloud/laptop status and reminder calls; Chat, Calls and Controls remain
available in the bottom navigation. Connection settings are in the menu and Controls.

Controls stores an exact email sender allowlist in the authenticated cloud service.
An empty list means **no automatic Gmail checks or email alerts**. Direct user
questions perform the requested inbox lookup without adding a permanent sender
grant. Saving
the list resets the mail-alert baseline so old messages do not ring immediately.

Reminder calls support once, daily and weekly schedules with optional Calendar
and allowed-mail briefings. Times entered in the phone are explicitly IST. The
cloud checks due calls each minute; Gmail/calendar change alerts still run every
ten minutes. Network and polling delays apply; this is not an exact-second alarm.
The schedule lives in D1 and works without the laptop. The phone must have internet
and its foreground Spidy connection running. A powered-off phone cannot receive calls.
Transactional scheduling prevents concurrent or repeated cron deliveries ringing twice.

Calendar access remains **read-only**. Creating a Spidy reminder call does not
create a Google Calendar event. A Calendar write permission upgrade has not been
requested or granted. Calendar creation requests receive this limitation directly.

Original phone-call Piper voice setup is documented in `../android/VOICE.md`.
No NVIDIA key is needed by these controls, schedules or the on-device voice engine.

### Checks

`node --test test/*.test.mjs` checks SQLite-backed call lifecycle, encrypted token
storage, OAuth state/PKCE, first-sync deduplication and offline-laptop honesty.
`npx wrangler deploy --dry-run` validates bundling only; it is **not** a deployment
or proof that a cloud model or Google account is working remotely.

## Phone 0.8 lookup corrections

Direct email and Calendar questions now return API-backed results without asking
the conversation model to invent an answer. Plural mail requests and common
Calendar misspellings are recognized. Specific dates use the full IST calendar
day, including all-day events; date and sender follow-ups are remembered per
conversation for one day, and “check again” performs a fresh request. API failures
and incomplete searches are distinguished from successful empty results.

Calendar lookups currently cover the primary Google Calendar. Email lookups cover
the inbox, defaulting to the last 30 days and showing recent subjects/snippets.
Automatic email alerts still obey the sender list in Controls. No Google scope,
allowlist entry, billing setting or voice package is changed by a direct lookup.

Short date replies such as `18th` and `on the 17th` reuse the month/year of the
previous successful date context and perform a fresh Google request. With no
month/year context, Spidy asks for clarification rather than using chat predictions.

## Natural Calendar questions

Calendar queries support named-event searches, next/previous events, event counts,
whole months and years, this/next/last week, weekdays, weekends, inclusive date
spans, and relative days. Examples include “When is my next exam?”, “Show December
events”, “Search my Calendar for COSM”, and “What do I have next week?”.
Unfamiliar Calendar phrasing can use Workers AI to produce validated read-only
search parameters; all displayed event facts and counts still come from Google,
not the model. Ambiguous or invalid plans request clarification.

These changes do not grant Calendar writing or access to additional calendars:
queries still cover the connected primary Calendar and disclose that scope.
