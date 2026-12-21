# Swimmable — final draft implementation plan

Status: planning draft, consolidated 2026-10-16. Application implementation and deployment have not started.

## Purpose and scope

Build a public web application that combines air temperature, sea temperature, and photo-derived visual waviness into a daily conditions score. V1 serves İncesu and Atakum in Samsun exclusively. Keep the existing frontend styling. The code name is `swimmable`; deployment hostname is `swimmable.blaqc.space`.

Use Europe/Istanbul for all day boundaries, photo eligibility, schedules, and displayed dates. Default language is English, with Turkish available. V1 includes home-screen installation as a PWA, optimized for iPhone Safari and standalone mode. Notifications are deferred to V2.

Public visitors require no account and never see uploaded photos. Only the whitelisted administrator can upload. Preserve historical data privately; expose today's view only in V1, with older readings explicitly identified when needed.

## Confirmed inspection findings

- `frontend/` contains a React/TanStack Start scaffold with the desired sea-themed styling. Its readings are sample data and its current scoring formula excludes air temperature.
- Source instructions are `WEATHER.md` and `SEA_TEMP.md`; the existing MGM scraper is `scrape_sea_temp.py`.
- `prediction-model/` contains the wave regression model and its required preprocessing pipeline. SegFormer segmentation is a separate pinned dependency downloaded from Hugging Face.
- `.env` contains populated `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `SWIMMABLE_CLOUDFLARE_TOKEN`, and `SWIMMABLE_DOMAIN` entries. Never copy their values into this plan, tracked files, frontend bundles, images, or logs.
- Port 43155 is occupied by `draw-app`. Do not change or stop that application. Port 43255 had no listening socket during inspection; check again immediately before deployment.
- `IMG_7792.HEIC` successfully decodes as a 3024 × 4032 RGB HEIF image from an iPhone 13 Pro. It contains `DateTimeOriginal` of 2026-10-16 12:43:47 and `OffsetTimeOriginal` of +03:00, plus subsecond metadata. Orientation is 1. No GPS metadata was detected. Metadata extraction and full decoding were verified; model inference has not yet been run.
- The sample photo and this plan are ignored by Git.

## Architecture

Use Docker Compose with these services:

1. Existing frontend, retaining its styling and replacing sample data with backend responses.
2. Python/FastAPI API for public readings, authentication, uploads, and centralized scoring.
3. Background worker for source collection and queued model inference.
4. PostgreSQL for persistent observations, jobs, metadata, and score history. Use a database-backed job queue for V1 rather than adding Redis.
5. Reverse proxy for the frontend and API on the same origin.
6. Cloudflare Tunnel using the token provided through runtime configuration.

Keep database and worker ports private. Use persistent volumes for database data, private photos, processed model inputs, and model cache. Make proxy port 43255 reachable from the tunnel connector through an explicitly configured network path; container localhost must not accidentally refer to the wrong container. Avoid public origin exposure where a host-local binding suffices.

## Data sources and request limits

### Air temperature

Use the documented Open-Meteo request for Atakum at latitude 41.3378, longitude 36.2691. Persist air temperature, returned measurement time, and optional wind context. Wind is not a V1 scoring input. This is model-based weather data, not a local thermometer reading.

This project is non-commercial. Include Open-Meteo attribution. Revisit provider terms if advertising, subscriptions, or other commercial use is introduced.

### Sea temperature

Use the documented MGM Piri Reis page and adapt the existing scraper. Select a stable, explicit Samsun station rather than the first matching station. Preserve station identity and measurement timestamp, and identify it as a nearby source rather than implying a measurement at each beach. Handle parser failures and missing station readings without inventing values.

### Schedule and budgets

Proposed initial schedule: 06:00, 12:00, and 18:00 Europe/Istanbul, with a maximum of three outgoing requests per source per calendar day, including failed attempts and retries. Keep this configurable within the requested low-frequency usage.

Persist request attempts and use database coordination so restarts or concurrent workers cannot exceed the budget. Honor rate-limit responses and timeouts. Do not perform catch-up bursts. Browser visits, uploads, and frontend refreshes must never trigger provider requests.

Retain source observations, measurement timestamps, retrieval timestamps, and collection failures. Duplicate source observations should not become false new measurements merely because they were retrieved again.

## Administrator access

Initialize the administrator from `ADMIN_USERNAME` and `ADMIN_PASSWORD` in the environment. Enforce the username whitelist on the server. Provide no public registration or user-management interface in V1.

Use a password hash for verification, secure HTTP-only session cookies, CSRF protection for mutations, session expiry/logout, and login throttling. Never expose credentials to browser JavaScript. A discreet admin entry point is optional; authorization must protect every upload and administrative endpoint independently.

## iPhone photo workflow

1. Administrator signs in and chooses an existing image or captures a new photo using the iPhone camera flow.
2. Accept HEIC/HEIF, and JPEG because iOS may supply a converted image. Validate actual decoded content, upload size, pixel dimensions, and supported format.
3. Save the original privately in persistent storage outside tracked source files, with a generated filename and content hash.
4. Extract EXIF original capture time and timezone offset before any conversion or metadata stripping. Store upload time separately. Trust the administrator's photo metadata as requested.
5. Convert capture time to Europe/Istanbul for daily selection. If timezone metadata is absent, use Europe/Istanbul and record the assumption. If capture time is missing or invalid, show a clear admin error rather than silently treating upload time as capture time; an explicit confirmation fallback can be added later.
6. Normalize image orientation and decode HEIC using Pillow/pillow-heif. Preserve the model's exact required segmentation, crop, JPEG round trips, and normalization. Do not substitute a simple resize for preprocessing.
7. Create a durable prediction job and return promptly. Show queued, processing, completed, or failed status in the admin UI.
8. Process with the pinned model and segmentation revisions. Start with one inference job at a time and benchmark CPU time and memory on the provided sample before deciding whether GPU support is needed.
9. Save the output, model version, preprocessing version, input reference, timestamps, and any error state.
10. Select the newest successfully processed capture for today, ordered by capture time rather than upload or completion time. A late-finishing older job cannot replace a newer prediction. Preserve all earlier predictions historically.
11. Recompute the current score and let the public dashboard refresh from the API.

Reject invalid model outputs and images without usable water. Failed processing must not erase the previous successful prediction. Deduplicate identical uploads where practical.

Never serve originals or processed copies publicly. Default proposal is to retain originals and model inputs privately alongside historical predictions, with a configurable retention policy and backups.

## Condition bands and wording

Use these explicit boundary conventions to avoid overlapping bands:

| Input | Range | Meaning |
| --- | --- | --- |
| Waviness | 0 ≤ w < 0.3 | Comfortable-looking conditions; fish may be observable |
| Waviness | 0.3 ≤ w < 0.6 | Fun waves, but be careful |
| Waviness | 0.6 ≤ w ≤ 1 | Dangerous, as requested by the owner |
| Air temperature | t < 29°C | Might feel chilly |
| Air temperature | 29°C ≤ t ≤ 32°C | Comfortable |
| Air temperature | t > 32°C | Hot and fun; sun protection needed |
| Sea temperature | t < 20°C | Cold |
| Sea temperature | 20°C ≤ t ≤ 24°C | Swimmable |
| Sea temperature | t > 24°C | Comfortable |

The owner supplied these bands. Boundary interpretation above is the proposed implementation convention, including 20°C as swimmable and 24°C below the above-24 comfort band.

The supplied model estimates subjective visual waviness only. Its documentation explicitly disclaims swimming-safety assessment, wave-height estimation, and generalization guarantees. Present the combined score as an experimental conditions/comfort indicator, explain the photo-derived nature of wave labels, and avoid claiming that a low score guarantees danger or a high score guarantees safety. Do not infer visibility, currents, or actual fish presence from the model output.

### Initial scoring policy — approved, configurable

Start with 60% waviness, 30% sea-temperature comfort, and 10% air-temperature comfort. Progressively lower the wave component as waviness increases. Cap the combined result at 20/100 when waviness is at least 0.6, so warm temperatures cannot outweigh the owner's dangerous band. The owner approved this as a starting policy, explicitly requesting that it remain easy to change.

Keep weights, component mapping curves, thresholds, and the cap together in a validated backend scoring configuration, separate from UI copy and application plumbing. Choose and document initial component interpolation during implementation against the agreed bands. These mappings are experimental product choices, not scientifically validated thresholds. Do not silently adopt the scaffold formula. Changes should require a small configuration update and a new policy version, not a structural rewrite.

Compute scores on the server and version the formula. Every saved score must reference its exact source observations and prediction so historical results remain reproducible after formula changes.

## Freshness and today's view

Use Europe/Istanbul consistently, including midnight rollover and return from background on an iPhone.

Show the latest available observation for each source. Data is stale when its actual observation or capture time is more than 24 hours old. Re-fetching an unchanged old reading must not reset freshness. Show the last update time for stale data; displaying timestamps for all inputs is preferable.

If today's prediction is unavailable, display the previous successful prediction with its capture date and an explicit older-prediction note. A previous-day prediction younger than 24 hours still needs the older-date note, even though it has not passed the 24-hour stale threshold.

When a combined score uses old inputs, mark that score accordingly and expose each component's timestamp. If an input has never existed, show an unavailable state rather than fabricate a value. An old upload must not replace a more recent successful capture. Keep network/offline freshness separate from observation freshness.

## Frontend and internationalization

- Preserve the existing sea-themed styling, gauge, and condition cards.
- Replace all simulated readings and unsupported automatic-camera copy.
- Remove the public seven-day history section for V1; retain history in storage.
- Put English and Turkish strings together in `frontend/src/i18n/messages.ts` with stable keys.
- Default to English and persist the user's selected language.
- Include public text, admin text, errors, accessibility labels, installation help, and page metadata in the translation file.
- Return language-neutral status/error codes from the backend and translate them in the frontend.
- Use locale-aware date and number formatting with an explicit Europe/Istanbul timezone.
- Optimize touch controls, safe-area padding, upload progress, keyboard behavior, and layouts for iPhone Safari and installed standalone mode.
- Public product names are exactly **Swimmable** in English and **Atakumda Yüzmetre** in Turkish. Centralize both in the translation file and apply them to the header, page titles, and appropriate installation/metadata surfaces.

### Neural-network identity and messaging

Make neural-network analysis a prominent part of the site's identity while preserving the current visual style. Use a visible hero badge/tagline, bold emphasis in the wave card, a concise explanation near the combined score, and descriptive page/share metadata. Repeat the message where it explains the feature, rather than adding redundant text to every control.

Suggested English badge: **Neural-network-powered sea analysis**. Suggested Turkish badge: **Yapay sinir ağı destekli deniz analizi**. Supporting copy should explain that a neural network analyzes an administrator-uploaded sea photo to estimate visual waviness, and the application combines that estimate with weather and sea-temperature data.

Keep the distinction accurate: the neural network supplies the visual waviness prediction; external sources supply temperatures; a configurable formula combines them. Do not imply that temperature readings come from the neural network, that the final score is itself a learned model output, or that the network certifies swimming safety. Include all messaging and accessible text in the single translation file.

## PWA

Provide a manifest, home-screen icons, standalone display configuration, and a service worker. Include iPhone Add to Home Screen instructions. Cache the application shell and last public response with its timestamps. Show an explicit offline indicator and never present cached readings as newly fetched.

Do not cache admin responses, credentials, or uploaded photos in the service worker. No notification permissions, push subscriptions, or notification infrastructure in V1.

## Persistence and public-repository hygiene

Suggested database entities: locations, source observations, collection attempts, photo metadata, prediction jobs, predictions, score revisions, administrator identity, and sessions.

Keep immutable source references and versions; do not overwrite historical observations when the dashboard changes. Back up database and private photo storage and verify restoration.

Expand `.gitignore` and Docker build exclusions for environment files, uploads, database files, caches, logs, backups, and generated artifacts. Supply an `.env.example` containing placeholders only. Keep secrets out of image layers and frontend build-time variables. Run secret scanning before public commits.

Pin model downloads and verify the supplied checkpoint checksum. Keep large model caches out of normal Git history. Preserve upstream license/attribution files. Resolve the currently untracked frontend/model directories into a deliberate repository structure without rewriting published frontend history; honor `frontend/AGENTS.md` and its Lovable history requirements.

## Implementation sequence

1. Implement the approved configurable scoring policy and bilingual product names; document the initial component interpolation and use the stated defaults for routine implementation choices.
2. Establish repository hygiene, configuration examples, Docker Compose, database migrations, and private storage.
3. Build source adapters, scheduled collection, durable request limits, and historical observations.
4. Implement whitelisted admin login, iPhone upload validation, EXIF extraction, and durable inference jobs.
5. Run the supplied HEIC through the complete model pipeline and benchmark resource usage.
6. Implement score calculation, latest-capture selection, stale/previous-day behavior, and public API responses.
7. Connect the existing frontend, centralize translations, and implement iPhone-focused PWA behavior.
8. Verify core behavior, backups, and secret exclusions.
9. Recheck port 43255, configure the Cloudflare hostname/tunnel using runtime credentials, and validate the deployed application without touching draw-app.

## Acceptance checks

- Sample HEIC is ignored by Git and decodes with its original capture timestamp and offset.
- Unauthorized and non-whitelisted users cannot upload, including direct API attempts.
- iPhone camera/library uploads handle HEIC and JPEG, preserve date extraction, and report processing errors clearly.
- Prediction preprocessing matches the supplied model contract; outputs are finite and within 0–1.
- Newer capture wins even when jobs finish out of order; failed jobs preserve existing results.
- All condition-band boundaries and the agreed numeric formula have focused tests.
- Per-source request budgets survive worker restarts and concurrent execution; public traffic causes no upstream requests.
- Previous-day, older-than-24-hour, missing-data, midnight-rollover, and offline states are correct in Türkiye time.
- English is the default, Turkish works, and all user-facing strings are centralized.
- Home-screen installation and standalone layout work on an actual iPhone; physical-device verification is required before claiming full iOS validation.
- Visitors cannot retrieve any uploaded or processed photo.
- Persistence survives container recreation and backup restoration is exercised.
- No credentials or private images enter Git, build contexts, public assets, or logs.
- Deployment uses the chosen free port and leaves draw-app unchanged.

## V2 / out of scope

Push notifications, public uploads/accounts, automated camera capture, public historical charts, additional regions, and model retraining are outside V1.
