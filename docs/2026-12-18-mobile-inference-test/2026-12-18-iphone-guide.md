# iPhone 13 Pro · Test and collect · 18 December 2026

**First checkpoint — one JPEG.** Stay indoors until the server confirms the first displayed result. Plan for about 40 minutes for the main outing plus optional checks. The release is **5d55c0e**. This guide covers Phase 3. The human and agent review acceptance in Phase 4.

## Prepare the phone and Mac

1. Unzip the [local private fixture pack](../../.private/2026-12-18-iphone-fixtures.zip) on the development machine. Transfer the four originals privately to Files on the phone, keeping the names and formats. Avoid recompression. Keep this pack and all recordings out of Git.
2. Record iOS version, UTC, Low Power Mode, charging state, network and how warm the phone feels. Open the installed Swimmable Home Screen app online. Open **Admin** from the footer and sign in. The [admin URL](https://swimmable.blaqc.space/admin) should have no query string. If the link opens Safari, return to the Home Screen app. Check **Experiments** shows **5d55c0e**. If the old panel appears, close and reopen online before proceeding.
3. Enable Web Inspector in the iPhone’s Safari settings under **Advanced**. On the Mac, use Safari → Settings → Advanced → **Show features for web developers**. Connect and trust the iPhone. In Safari → Develop → your iPhone, select the standalone Swimmable entry. Confirm the page is the installed app. See [WebKit’s setup instructions](https://webkit.org/web-inspector/enabling-web-inspector/).
4. Open **Timelines**, enable Memory and CPU, and start recording before opening the experiment. Keep the recording going through idle periods. If recordings are split, preserve the end of each idle window. Record UTC at each start and stop.
5. Tap **Start guided session** → **Copy ID**. Send the ID here from the Mac and ask the agent to monitor it. Keep this chat on the Mac to avoid backgrounding the phone. **View steps** shows the checklist. **Next →** starts the indicated block. The session stays on the same ID across workers.

## First result and reference checks

| Phone action | Expected display | Agent checks |
|---|---|---|
| Tap **Next → Record idle, cold start and warm restart**. Leave the phone alone. | 30 s idle, model startup, receipt, 30 s ready idle and worker restart. Expect MT 2T when isolated. Record any ST fallback. | Check build, standalone flag, isolation, actual filenames and hashes, thread count, model download or cache hit, both worker generations and acknowledgement. |
| Tap **Next → Reference JPEG** → **Choose photo** → choose the file from Files → **01-reference.jpg**. | A score near 0.581, latency and N/A for FPS. Wait for **Receipt verified** and **Continue**. Stop here and share the displayed score. | Verify a completed JPEG action, 3024 × 4032, matching score, no attachments, contiguous batches and event IDs in PostgreSQL. Confirm with the tester before continuing. |
| After confirmation tap **Continue**. Allow all repeats and idle timers to finish. | Same selection runs locally through 10. Leave the app visible for 60 s at counts 1, 5 and 10. | Compare equal idle intervals at 5, 15, 30 and 60 s. Separate cold and repeated work. |
| Tap **Next → Original HEIC** → **Choose photo** → **02-original.HEIC** once. | A new worker, 10 repeats and the same idle windows. If iOS converts the file to JPEG, retry from Files. | Check actual HEIC delivery and browser decode at 640 px short edge. Keep conversions and failures separate. |
| Follow the five single-photo prompts. Choose 03, 01, 03, 01, then 04. | Results replace the previous score. The final file should show **No water**. | Compare the size changes and check for stale scores, failures and changes to the settled memory floor. |

### Reference proposals for review before testing

| File | Expected result | Proposed check |
|---|---|---|
| 01-reference.jpg | 0.581, native JPEG decode | Absolute error ≤ 0.010, matching the existing parity suite. Deployed desktop check displayed 0.582. |
| 02-original.HEIC | 0.572122 full-resolution reference | Provisional absolute error ≤ 0.020 for the 640 px browser path. Local capped reference drift was about 0.0083. Record actual decode dimensions. |
| 03-small.jpg | About 0.477, 224 × 224 | Size and repeatability control only. Compare the two results within 0.010. This is a local worker observation, without an independent accuracy label. |
| 04-no-water.jpg | No water | Exact label and no previous numerical score. |

Do not substitute unrelated photos for these checks. A mismatch calls for a repeat with the original bytes and an inspection of the decode path.

## Everyday tests outdoors

Choose a safe stationary viewpoint with visible waves and an adjacent land scene. Keep Inspector attached unless prompted otherwise. The agent should flag missing events separately from failed predictions.

| Block | Human actions and expected behavior | Agent checks |
|---|---|---|
| Capture | Start **Preview only**, allow rear camera and watch for 30 s without scores. Start **Aim at the waves**. Tap **Capture**, then **Retake** and **Capture** for each new frame. Keep the same framing through 10. The camera should turn off after each shutter. Keep a single continuous recording across captures 1 and 2. Wait 60 s at 1, 5 and 10. | Check no preview inference, every tap and outcome, ended tracks, camera dimensions, latency and memory through idle. Compare the first two captures continuously. |
| Live baseline | Tap **Next** for 30 s preview, then separate 30 s blocks at 1 and 2 FPS. Check the metric strip in both orientations during these short runs. | Verify fresh masks, no extra HUD predictions, timestamps, skipped work and CPU above preview. |
| Sustained Live | If stable, start each 180 s block. Order is 1, 2, 2, 1 FPS. Hold the same framing, stay foregrounded and let each block stop itself. Repeat any paused or interrupted acceptance block. | Require at least 360 distinct displays in each uninterrupted acceptance run at 2 FPS or above. The 1 FPS comparison is exempt. Review worst five seconds, longest gap, first and last 30 s, heat and CPU. |
| If 2 FPS falls short | After sync, use **End session** without **Finish**, open **Manual tests**, select **Live · 2.2 FPS · 180 s** and start. Return via **End session** → **Start guided session**. Check the same ID. | Record the different cap and actual results separately. A faster burst cannot replace this run. |
| Interaction | During the separate 45 s exercise, hold still, follow waves, pan to land and back, then tap **Pause** and **Resume**. Tap **Mark** for a stale value, delay or other anomaly and note the UTC and scene. | Match marks with display age, mask refreshes, no-water transitions, pauses and gaps. |
| Recovery | Follow three cycles of one JPEG, one capture and 15 s Live. Start the background block, go Home for at least 60 s, return and tap **Resume**. Start one new capture. Start **Release worker and observe** for 60 s. | Check no automatic camera restart, same ID, new attempts and generations, no leaked tracks or workers and idle memory. |
| Controls | Start the 30 s **Single thread** run. Export your recording and disconnect Inspector before starting the next 30 s run. Keep the scene unchanged. | Confirm true ST 1T and restored automatic runtime. Compare the Inspector-off block with the recorded 30 s 2 FPS baseline. |

**Stop immediately** for an unexpected reload, a stuck camera, unresponsive controls, excessive heat or steadily rising settled memory under identical work. Tap **Stop** if possible. Save the timeline, session ID, last step and UTC. If necessary close the app to release the camera. Keep any termination report private for correlation. On return use **Resume** to restart the unfinished block. **View steps** lets you select a block to repeat or **Skip current** with a reason. A skipped or interrupted block remains visible in coverage.

## Optional limits, last

You can tap **Finish** without running limits. To proceed, reconnect Inspector and start a new recording. Wait until the phone feels cool. Use **Opt in** for each separate 15 s measurement. Wait at least 60 s between bursts and longer if still warm.

| Block | Phone action | Agent checks |
|---|---|---|
| Camera-off replay | Choose 01-reference.jpg for each replay. Run fresh masks, then one fresh with up to two reused masks. | Check the priming result, actual reuse, input size, compute estimate and completed worker round trips per second. |
| Camera ceiling | Keep the same scene. Run adaptive 10 FPS, adaptive 20 FPS, then fresh 20 FPS. | Compare displayed rate, keyframes, latency, stalls and slowdown. Report a reached cap as capped. |

## Finish and share

1. Wait for camera shutdown. Preserve 60 s of post-result idle where possible. Tap **Finish**. Read the coverage and wait for **Synced**. Use **Retry sync** for pending uploads. Report gaps even when sync completes.
2. In Safari Timelines stop recording, select **Export** or press **⌘S**. Name each export with the session ID, UTC and block. See [WebKit’s Timelines guide](https://webkit.org/web-inspector/timelines-tab/). Store exports under this directory’s ignored `recordings/` folder or share them privately here with the device notes. Do not share credentials or photos.
3. Keep the summary open until the agent confirms the final receipt and lists missing evidence. Then tap **End session** and log out. The next step is evaluation.
