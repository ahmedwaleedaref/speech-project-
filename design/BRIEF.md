# Onrecord: design brief for Claude Design

You are designing the website for **Onrecord**, a meeting-transcription product. This brief has everything we have
decided. Where it leaves something open, use your judgement and tell us what you chose. Where it says *research*,
look things up before you design. Don't work from habit.

**What we need from you:** a high-fidelity, interactive prototype of one website. It has a scroll-driven landing page
and three app states (upload → processing → result), plus error states, at desktop (1440 px) and mobile (390 px)
widths, ready to hand off to Claude Code for the production build.

---

## 1. The product

Someone at a company, university or public body drops in a recording of a meeting. Onrecord gives back the
transcript: every word, **who said it** and **when**. Under the hood it's a speech-recognition pipeline we built
(voice detection → Whisper transcription → word-level timing → speaker separation). It handles English, and Arabic
is on the way.

**One job, no setup.** No login, no settings, no options. Upload, press one button, get the record.
The page must feel effortless to use and astonishing to look at. The simplicity is in the controls, not in the design.

## 2. Brand

| | |
|---|---|
| **Name** | Onrecord |
| **Wordmark** | `● on record`: lowercase, two words, with a red dot in front like a camera's REC light. (The one-word spelling is only for the domain.) |
| **Tagline** | *Every voice, on record.* |
| **Main button** | **Put it on record**, never "Transcribe" or "Submit" |
| **Voice** | Calm, exact, institutional. Short sentences, like a court clerk or a good editor. No exclamation marks, no "supercharge", no "AI-powered", no emoji. |

**The dot is the brand's live element.** It's still on the landing page, it breathes slowly (about 4 s per breath)
while a recording is being processed, and it turns solid when the record is ready. It's the only status indicator.
**No separate spinners anywhere.**

## 3. The concept: from the room to the record

The page tells the product's story *with the scroll itself*: sound in a dark room becomes a written, attributed
record on paper. **Every visual effect must trace back to this idea.** If an effect doesn't, cut it.

- **Dark → light.** The page starts nearly black (the meeting room) and ends warm paper-white (the record).
- **Microphone → waveform → voices → text.** The hero's microphone grille turns into sound, the sound splits into
  one thread per speaker, and the threads straighten into lines of a transcript.
- **The red ring = live = on record.** The red light on the conference microphone in our footage is the same red as the
  brand dot. It's the only saturated colour on the dark part of the page.

## 4. Visual system

### Colour (sampled from our footage, contrast-checked)

| Token | Hex | Use |
|---|---|---|
| `hero-black` | `#050505` | Hero background. It matches the footage's shadows (sampled `#040404`) so the video has no visible edge. |
| `ink` | `#0A0A0A` | Text on paper; dark UI. On paper: 17.1:1 |
| `paper` | `#F2EEE6` | Warm off-white for the "record" half of the page and the result screen |
| `ink-muted` | `#5E5A54` | Secondary text on paper (5.9:1) |
| `tally-red` | `#F96D52` | The ring's red, sampled from the footage. **Dark backgrounds only** (6.9:1 on ink). Fails on paper (2.5:1). |
| `tally-glow` | `#D86859` | Soft glows and halos around red on dark |
| `record-red` | `#B8321C` | Red on paper: the dot, focus rings, the "live" playhead (5.2:1) |
| `walnut` | `#281913` / `#3B281E` | Optional warm accents taken from the table in the footage, e.g. section rules on dark |
| `speaker-1…4` | `#46679C` slate · `#5F7A3A` moss · `#A8741C` ochre · `#7D5A92` plum | Speaker lanes, threads and swatches. All ≥3:1 on paper. **Speaker names stay in ink**, never in their colour. More than 4 speakers: cycle with a pattern or tint, not a 5th hue. Red is never a speaker colour. |

### Type (all on Google Fonts)

- **Instrument Serif** for display: headlines, the hero line, big numbers. Editorial and high-contrast; use big sizes.
- **Geist** for UI and body text.
- **Geist Mono** for timestamps (`00:12:40`), file names and stage labels. Timestamps are a signature detail, so
  give them care: tabular figures, muted, perfectly aligned.

### Texture and space

- Subtle **animated film grain** over the dark sections (very low opacity) to tie the UI to the footage.
- Generous negative space. The footage leaves the left half dark on purpose: the copy lives there.
- Iconography: thin, single-weight, only where it adds meaning. No illustration style, no 3D icons.

## 5. The landing page, section by section

Desktop. Lengths are scroll distances.

**0 · Top bar** (stays on screen, transparent over the hero): the `● on record` wordmark on the left, a quiet
**Drop a recording** button on the right. Uploading is possible from anywhere on the page at all times.

**1 · Hero: the film (≈ 350 vh, pinned).** The base layer is our footage
(`assets/video/clip1_b_to_a_glide.mp4` + `clip2_a_to_c_pushin.mp4`), scrubbed by scroll as an image sequence on
`<canvas>`. It's one continuous move: the empty boardroom at night → glide down the table to the one live mic → push
into its grille. Over it, on the left:

- Load-in: black, then a single red dot appears **exactly where the mic's red ring will be**, then the first frame
  fades up around it. The logo dot *becomes* the live microphone.
- Headline (Instrument Serif, very large): **Every voice, on record.** Line-by-line reveal with
  [SplitText](https://gsap.com/docs/v3/Plugins/SplitText/) masks. Subline: *Drop a meeting recording. Get back who
  said what, and when.* Then the **Put it on record** button.
- As you scroll, short lines come and go in the dark space, timed to the camera: *Every meeting has a record.* →
  *Most of it is never written down.* → *Not anymore.*
- **A live layer on top of the film** (WebGL or 2D canvas): animated grain, plus a soft bloom on the red ring that
  responds to the cursor. When the pointer comes near the mic, the glow swells slightly, as if the mic picked you up.
  Keep it subtle.

**2 · Through the grille (≈ 150 vh).** The film ends on the extreme macro of the mesh grille. That mesh becomes a
**field of dots in a WebGL layer** (each hole in the grille is one particle). The dots ripple, then gather into a
**horizontal waveform**. Research: particle sampling from an image or text (Codrops *3D Typing Effects with
Three.js*, *Interactive Particles Slideshow*), driven by ScrollTrigger.

**3 · Voices become threads (≈ 150 vh).** The waveform splits into **three coloured threads**, one per speaker
(speaker-1…3), drifting apart like lanes. Labels appear in Geist Mono: `SPEAKER 1 · SPEAKER 2 · SPEAKER 3`.
This shows diarization (telling voices apart) without a word of jargon.

**4 · Threads become the record (≈ 200 vh).** The background crossfades from black to **paper**. The threads
straighten into ruled lines and become a real transcript with speaker names and timestamps.

- **Live sample:** a ▶ *Play a real meeting* control plays a 30–45 s excerpt from the public AMI Meeting Corpus.
  The real output of our pipeline is shown in sync: **each word lights up as it's spoken** (we have word-level
  timestamps), and the speaking thread pulses with the actual audio level (Web Audio `AnalyserNode`). Sound is off
  until the user presses play. We'll supply the excerpt and its JSON; until then use mock data in the shape from §8.
- Credit line under it: *Sample: AMI Meeting Corpus, CC BY 4.0.*

**5 · How it works (≈ 100 vh, on paper).** Four honest steps that match the real pipeline, each with a tiny looping
illustration made in the same visual language (thin lines, the dot, the threads):
**Listen** (find the speech) · **Write** (transcribe it) · **Time** (place every word) · **Attribute** (tell
voices apart). **Don't invent numbers.** If figures appear later, we'll supply them from our evaluation.

**6 · Last call.** A large drop area on paper: *Put it on record.* Accepted formats are listed quietly underneath.

**7 · Footer.** The wordmark, *Every voice, on record.*, the AMI credit, and a one-line note on what happens to
uploads (wording to come from the backend team; leave a placeholder and don't promise anything).

## 6. The app: three states and the failures

These are **states of the same page, not separate pages**. Use the
[View Transitions API](https://developer.chrome.com/docs/web-platform/view-transitions) (same-document) to move
between them.

### Drop

- Drag a file **anywhere** over the window: the page dims, and a red ring (the mic's ring) follows the cursor, pulsing
  as if listening. Dropping it **morphs the ring into the logo dot** in the top bar.
- Clicking any **Put it on record** button opens the file picker. The button is the only control.
- Accepted: common audio formats (WAV, MP3, M4A, FLAC, OGG, WebM). Video files only if the backend confirms; design the
  message either way.

### Processing

- Dark background. The **user's own waveform** is drawn right away in the browser (Web Audio `decodeAudioData`, no
  upload needed for this), as one long ribbon across the screen.
- A thin red playhead moves along it, and a stage caption in Geist Mono changes as the backend reports progress.
  These are the real pipeline stages:

  | Backend stage | Caption |
  |---|---|
  | `vad` | Finding the speech |
  | `cut_merge` | Splitting it into passages |
  | `transcribe` | Writing it down |
  | `align` | Timing every word |
  | `diarize` | Telling voices apart |
  | `assign` | Attributing each line |

- Show elapsed time and the file's duration. **No fake percentages and no made-up time remaining.** A long meeting can
  take minutes, so this screen must hold attention calmly. The logo dot breathes the whole time.

### Result: the record

- Paper background. The top shows the file name, duration, number of speakers and number of words.
- **Speaker ribbon:** the full waveform, with coloured regions showing who spoke when (consider
  [wavesurfer.js](https://wavesurfer.xyz) 8 with its Regions plugin, BSD-3). Next to it, a small *speaking time*
  share bar per speaker.
- **The transcript as a document:** one block per speaker turn, with speaker name, start time in mono, then the text.
  While the audio plays, the current word is highlighted (karaoke-style, quietly). **Click any line or word to play
  from there.** The audio is the user's own file, already in the browser.
- **Actions:** Copy text · Download TXT · SRT · JSON. These are outputs, not options.
- Speakers are shown as *Speaker 1, 2, 3*. The data says `SPEAKER_00`; number from 1.
- Arabic transcripts must render right to left: set `dir="auto"` per turn and check the layout mirrors correctly.
- **New recording** returns to the drop state.

### Failure states (design all of them, in the same calm voice)

| Case | Message idea |
|---|---|
| Service asleep or unreachable (our model runs on a free GPU host that sleeps) | *The transcription service is resting. Try again in a few minutes.* Check on page load, and grey out dropping with the reason shown. |
| Unsupported file | *That file isn't audio we can read. Try WAV, MP3 or M4A.* |
| Too large or too long | *This recording is longer than we can take right now (limit: X).* The limit comes from the backend. |
| No speech found | *We couldn't hear anyone speaking in this recording.* |
| Failed mid-way | *Something went wrong while writing this down.* Offer **Try again**; keep the file in the browser so they don't re-pick it. |
| Connection lost while waiting | Keep the job ID and resume checking automatically when back online. |

### Mobile (390 px)

The same story, shorter. Use fewer, smaller hero frames (or the poster stills), threads as an animated SVG, and the
result transcript full-width with the speaker ribbon on top. Drag and drop becomes a large tap target.

## 7. Motion system

- **Stack:** [GSAP](https://gsap.com) 3.15 (all plugins now free, commercial use included: ScrollTrigger, SplitText,
  MorphSVG), [Lenis](https://lenis.darkroom.engineering) for smooth scrolling, [three.js](https://threejs.org) r187 or
  plain WebGL only for the dot field. CSS scroll-driven animations now work in all major browsers, so use them for
  simple fades and parallax and keep GSAP for choreography.
- **Easing:** slow out, gentle in (`power3.out`, `expo.out` for reveals). Nothing bounces or wobbles.
- **Durations:** micro-interactions 150–250 ms; reveals 600–900 ms; nothing loops faster than 4 s on screen.
- **The scrubbed film:** map scroll to frames by *accumulated camera motion*, not linearly, so the speed feels even.
  The camera is faster early in clip 1 and slower at the end of clip 2. The last frame of clip 1 and the first of
  clip 2 are the same shot; keep only one.
- **Reduced motion** (`prefers-reduced-motion`): no scrubbing, no particles. Show the three stills
  (`hero_b`, `hero_a`, `hero_c`) as a simple crossfade, with all copy visible.
- **Performance budget:** above-the-fold content usable within 2 s on a mid-range laptop. Load hero frames gradually
  (every 4th frame first, fill in the rest). ≤ 1 WebGL context. Pause any canvas that's off-screen.

## 8. Data the result screen receives (real shape from our pipeline)

```json
{
  "duration": 2731.4,
  "text": "okay so let's start with the budget ...",
  "turns": [
    { "speaker": "SPEAKER_00", "start": 12.40, "end": 15.10,
      "text": "okay so let's start with the budget",
      "words": [ { "word": "okay", "start": 12.40, "end": 12.71, "score": 0.93, "speaker": "SPEAKER_00" } ] },
    { "speaker": "SPEAKER_01", "start": 15.62, "end": 19.02, "text": "only if we keep the design review", "words": [] }
  ],
  "words": [ { "word": "okay", "start": 12.40, "end": 12.71, "score": 0.93, "speaker": "SPEAKER_00" } ],
  "timings": { "vad": 8.1, "cut_merge": 0.02, "transcribe": 61.3, "align": 14.9, "diarize": 22.4, "assign": 0.05 }
}
```

Arrays above are trimmed for brevity: in real data every turn's `words` holds all of that turn's words, and
`words` at the top level holds every word in the recording.
`turns` are what the transcript shows. `words` drive the karaoke highlight and click-to-seek. A word's `score` is
alignment confidence (0–1). You *may* fade very low-confidence words slightly, but it isn't required.
For mock data, build a realistic 3-speaker, about 6-minute meeting in this exact shape.

**Proposed API** (the backend teammate will confirm; the processing screen depends on it):
`GET /api/health` · `POST /api/jobs` (file) → `{ job_id }` · `GET /api/jobs/{id}` →
`{ status: queued|running|done|error, stage, error? }` · `GET /api/jobs/{id}/result` (JSON above) ·
`GET /api/jobs/{id}/result.srt|.txt`.

## 9. Technical constraints

- **Static front-end** (HTML/CSS/JS, built with Vite or similar), deployed on **Cloudflare Pages**. No server-side
  rendering, no login, no database.
- The backend is a **separate FastAPI service** on a free GPU host (e.g. Colab behind a tunnel), so its URL changes.
  The front-end reads the API base URL at runtime from `/config.json`. Never hard-code it.
- **Not Gradio and not Streamlit.** This is a fully custom front-end; that's a requirement of the project.

## 10. Assets we provide

| File | What it is |
|---|---|
| `assets/hero_b_boardroom.jpg` | Wide shot: empty boardroom at night, one mic lit red. 2688×1512. The first frame. |
| `assets/hero_a_live_mic.jpg` | The live gooseneck mic on walnut, dark space on the left. 2688×1512. Also the poster image. |
| `assets/hero_c_macro.jpg` | Macro of the grille and red ring. 2688×1512. The last frame, and the source for the dot field. |
| `assets/video/clip1_b_to_a_glide.mp4` | B → A camera move, 8 s, 24 fps, 1280×720 |
| `assets/video/clip2_a_to_c_pushin.mp4` | A → C push-in, 8 s, 24 fps, 1280×720 |
| `assets/video/hero_full_sequence_preview.mp4` | Both clips joined, for reference only |
| `assets/video/README.md` | How the clips were made and checked |

All three stills have deep blacks that may look slightly grey on some screens. Darken them toward `hero-black`
instead of brightening the page to match.

## 11. Research before you design

Look these up and use what you learn. Take the quality bar and the techniques; **don't copy the look of any site**.

- **Scroll-scrubbed product films:** Apple's AirPods Pro page; GSAP's
  [image-sequence scrub helper](https://gsap.com/docs/v3/HelperFunctions/helpers/imageSequenceScrub); Codrops'
  OPTIKKA case study (why frame sequences beat `<video>` for scrubbing).
- **Cinematic scroll + WebGL:** Codrops *Cinematic 3D Scroll Experiences with GSAP*; darkroom.engineering (the Lenis
  studio); Awwwards' *storytelling scroll* and *GSAP* collections; Site of the Day winners from 2026.
- **Voice products with a living visual:** Elva (an AI video editor whose WebGL persona reacts to voice). Study how
  restraint keeps it premium. Search Awwwards for other voice and audio products too.
- **Kinetic typography:** GSAP SplitText demos (Codrops, *From SplitText to MorphSVG*). Use editorial line reveals, not
  letter confetti.
- **Transcript UIs:** search for how professional transcript and caption editors lay out speaker turns, timestamps and
  playback. Ours should read like a well-set document, not a chat log.

## 12. Do not

- Purple-to-blue gradients, glowing blobs, glassmorphism cards, neon, lens flares, sparkle ✨ icons, "AI-powered"
  badges, robot or brain imagery, or a generic sound-wave logo.
- Inter-on-black with gradient text, or a three-column feature grid with icons.
- Fake metrics, fake testimonials, fake customer logos.
- Spinners, percentage bars without real data, or exclamation marks.
- Any settings, options, model pickers, language pickers or account UI.
- Red used for anything other than the live / on-record meaning.

## 13. Done means

- [ ] Landing page with all 7 sections, scroll choreography working in the prototype (a `<video>` scrub is fine for
      the prototype; production will use a frame sequence)
- [ ] Drop, processing and result states, with View Transitions between them
- [ ] All six failure states
- [ ] Desktop 1440 and mobile 390
- [ ] Reduced-motion version
- [ ] Result screen driven by mock data in the §8 shape, including click-to-seek and word highlighting
- [ ] Contrast as specified; full keyboard use (drop area, playback, transcript lines and export are all reachable,
      with visible `record-red` focus rings)
- [ ] A short list of the decisions you made that this brief left open
