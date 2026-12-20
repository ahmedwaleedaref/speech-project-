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

Desktop. Lengths are scroll distances. The page is told in six chapters:
**01 The room · 02 The voice · 03 The voices · 04 The record · 05 How it works · 06 Yours.**

### 5.0 The recording frame (on screen for the whole landing page)

The whole site is framed as **a recording in progress**. It's a thin HUD in Geist Mono, 11–12 px, in `ink-muted` on
paper and 40% white on dark:

- **Corners:** small registration crosses (`+`) at the four corners of the viewport, inset 24 px. They're the marks a
  printer uses to align a page, and our output *is* a printed record.
- **Top left:** the `● on record` wordmark. **Top right:** **Drop a recording**, a `Sound off` toggle, and
  **Skip the film**, which jumps straight to the drop area. The product is always one click away.
- **Top centre: a running timecode** `● REC 00:00:12:04`, driven by scroll position: scrolling is time passing in
  the meeting. When scrolling stops, the timecode stops and the dot stops blinking.
- **Right edge:** a hairline vertical progress rail with one tick per chapter. The current chapter's name appears
  next to its tick (`03 The voices`).
- **Bottom left:** the current chapter as `03 — Chapter` (the number in red) above a large chapter title, which
  changes with a masked line reveal.

The HUD is the frame of the experience, not decoration. Keep it hairline-thin, in two colours at most.

### 01 · The room: the opening and the film (≈ 350 vh, pinned)

- **The preload is the first shot.** The hero needs about 380 frames. While they load, the screen is black with only
  the HUD showing: the REC dot blinking, and a centred mono line *Setting up the room* over a **segmented 12-cell bar**
  that fills as frames really arrive (`128 / 383`). When it's ready, the bar collapses into one red dot, placed
  **exactly where the microphone's ring sits in the first frame**, and the boardroom fades up around it. The logo dot
  becomes the live microphone. Load the first frame and every 4th frame first; never hold the user longer than about
  3 s. Start with what's loaded and fill in the rest.
- **The film.** Our footage (`assets/video/clip1_b_to_a_glide.mp4` + `clip2_a_to_c_pushin.mp4`), scrubbed by scroll
  as an image sequence on `<canvas>`. It's one continuous move: the empty boardroom at night → a glide down the table
  to the one live mic → a push into its grille.
- **The red signal never leaves the screen.** A small reticle (a thin `tally-red` ring with a dot) locks onto the
  microphone's red light throughout the film. `assets/video/ring_track.json` gives its position in every frame. After
  the film, the reticle detaches and becomes the anchor of every later chapter: the cursor of the waveform, then the
  playhead of the record. One red signal runs through the whole page.
- **Copy, in the dark space on the left:** the headline (Instrument Serif, very large) **Every voice, on record.**
  revealed line by line with [SplitText](https://gsap.com/docs/v3/Plugins/SplitText/) masks. Subline: *Drop a
  meeting recording. Get back who said what, and when.* Then the **Put it on record** button. As the camera moves,
  short lines come and go: *Every meeting has a record.* → *Most of it is never written down.* → *Not anymore.*
- **A live layer over the film**, in the shared WebGL canvas: animated grain, plus a soft bloom on the ring that swells
  slightly when the cursor comes near, as if the mic picked you up.
- **Sound** (off by default; toggled in the HUD): room tone, the faint air of an empty room, that gets closer and
  warmer as the camera nears the mic (the "proximity effect" of real microphones), with a low hum at the grille.
  No music.

### 02 · The voice: film becomes print (≈ 150 vh)

The film ends on the macro of the grille. That last frame is then **re-rendered live as an ordered-dither halftone**
(Bayer 8×8, a shader in the shared canvas). The photograph resolves into a screen of dots whose pattern *is* the
grille's mesh: sound turning into print. The dots then lift off into a free **dot field** and gather into a
horizontal waveform, with the red reticle riding its crest.

- **Send a wave:** clicking or tapping anywhere on the dot field sends a ripple through it, like a pressure wave from
  a voice (with a soft tick if sound is on). Moving the pointer displaces nearby dots gently.

### 03 · The voices: threads (≈ 150 vh)

The waveform splits into **three coloured threads**, one per speaker (speaker-1…3), drifting apart like lanes,
labelled in Geist Mono `SPEAKER 1 · SPEAKER 2 · SPEAKER 3`. Hovering a thread brightens it and lets the others
recede. This shows diarization (telling voices apart) without a word of jargon.

### 04 · The record: paper (≈ 200 vh)

- **The halftone inverts.** Light dots on black become ink dots on paper as the background turns to `paper`. It's the
  cleanest possible dark-to-light transition, and it's still the same dots. The threads straighten into ruled lines
  and become a real transcript: speaker names, mono timestamps, text.
- **Live sample:** a ▶ *Play a real meeting* control plays a 30–45 s excerpt from the public AMI Meeting Corpus, shown
  with our pipeline's real output. **Each word lights up as it's spoken** (we have word-level timestamps), the red
  reticle is the playhead, and the speaking thread pulses with the actual audio level (Web Audio `AnalyserNode`). We'll
  supply the excerpt and its JSON; until then, use mock data in the §8 shape. Under it: *Sample: AMI Meeting Corpus,
  CC BY 4.0.*
- **The page's only typographic ornament:** in body copy, the words *who*, *what* and *when* are set in Geist Mono
  inside hairline boxes with tiny registration crosses at their corners.

### 05 · How it works (≈ 100 vh, on paper)

A numbered list over hairline rules: `01 Listen` (find the speech), `02 Write` (transcribe it), `03 Time` (place
every word), `04 Attribute` (tell voices apart). As each row scrolls into focus it opens to show a tiny looping
illustration in the page's own language: dots, threads, the reticle. **Don't invent numbers**; if figures appear
later, we'll supply them from our evaluation.

### 06 · Yours: the last call

A large drop area on paper framed by registration crosses: *Put it on record.* Accepted formats are listed quietly
underneath.

**Footer:** the wordmark, *Every voice, on record.*, the AMI credit, and a one-line note on what happens to uploads
(wording to come from the backend team; leave a placeholder and don't promise anything).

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
- People switch tabs while they wait, so **the browser tab shows the status too**. The title changes with the stage
  (`● Writing it down · 03:12 — Onrecord`, then `● On record — meeting.m4a`), and the favicon's dot breathes while
  working and turns solid when done.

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
  plain WebGL for the effects layer. CSS scroll-driven animations now work in all major browsers, so use them for
  simple fades and parallax and keep GSAP for choreography.
- **One shared WebGL canvas** draws the grain, the ring bloom, the halftone and the dot field. Hand the scene from one
  effect to the next rather than stacking canvases.
- **Easing:** slow out, gentle in (`power3.out`, `expo.out` for reveals). Nothing bounces or wobbles.
- **Durations:** micro-interactions 150–250 ms; reveals 600–900 ms; nothing loops faster than 4 s on screen.
- **The scrubbed film:** map scroll to frames by *accumulated camera motion*, not linearly, so the speed feels even.
  The camera is faster early in clip 1 and slower at the end of clip 2. The last frame of clip 1 and the first of
  clip 2 are the same shot; keep only one.
- **Reduced motion** (`prefers-reduced-motion`): no scrubbing, no particles, no halftone animation, the timecode
  static. Show the three stills (`hero_b`, `hero_a`, `hero_c`) as a simple crossfade, with all copy visible.
  **Skip the film** in the HUD does the same for anyone, at any time.
- **Performance budget:** above-the-fold content usable within 2 s on a mid-range laptop. Load hero frames gradually
  (every 4th frame first, fill in the rest). One WebGL context. Pause anything that's off-screen. If WebGL isn't
  available, fall back to the stills and a static halftone image.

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
| `assets/video/ring_track.json` | The red ring's position in all 383 frames of the joined film (clip 2's first frame dropped as the duplicate): `[x, y, radius]` as fractions of the frame width/height. Drives the reticle. Checked by eye at 12 points from the 5-pixel speck in the wide shot to the full ring in the macro. |
| `assets/video/README.md` | How the clips were made and checked |

All three stills have deep blacks that may look slightly grey on some screens. Darken them toward `hero-black`
instead of brightening the page to match.

## 11. Research before you design

We studied these live, in December 2026. They're recent and mostly by independent studios and solo design
engineers, not big brands. Learn from the craft and the techniques; **don't copy the look of any of them**.

| Site | What it does well | What we took |
|---|---|---|
| [Yogi Suria — One Thread](https://ysuriadesign.co/) (Awwwards Site of the Day) | A portfolio told as one continuous scroll-driven 3D story in six chapters, joined by a single glowing red thread. Chapter index, `05 / 06` counter and tick rail; a fixed centre reticle; a sound toggle and an *Enter with sound / muted* gate; a link to a basic version. | The chapter HUD, the red signal that never leaves the screen, sound as part of the story, and "Skip the film". |
| [AstroDither](https://astrodither.robertborghesi.is/) by Robert Borghesi | A three.js / WebGPU experiment combining dithering and a fluid simulation. A running timecode and mono micro-labels in the corners; the browser tab's title changes with state. | Halftone/dither as a rendering style (film → print), the timecode HUD, and a tab title that shows status. *Its neon look is exactly what we avoid.* |
| [Continuance](https://continuance.ai/) | An immersive site for a novel. Its preloader is a typed "system boot" with labelled panels and a segmented progress bar. | Turning the necessary frame preload into the opening shot. |
| [booleanSequence](https://booleansequence.niceunderground.xyz/) by niceunderground | A two-colour (red/black) generative grid of `+`/`−` cells. Scroll zooms into giant type, and you click the pixels to send a wave through the grid. Key words are boxed inline in mono, and there's a real "Skip to content" link. | Click-to-send-a-wave, boxed key words, and how much strength two colours can carry. |
| [Ethiack](https://ethiack.com/) (Awwwards Site of the Day) | A B2B AI-security product that still gets the award. It uses a pixel display face, crosshair registration marks on framed panels, a mono `01 / 04` counter and scan-line textures. | Proof that a business product can be this crafted; registration crosses as a framing device. |
| [Augen](https://augen.pro/) | A premium AI-hardware brand with no WebGL at all: Lenis smooth scroll, product renders sliding in from the sides, backgrounds switching white → grey → black, numbered sections over hairline rules, superscript product names. | Restraint and typographic precision for "How it works" and the result screen. |

**Techniques to read up on:** Codrops *Efecto: building real-time ASCII and dithering effects with WebGL shaders*
(Jan 2026) and *Animating 160,000 cubes in three.js to visualize dithering* (Apr 2026) for the halftone; Codrops
*3D Typing Effects with Three.js* for sampling an image into particles; GSAP's
[image-sequence scrub helper](https://gsap.com/docs/v3/HelperFunctions/helpers/imageSequenceScrub) and Codrops'
OPTIKKA case study for the film; GSAP SplitText demos for editorial line reveals.

**Then find your own.** Before designing, browse Awwwards Sites of the Day from the last three months and
[recent.design](https://recent.design) (formerly Godly), especially its micro-interaction posts: buttons, loaders,
transitions. Pick at least five more references that fit *this* concept, and tell us what you took from each.

## 12. Do not

- Purple-to-blue gradients, glowing blobs, glassmorphism cards, neon, lens flares, sparkle ✨ icons, "AI-powered"
  badges, robot or brain imagery, or a generic sound-wave logo.
- Inter-on-black with gradient text, or a three-column feature grid with icons.
- Fake metrics, fake testimonials, fake customer logos.
- Spinners, percentage bars without real data, or exclamation marks.
- Any settings, options, model pickers, language pickers or account UI.
- Red used for anything other than the live / on-record meaning.
- Copying the look of any site in §11. Take the technique, never the style; AstroDither's neon palette especially.
- A halftone that reads as retro pixel art or a game. It should look like print: fine, even, ink-like.
- Sound that starts without the visitor turning it on.

## 13. Done means

- [ ] Landing page with all six chapters, scroll choreography working in the prototype (a `<video>` scrub is fine for
      the prototype; production will use a frame sequence)
- [ ] The recording frame (§5.0): registration crosses, scroll-driven timecode, chapter rail and chapter titles
- [ ] The preload as the opening shot, collapsing into the red dot at the ring's position
- [ ] The reticle following `ring_track.json` through the film, then carried through chapters 02–04 as cursor and
      playhead
- [ ] Film → halftone → dot field → threads → halftone inverted onto paper, as one continuous transformation
- [ ] Click or tap sends a wave through the dot field
- [ ] Sound off by default, with the toggle in the HUD; **Skip the film** works from anywhere
- [ ] Tab title and favicon showing the processing stage
- [ ] Drop, processing and result states, with View Transitions between them
- [ ] All six failure states
- [ ] Desktop 1440 and mobile 390
- [ ] Reduced-motion version
- [ ] Result screen driven by mock data in the §8 shape, including click-to-seek and word highlighting
- [ ] Contrast as specified; full keyboard use (drop area, playback, transcript lines and export are all reachable,
      with visible `record-red` focus rings)
- [ ] A short list of the decisions you made that this brief left open
