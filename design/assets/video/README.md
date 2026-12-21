# Hero scroll sequence (Onrecord landing page)

One continuous camera move, played forward and backward as the visitor scrolls:
empty boardroom at night → glide down the table to the one live microphone → push into its grille.

| File | What it is |
|---|---|
| `clip1_b_to_a_glide.mp4` | Wide boardroom (`../hero_b_boardroom.jpg`) → live mic (`../hero_a_live_mic.jpg`). 8 s, 24 fps, 1280×720. |
| `clip2_a_to_c_pushin.mp4` | Live mic → macro grille (`../hero_c_macro.jpg`). 8 s, 24 fps, 1280×720. |
| `clip2_a_to_c_pushin_backup.mp4` | Second-best take of clip 2, also clean. |
| `hero_full_sequence_preview.mp4` | Clip 1 + clip 2 joined, for previewing the whole move. Not for the site. |
| `clip*_contact_sheet.jpg` | 10 evenly spaced frames of each final clip. |

## How they were made

Google Flow, **Frames** mode (first and last frame given), Veo 3.1 Lite, 720p, 8 s.
Stills generated with Gemini (Nano Banana 3), 2688×1512.

## How they were checked

Every take was downloaded and scored frame by frame (scripts kept outside the repo):

- starts on its first still and ends on its last still (SSIM ≥ 0.94 at both ends)
- no cuts or jumps (no frame-to-frame change above 4× the clip's median)
- only one microphone and one red ring in every frame (contact sheets + frame-by-frame sheets reviewed by eye)
- the red ring never dims or blinks (no frame below 25% of its local brightness)
- the ring never touches the frame edge (closest: 15% of the height)
- the join between clip 1 and clip 2 is smaller than a normal frame step

| Round | Takes | Passed | Why the others failed |
|---|---|---|---|
| Clip 2, Omni 1.2 Flash | 4 | 0 | a second microphone appears in all four |
| Clip 2, Veo 3.1 Lite | 4 | 0 kept | a jump cut; a ghosted crossfade; one stalls for its last 2 s; the best one blinks its ring for 6 frames |
| Clip 1, Veo 3.1 Lite | 4 | 1 | three end too far from the live-mic still, one also blinks its ring |
| Clip 2 again, Veo, prompt pinning the ring and the framing | 4 | 2 | one blinks its ring; one crops the ring at the frame edge |

Flow credits used: 240.

## Using them on the site

- Extract each clip to an image sequence (e.g. WebP, ~1280 px wide) and draw it on a `<canvas>` driven by scroll.
  Don't scrub a `<video>` element: browsers decode backwards poorly.
- The last frame of clip 1 and the first frame of clip 2 are the same shot. Keep only one of them.
- The camera is faster early in clip 1 and slows at the end of clip 2. To make scroll speed feel even, map scroll
  position to frames by accumulated motion, not linearly.
