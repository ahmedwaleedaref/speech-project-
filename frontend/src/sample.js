// A realistic three-speaker meeting in the backend's result shape (docs/deployment-handoff.md §5).
// Used by "Use the sample meeting" and by the mock API, so the UI can be built and demoed without a GPU.

const SCRIPT = [
  [0, 'Okay, let us start. Three things today: the launch date, the budget for the pilot, and who signs off on the vendor contract.'],
  [1, 'Before the date, can I give the update on the pilot? It changes the budget conversation.'],
  [0, 'Go ahead.'],
  [1, 'We ran it with two departments for three weeks. Usage was steady in the first one and dropped off in the second after the first week.'],
  [2, 'Do we know why it dropped?'],
  [1, 'Mostly onboarding. People did not know where to find the recordings after the meeting, so they stopped uploading them.'],
  [2, 'That is fixable. If the link goes out with the calendar invite, nobody has to look for it.'],
  [0, 'Good. Let us write that down as an action. Who owns it?'],
  [2, 'I can take it. I will talk to the calendar team this week and come back with a date.'],
  [0, 'Thank you. Now the launch date. We said the first of March. Is that still realistic?'],
  [1, 'Realistic if the vendor contract is signed by the end of this month. If it slips, March slips with it.'],
  [2, 'Legal has the draft. Their last note was about data retention, how long recordings are kept after the transcript is done.'],
  [0, 'What did we propose?'],
  [2, 'Thirty days, then deleted, unless the team asks to keep them. Legal wanted that in writing, not just in the settings.'],
  [1, 'That seems reasonable. I would rather say less and keep it than promise more than we can do.'],
  [0, 'Agreed. So the date holds if legal signs by the thirtieth. Budget next.'],
  [1, 'The pilot came in under. We spent about two thirds of what was set aside, mostly because the second department dropped off.'],
  [0, 'So we have room, but it is room we got by accident.'],
  [1, 'Right. I would not plan around it. If both departments had kept going, we would have used all of it.'],
  [2, 'Can we keep the remainder for the training sessions? That was the gap in the first place.'],
  [0, 'I like that. It ties the money to the problem we actually saw. Any objections?'],
  [1, 'None from me.'],
  [2, 'None.'],
  [0, 'Then it is agreed. Remainder goes to training. Last item: sign-off on the vendor.'],
  [1, 'Procurement needs one name, and it should be someone who was in the pilot.'],
  [0, 'I will sign. I was in both review meetings, so I can answer their questions.'],
  [2, 'Then I will send you the final draft as soon as legal returns it.'],
  [0, 'Good. To close: calendar link is with you, contract by the thirtieth, the remainder goes to training, and I sign. Anything else?'],
  [1, 'Only that we meet again after legal comes back, even if it is short.'],
  [0, 'Fine. Same time next week. Thank you, everyone.'],
];

const pad = (n, w = 2) => String(Math.floor(n)).padStart(w, '0');
const srtTime = (s) => `${pad(s / 3600)}:${pad((s % 3600) / 60)}:${pad(s % 60)},${pad(Math.round((s % 1) * 1000), 3)}`;

export function sampleResult(duration = 376) {
  let t = 4.2;
  const words = [];
  const turns = [];
  for (const [sp, text] of SCRIPT) {
    const speaker = `SPEAKER_0${sp}`;
    const start = t;
    const tw = [];
    for (const w of text.split(' ')) {
      const d = 0.16 + w.length * 0.055;
      const word = { word: w, start: t, end: t + d, score: 0.9, aligned: true, speaker };
      tw.push(word); words.push(word);
      t += d + 0.07;
    }
    turns.push({ speaker, start, end: t, text, words: tw });
    t += 0.7 + (text.length % 5) * 0.35;
  }
  const k = (duration - 4) / t;
  const r = (x) => Math.round(x * k * 1000) / 1000;
  for (const w of words) { w.start = r(w.start); w.end = r(w.end); }
  for (const tn of turns) { tn.start = r(tn.start); tn.end = r(tn.end); }
  return {
    language: 'en', duration_s: duration, model_id: 'WalledExodia1/whisper-small-ami-en',
    text: turns.map((x) => x.text).join(' '), turns, words,
    srt: turns.map((x, i) => `${i + 1}\n${srtTime(x.start)} --> ${srtTime(x.end)}\n${x.text}\n`).join('\n'),
    lines: turns.map((x) => `${x.speaker} [${x.start.toFixed(2)}–${x.end.toFixed(2)}]: ${x.text}`).join('\n') + '\n',
    timings_s: { vad: 8.1, cut_merge: 0.02, transcribe: 61.3, align: 14.9, diarize: 22.4, assign: 0.05 },
  };
}
