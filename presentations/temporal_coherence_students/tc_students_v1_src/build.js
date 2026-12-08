// Students' talk: "Changing together". House kit: research-talk-deck/assets/house.js.
const path = require("path");
const H = require(process.env.HOUSE)({ title: "Changing together", assets: "assets", author: "Meysam A. Sardari" });
const { C, F, SW, SH } = H;
const SHD = () => ({ type: "outer", color: "000000", blur: 10, offset: 1, angle: 90, opacity: 0.65 });
let vid = 0;
function panelFilm(s, file, x, y, w, h) {               // a film inside a content slide; plays on the next click
  const fs = require("fs");
  const poster = path.join("assets", file.replace(/\.mp4$/, "_poster.png"));
  const name = `film_${++vid}`;
  s.addMedia({ type: "video", path: path.join("assets", file), x, y, w, h, objectName: name,
    cover: "data:image/png;base64," + fs.readFileSync(poster).toString("base64") });
  return name;
}
const FILM = [0.6, 1.6, 7.6, 4.275];
const BAND = (s, t) => H.band(s, t, 0.6, 5.95, 12.13, { h: 0.75, fs: 20 });
const CRED = (s, t) => H.credit(s, t, 0.6, 6.73, 12.1, false);

// 1 -- cold open: a room full of voices, then one
let s = H.art(C.BLACK);
const ph = H.img(s, "party_graded.jpg", 0, 0, SW, SH, "A crowded reception", { shadow: false });
const fo = H.img(s, "party_focus.jpg", 0, 0, SW, SH, "The same room, with one group in focus", { shadow: false });
const a1 = H.audio(s, "party_babble.mp3", -1.3, 0.3, 0.6);
const a2 = H.audio(s, "party_focus.mp3", -1.3, 1.1, 0.6);
const l1 = H.text(s, "A room full of voices.", 0.8, 5.2, 10, 0.8, { fontFace: F.THIN, fontSize: 44, color: C.WHITE, shadow: SHD() });
const l2 = H.text(s, "And yet you can follow just one.", 0.8, 5.2, 11, 0.8, { fontFace: F.THIN, fontSize: 44, color: C.WHITE, shadow: SHD() });
const l3 = H.text(s, "How does your brain turn everyone else down?", 0.84, 6.05, 11, 0.5, { fontFace: F.BODY, fontSize: 22, color: "E4E2DC", shadow: SHD() });
const tk = H.takeaway(s, ["The cocktail party problem"], 0.8, 0.8, 8, { dark: true });
const cr1 = H.credit(s, "Photo: U.S. Navy, public domain, via Wikimedia Commons. Voices: computer speech.", 6.6, 7.08, 6.3, true);
H.step("click"); H.fx(ph.n, "fade_in", 0, 2200); H.fx(a1, "play", 0, 1); H.fx(l1, "fly_in", 1300, 1500, { dx: 0, dy: 0.02, fdur: 1100 }); H.fx(cr1, "fade_in", 1800, 900);
H.step("click"); H.fx(a1, "stop", 0, 1); H.fx(a2, "play", 0, 1); H.fx(fo.n, "fade_in", 0, 1700); H.fx(l1, "fade_out", 0, 600);
H.fx(l2, "fly_in", 1000, 1400, { dx: 0, dy: 0.02, fdur: 1000 });
H.step("click"); H.fx(l3, "fly_in", 0, 1200, { dx: 0, dy: 0.015, fdur: 900 });
H.step("click"); H.fx(tk, "fade_in", 0, 900);
H.notes(s,
  "[Lights down; the screen stays black.] [Click: the room, and its noise.] Imagine you are at a party. Dozens of people, all talking at once, " +
  "music, glasses. All of it arrives at your ears as one single, messy sound wave. " +
  "[Click: one group comes into focus.] And yet you can follow just one person. The others do not disappear, but somehow they fade into the background. " +
  "[Click] How does your brain do that? How does it turn everyone else down? " +
  "[Click] This is called the cocktail party problem. Colin Cherry gave it that name in 1953, and it is still not fully solved, " +
  "not by neuroscience, and not by computers. Today I want to show you one idea about how the brain solves it, and how you helped us test it.");

// 2 -- title
s = H.art("bg_dark.jpg");
const tt = H.text(s, "Changing together", 0.9, 2.45, 11.5, 1.2, { fontFace: F.DISPLAY, fontSize: 64, color: C.WHITE });
const st = H.text(s, "How your brain decides which sounds belong together", 0.95, 3.68, 11.5, 0.6, { fontFace: F.BODY, fontSize: 22, color: C.WARM });
const rl = H.rule(s, 0.95, 4.62, 0.6, { color: C.RED_D, pt: 1.5 });
const by = H.text(s, "A listening experiment in Shihab Shamma’s lab, University of Maryland", 0.95, 4.82, 11, 0.4, { fontFace: F.MEDIUM, fontSize: 15, color: C.GREY_D });
const me = H.text(s, "Meysam A. Sardari", 0.95, 5.22, 11, 0.4, { fontFace: F.HEAD, fontSize: 16, color: C.PAPER });
H.step("auto"); H.fx(tt, "zoom_in", 200, 1600, { s0: 108, fdur: 1100 }); H.fx(st, "fly_in", 1100, 1200, { dx: 0, dy: 0.015, fdur: 900 });
H.fx(rl, "wipe_in", 1900, 600, { dir: "right" }); H.fx([by, me], "fade_in", 2200, 900);
H.notes(s, "The title of this talk is the answer, in two words: changing together. Your brain decides which sounds belong together by watching how they change. " +
  "Let me show you what I mean, with a car.");

// 3 -- a passing car
s = H.content(["Prologue", "A car passes"], "A passing car: everything changes at once", "The Doppler effect");
const v3 = panelFilm(s, "car_pass.mp4", ...FILM);
const c31 = H.col(s, null, "Loudness", "rises as it nears, peaks as it passes, then fades", 8.5, 1.6, 4.23, 1.18);
const c32 = H.col(s, null, "Pitch", "drops as it goes by: the Doppler effect", 8.5, 2.93, 4.23, 1.18);
const c33 = H.col(s, null, "Direction", "sweeps from your left to your right", 8.5, 4.26, 4.23, 1.18);
const b3 = BAND(s, [H.red("One car, many features. "), "They rise and fall in step, so you hear one car."]);
const k3 = CRED(s, "Film and sound: simulated from the physics of a car passing at about 86 km/h, 6 m away (distance, Doppler shift, arrival time at each ear).");
H.anim(v3, 0, 700); [c31, c32, c33].forEach((c, i) => H.anim(c, 500 + i * 300, 600)); H.anim(b3, 1500, 700); H.anim(k3, 1700, 600);
H.step("click"); H.fx(v3, "play", 0, 1);
H.notes(s,
  "Here is a car driving past you. You are the red dot. [Click: the film plays, with sound. Let it run.] " +
  "Listen to how much changes. The loudness rises as it comes closer and fades as it leaves. The pitch drops just as it passes, the familiar " +
  "neee-owww: that is the Doppler effect. And the direction sweeps from your left to your right. On the left you see the sound itself: every " +
  "harmonic of the engine bends down at the same moment, and gets louder and softer at the same moment. " +
  "So the sound is changing all the time. But it is changing together. Every feature of the car rises and falls in step. That is why you hear one car, " +
  "and not a loudness here, a pitch there and a direction somewhere else. (Film: simulated, 24 m/s at 6 m; the drawn wavefronts are slowed down so you can see them crowd ahead of the car.)");

// 4 -- temporal coherence
s = H.content(["The idea", "Temporal coherence"], "What changes together belongs together", "Shamma, Elhilali & Micheyl, 2011");
const g4 = H.img(s, "tc_coherence.gif", ...FILM, "Frequency channels: those that rise and fall together take the same colour");
const m4 = H.meme(s, "tc_cartoon.png", 8.75, 1.5, 3.8, 4.25, -2, "Cartoon: if it changes together, it must belong together");
const b4 = BAND(s, [H.red("Co-variation is the cue: "), "channels that rise and fall together become one source."]);
const k4 = CRED(s, "Illustration. Elhilali et al. (2009), Neuron; Shamma, Elhilali & Micheyl (2011), Trends in Neurosciences.");
H.anim(g4.n, 0, 700); H.anim(b4, 900, 700); H.anim(k4, 1100, 600);
H.step("click"); H.pop(m4);
H.notes(s,
  "This is the idea. Your inner ear splits every sound into many frequency channels, like the keys of a piano. Each channel goes up and down " +
  "over time. The brain watches all of them, and asks a simple question: which channels rise and fall together? " +
  "Those, it binds into one source; those that do their own thing, it assigns to something else. Watch the colours: after a few seconds, the channels " +
  "that move together turn the same colour. Two sources, pulled apart only by how they change over time. This idea is called temporal coherence, " +
  "and it comes from our lab, Shihab Shamma's, together with Mounya Elhilali and Christophe Micheyl. [Click] Or, as our cartoon neurons put it: if it " +
  "changes together, it must belong together.");

// 5 -- the test: comodulation masking release
s = H.content(["The test", "Comodulation masking release"], "Grouping makes a hidden tone easier to hear", "Hall, Haggard & Fernandes, 1984");
const v5 = panelFilm(s, "cmr_demo.mp4", ...FILM);
const c51 = H.col(s, null, "Listen twice", "the same faint tone, at the same level, in two kinds of noise", 8.5, 1.6, 4.23, 1.18);
const c52 = H.col(s, null, "First", "five noise bands flicker each on their own", 8.5, 2.93, 4.23, 1.18);
const c53 = H.col(s, null, "Then", "the same bands flicker together", 8.5, 4.26, 4.23, 1.18);
const b5 = BAND(s, [H.red("Change together, hear more: "), "when the bands are grouped, the tone stands out."]);
const k5 = CRED(s, "Sounds: real stimuli from the experiment; brighter bursts are louder, green marks the tone. Hall, Haggard & Fernandes (1984), J. Acoust. Soc. Am.");
H.anim(v5, 0, 700); [c51, c52, c53].forEach((c, i) => H.anim(c, 500 + i * 300, 600)); H.anim(b5, 1500, 700); H.anim(k5, 1700, 600);
H.step("click"); H.fx(v5, "play", 0, 1);
H.notes(s,
  "How do you test an idea like this in the lab? Here is a classic trick from 1984, called comodulation masking release. " +
  "There is a faint beep, a pure tone, hidden in noise. The noise is made of five narrow bands, from low to high. [Click: play.] " +
  "In the first sound the bands flicker independently, each on its own. In the second, the very same kind of bands flicker together. " +
  "The tone is exactly as loud both times. But most people hear it much more easily the second time. " +
  "Why? Because the bands that change together are grouped into one object, and the tone, which does not share their flicker, stands out from it. " +
  "Grouping does not just organise what we hear; it changes what we can hear at all.");

// 6 -- what you did
s = H.content(["The experiment", "What you did"], "Three sounds. One had the beep. Which one?", "");
const v6 = panelFilm(s, "task_trial.mp4", ...FILM);
const lc6 = H.listCard(s, ["You picked the sound with the beep: 1, 2 or 3.", "Two right in a row: the beep got softer. One miss: louder.",
  "It settles at your threshold: the softest beep you can still hear."], 8.5, 1.6, 4.23, 3.84, { head: "How it worked", fs: 16, gap: 12 });
const b6 = BAND(s, [H.red("Two thresholds: "), "bands grouped and not grouped. The gap is what grouping gave you."]);
const k6 = CRED(s, "Eleven conditions, interleaved, 32 trials each; about 40 minutes. The two-down, one-up rule settles near 71% correct.");
H.anim(v6, 0, 700); H.anim(lc6, 600, 700); H.anim(b6, 1400, 700); H.anim(k6, 1600, 600);
H.step("click"); H.fx(v6, "play", 0, 1);
H.notes(s,
  "This is exactly what you did in the booth. [Click: play.] Each trial had three sounds. One of them, here the second, had the beep. " +
  "You told us which one. When you were right twice in a row, the next beep was a little softer; when you missed, it got louder. " +
  "So the beep homes in on your limit, the softest beep you can still pick out. That is your threshold. " +
  "We measured it with the bands changing together and with the bands changing independently. The difference between the two is the benefit of grouping, in decibels.");

// 7 -- the twist
s = H.content(["The experiment", "The twist"], "Then we nudged the bands out of step", "");
const v7 = panelFilm(s, "dt_steps.mp4", ...FILM);
const c71 = H.col(s, null, "Same noise", "the same bursts and the same flicker in every row", 8.5, 1.6, 4.23, 1.18);
const c72 = H.col(s, null, "Only the timing changes", "each band starts a little later: 0, 5, 10, 20 or 40 ms", 8.5, 2.93, 4.23, 1.18);
const c73 = H.col(s, null, "Tiny shifts", "even 40 ms is far shorter than a blink", 8.5, 4.26, 4.23, 1.18);
const b7 = BAND(s, [H.red("The question: "), "how far out of step can the bands drift before the brain stops binding them?"]);
const k7 = CRED(s, "Sounds: real stimuli from the experiment, the same noise at every step. The last burst, which carries the tone, always stays in step.");
H.anim(v7, 0, 700); [c71, c72, c73].forEach((c, i) => H.anim(c, 500 + i * 300, 600)); H.anim(b7, 1500, 700); H.anim(k7, 1700, 600);
H.step("click"); H.fx(v7, "play", 0, 1);
H.notes(s,
  "Now the twist, and the reason for this experiment. We kept the noise exactly the same, the same bursts and the same flicker, " +
  "and only nudged the bands out of step: each band starts a few milliseconds after the next one. [Click: play.] Zero, five, ten, twenty, forty milliseconds. " +
  "Listen to how the crisp burst turns into a little ripple. These are tiny shifts: forty milliseconds is far shorter than the blink of an eye. " +
  "So the question is: how far out of step can the bands drift before your brain stops treating them as one? In other words: how long is the brain's " +
  "window for deciding that two things change together?");

// 8 -- every condition (the figure)
s = H.content(["The experiment", "Every condition"], "Together or independent, at five timing steps", "");
const f8 = H.fig(s, "p_rep_grid", 0.6, 1.55, 5.6, 4.32, "All conditions: comodulated and independent noise at onset shifts of 0 to 40 ms");
const c81 = H.col(s, null, "Comodulated (left)", "all five bands get louder and softer together", 6.55, 1.6, 6.18, 1.2);
const c82 = H.col(s, null, "Independent (right)", "each band gets louder and softer on its own", 6.55, 2.95, 6.18, 1.2);
const c83 = H.col(s, null, "Rows: the onset shift", "the bands drift apart by 0 to 40 ms; the last burst, with the tone, stays in step", 6.55, 4.3, 6.18, 1.45);
const b8 = BAND(s, [H.red("The prediction: "), "grouping helps only while the bands stay close enough in time."]);
const k8 = CRED(s, "Colour: burst level, darker is louder. Green: the 1-kHz tone. Generated examples; the same noise is reused in every row.");
H.anim(f8.n, 0, 700); [c81, c82, c83].forEach((c, i) => H.anim(c, 500 + i * 300, 600)); H.anim(b8, 1500, 700); H.anim(k8, 1700, 600);
H.notes(s,
  "Here is the whole design on one page. Each little bar is one burst of noise in one band; darker means louder. On the left, comodulated: in each " +
  "column all five bands share the same loudness. On the right, independent: every band does its own thing. Going down the rows, the bands drift " +
  "further apart in time, from zero to forty milliseconds. The green mark is the tone, always in the last burst, which always stays in step. " +
  "You heard all of these, mixed together, plus the tone's band on its own as a reference. If temporal coherence is right, grouping should help only " +
  "while the bands stay close enough in time.");

// 9 -- what we expect
s = H.content(["What we expect", ""], "Two answers the data can tell apart", "Illustration, not data");
const ax9 = H.img(s, "pred_axes.png", 0.6, 1.55, 7.2, 4.36, "Axes: benefit of grouping against the onset shift");
const p91 = H.img(s, "pred_short.png", 0.6, 1.55, 7.2, 4.36, "Prediction: a short window", { shadow: false });
const p92 = H.img(s, "pred_long.png", 0.6, 1.55, 7.2, 4.36, "Prediction: a long window", { shadow: false });
const c91 = H.col(s, null, "A short window", "binding needs near-perfect timing: the benefit is gone by about 10 ms", 8.2, 1.6, 4.53, 1.55, { hcol: C.RED });
const c92 = H.col(s, null, "A long window", "the brain integrates over longer stretches: the benefit survives 40 ms", 8.2, 3.3, 4.53, 1.55, { hcol: "2166AC" });
const b9 = BAND(s, [H.red("Your thresholds decide "), "how long the brain waits before calling two sounds “together”."]);
H.anim(ax9.n, 0, 700); H.anim(b9, 800, 700);
H.step("click"); H.fx([p91.n, ...c91], "fade_in", 0, 800);
H.step("click"); H.fx([p92.n, ...c92], "fade_in", 0, 800);
H.notes(s,
  "So what could we find? Here are two possible answers; these curves are an illustration, not data. Up is the benefit of grouping, in decibels; " +
  "to the right, the bands drift further out of step. [Click] One possibility: the brain's window is short. Binding needs near-perfect timing, and the " +
  "benefit collapses within about ten milliseconds. [Click] The other: the window is long. The brain integrates over longer stretches, and the benefit " +
  "survives even forty milliseconds of drift. These two answers point to different mechanisms in the brain, and your thresholds are what decide between them.");

// 10 -- why it matters
s = H.art("bg_dark.jpg");
const t10 = H.text(s, "Why it matters", 0.8, 0.8, 11, 0.8, { fontFace: F.HEAD, fontSize: 34, color: C.WHITE });
const cols = [["Hearing aids and implants", "They change the timing of sounds. Knowing the brain’s window tells engineers what they must keep."],
  ["Noisy rooms, ageing ears", "Following one voice in noise gets harder with age; timing cues are part of the reason."],
  ["Machines that listen", "The same rule, group what changes together, helps computers pull one voice out of a crowd."]];
const boxes10 = cols.map(([h, b], i) => {
  const x = 0.8 + i * 3.97;
  return [H.box(s, x, 1.95, 3.72, 2.5, { fill: "1C1C1C", tr: 0, line: C.HAIR_D }),
    H.text(s, h, x + 0.26, 2.15, 3.2, 0.75, { fontFace: F.HEAD, fontSize: 17, color: C.WHITE }),
    H.text(s, b, x + 0.26, 2.98, 3.2, 1.4, { fontSize: 15, color: C.GREY_D })];
});
const q10 = H.text(s, "Your brain listens for what changes together.", 0.8, 5.05, 11.7, 0.7, { fontFace: F.SERIF, fontSize: 30, color: C.WARM });
const r10 = H.rule(s, 0.82, 4.9, 0.5, { color: C.RED_D, pt: 1.5 });
const th10 = H.text(s, "Thank you for listening, in the booth and today.", 0.82, 5.85, 11.5, 0.6, { fontFace: F.THIN, fontSize: 28, color: C.WHITE });
H.step("auto"); H.fx(t10, "fly_in", 0, 900, { dx: 0, dy: 0.012, fdur: 700 });
boxes10.forEach((b, i) => H.fx(b, "fade_in", 500 + i * 350, 700));
H.step("click"); H.fx(r10, "wipe_in", 0, 500, { dir: "right" }); H.fx(q10, "fly_in", 200, 1100, { dx: 0, dy: 0.015, fdur: 900 }); H.fx(th10, "fade_in", 1300, 1000);
H.notes(s,
  "Why does this matter beyond the lab? Three reasons. Hearing aids and cochlear implants change the timing of sounds; if we know how precise the " +
  "brain's window is, we know what they must preserve. Second, following one voice in a noisy room gets harder as we age, and timing cues are part of " +
  "the reason. Third, machines: the same rule, group what changes together, is used to help computers pull one voice out of a crowd. " +
  "[Click] So the next time you follow a friend's voice across a noisy room, remember: your brain is listening for what changes together. " +
  "Thank you for listening, in the booth and today. I am happy to take questions.");

// 11 -- credits
s = H.art(C.NEAR_BLACK);
const cred = [
  "Photo: reception at the U.S. Embassy, Manila. U.S. Navy photo, public domain, via Wikimedia Commons.",
  "Voices in the opening: macOS speech synthesis. Car film and sound: simulated (Doppler shift, distance, interaural timing).",
  "Task sounds and figure: the experiment’s own stimuli (five 20-Hz-wide noise bands, 0.25 to 4 kHz; 50-ms bursts at 5 Hz).",
  "Cartoon: lab illustration.",
  "Cherry, E. C. (1953). J. Acoust. Soc. Am. 25, 975–979.",
  "Hall, J. W., Haggard, M. P., & Fernandes, M. A. (1984). J. Acoust. Soc. Am. 76, 50–56.",
  "Elhilali, M., Ma, L., Micheyl, C., Oxenham, A. J., & Shamma, S. A. (2009). Neuron 61, 317–329.",
  "Shamma, S. A., Elhilali, M., & Micheyl, C. (2011). Trends in Neurosciences 34, 114–123.",
];
const ch = H.text(s, "Credits", 0.8, 0.8, 6, 0.6, { fontFace: F.HEAD, fontSize: 24, color: C.WHITE });
const cl = H.bullets(s, cred, 0.8, 1.6, 11.7, 5.0, { fontSize: 14, color: C.GREY_D, gap: 9 });
H.anim(ch, 0, 600); H.anim(cl, 300, 800);
H.notes(s, "Credits and references.");

H.save("tc_students_v1.pptx");
