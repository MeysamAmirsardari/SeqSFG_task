# Meeting preparation

The main presentation is 14 slides, timed for about 14 minutes. Allow another minute for pauses. Stop on slide 14 to start the discussion. Slides 15–21 are backup. The editable deck contains speaker notes; the same notes are in speaker_notes.md.

## Who you are meeting

Stefanie E. Kuchinsky studies the cognitive and neural systems supporting speech comprehension in difficult listening conditions. Her methods include behavior, pupillometry and neuroimaging, with attention to effort, hearing loss and individual differences. Her UMD profile identifies her as a Research Investigator at Walter Reed and an affiliated Associate Research Scientist in HESP. This makes the distinction between perceptual sensitivity, attention and task demands particularly relevant to the meeting. [Official profile](https://hesp.umd.edu/facultyprofile/kuchinsky/stefanie)

Michael A. Johns trained in Spanish and Language Science and has worked on bilingual processing, EEG, pupillometry and behavioral analysis. He is first author of the SFG paper discussed here. His research background makes him a useful person to ask about the task contrast, modeling response data, and whether a nonlinguistic measure transfers across populations. His public CV contains older position dates, so the slides do not assert a current job title. [Public CV](https://www.michaeljohns.info/curriculum-vitae), [UMD auditory-processing project](https://isr.umd.edu/research-funding/bbi-seed-grant-toward-non-linguistic-measure-auditory-processing-deficits-older-and)

## The shared starting point

Their paper with Shihab is Johns et al. (2023), *Performance on stochastic figure-ground perception varies with individual differences in speech-in-noise recognition and working memory capacity*. It used aperiodically recurring figures in a tone background. Figure size affected detection, and individual differences related to performance. Our proposed extension changes timing within the figure. Their results do not establish that SFG is a process-pure or universally predictive clinical test. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9851714/)

A natural opening is: “We started with a model that learns sequences, and then wondered whether the same process could help a set of tones become a stream. Your SFG task seemed like a useful place to test that.”

## What to ask

1. Would they use figure detection, a direct grouping report, or the current timing-discrimination task as the primary endpoint?
2. What would convince them that an onset-lag effect reflects grouping rather than the audibility of the perturbed tone or a change in overlap?
3. Would a short duration-by-lag pilot be a useful first step before adding exposure and learning?

These questions are suggestions based on their backgrounds, not statements of their opinions.

## Points to keep straight

- The simulations are not a fit to the behavioral pilots. Parameter settings differ across model tasks.
- The 2009 Figure 8 curve is a model singular-value ratio, not a human psychometric function.
- The latest A–B result is a synchrony advantage in timing discrimination. It is not direct evidence of predictive pre-activation or pre-attentive binding.
- The main A–B plot omits the unstable 56.25 ms lag, as requested. The complete curve is in backup. Do not claim monotonicity from the selected display.
- The 100 ms session differs from the 75 ms session in tone order, ramps and timing jitter as well as duration.
- The AB–BA amplitude result is preliminary. The balanced pooled decoder is near chance, and there is only one animal. A trial-bootstrap interval does not supply animal-level replication.
- “Persistence” in the title refers to tolerance of onset separation. The displayed SFG model does not establish a persistent response after the figure has ended.

## Files

- Streaming_SFG_meeting.pptx: editable presentation, with speaker notes.
- Streaming_SFG_meeting.pdf: slide-only export.
- speaker_notes.md: timed talking notes and caveats.
- sources.md: source paths and publication links.
- make_figures.py and build_deck.py: reproduction scripts. They require the original local model and behavior repositories.

The original PowerPoint in Documents was left intact. No files were sent to anyone or published.
