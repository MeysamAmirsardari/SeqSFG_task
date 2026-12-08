# Sources and figure provenance

Prepared 21 October 2026. Local pilot and model data were read without changing their analyses. New charts are redraws of saved results. Model simulations were not rerun.

## Published work

- Elhilali M, Ma L, Micheyl C, Oxenham AJ, Shamma SA (2009). Temporal Coherence in the Perceptual Organization and Cortical Representation of Auditory Scenes. *Neuron* 61, 317–329. https://doi.org/10.1016/j.neuron.2008.12.005
  Figure 8 is reproduced from image12.png in the user-provided PowerPoint, with attribution on slide 6. Its center panel is a model singular-value ratio.
- Johns MA et al. (2023). Performance on stochastic figure-ground perception varies with individual differences in speech-in-noise recognition and working memory capacity. *JASA* 153, 286–303. https://doi.org/10.1121/10.0016756
  Accessible article: https://pmc.ncbi.nlm.nih.gov/articles/PMC9851714/
- Lu K, Dutta K, Mohammed A, Elhilali M, Shamma SA (2025). Temporal-coherence induces binding of responses to sound sequences in ferret auditory cortex. *iScience* 28, 111991. https://doi.org/10.1016/j.isci.2025.111991
  Physiological reference only. The SFG panels on slide 3 are local simulations, not figures or recordings from this paper.

## Original presentation

/Users/eminent/Documents/Streaming_SFG_LM.pptx

Extracted media are retained under assets. Crops remove exterior white margins only. Original plot colors are retained in reused scientific figures. New charts use charcoal and muted brown. Slides use Georgia and Arial, white backgrounds, and editable text.

## Local results

| Slides | Source | Use |
|---|---|---|
| 2 | /Users/eminent/Projects/Rate_RNN_py/final_figures/figure_4_ab_ba/data/model_figure4_mechanism_timecourses.csv | Model time courses, averaged over saved seeds |
| 3 | /Users/eminent/Projects/Rate_RNN_py/final_figures/figure_4/data/sfg_exemplar.npz and figure_4_summary.csv | Current SFG model stimulus and response summaries; these supersede the draft panels |
| 4–5, 19 | Original draft images 13 and 14; /Users/eminent/Projects/Rate_RNN_py/tasks/interplay2/README.md | Layer-2 architecture, interleaved AB/CD demonstration, ablation summaries |
| 7, 17 | /Users/eminent/Res/SeqSFG/data/P01/session_09/session.json | Stimulus examples regenerated with saved configuration and new fixed seed 1209; not replayed participant trials |
| 8 | /Users/eminent/Projects/Rate_RNN_py/tasks/shear/results_main.pkl | Saved-run summaries recomputed using summarise(key=excess) and curve(dominance); assets/model_shear_summary.json contains the plotted numbers |
| 9 | /Users/eminent/Res/SeqSFG/data/P01/session_09/analysis_review/summary.json | Hits, false alarms, d-prime and saved uncertainty intervals |
| 10 | /Users/eminent/Res/SeqSFG/data/L01/tshear_session_01/analysis/report.txt | Four-tone threshold estimates |
| 11 | /Users/eminent/Res/SeqSFG/data/L01/tpair_session_02/session.json | Schematic of saved stimulus parameters; a fresh illustrative pair schedule |
| 12, 15 | /Users/eminent/Res/SeqSFG/data/L01/tpair_session_02/analysis_review/thresholds.csv | Staircase thresholds, fitted thresholds, main-trial response rates |
| 13 | /Users/eminent/Projects/Rate_RNN_py/paper_sequences/analysis/paper/ab_ba/c1_balanced.json and c2_signed.json | Balanced decoding and GFP effects |
| 13 notes | Same directory: c2b_history_matched.json and c3_crossday.json; final_plots/paper/ab_ba/LEGENDS.md | History control, cross-day transfer and inferential limits |
| 16 | /Users/eminent/Res/SeqSFG/data/L01/tpair_session_01/analysis_review/tpair_session01_100ms.png | Previously generated complete-session plot; censored summaries marked |
| 18 | /Users/eminent/Projects/Rate_RNN_py/tasks/shear/shear_probe.png | Existing duration and learning-trace sweeps |
| 20 | /Users/eminent/Projects/Rate_RNN_py/paper_sequences/final_plots/paper/ab_ba/ed_ab0_declared_tests.png | Complete current AB–BA declared-test figure |

The AB–BA figures use the October 20–21 declared-test analyses, not files in the superseded-null directory. Decoder error bars on slide 13 are standard deviations across data splits. They are not confidence intervals across animals or independent sessions.

The main A–B display retains the requested omission of the 75%-of-duration lag. The all-condition backup restores it. The fit and response rates are dots; only the staircase estimates are connected. No behavioral thresholds were refitted for this presentation.

## Reproduction

From /Users/eminent/Res/SeqSFG:

    MPLCONFIGDIR=/private/tmp/seqsfg-mpl .venv/bin/python presentations/kuchinsky_johns/make_figures.py
    PYTHONPATH=/private/tmp/seqsfg-slide-deps .venv/bin/python presentations/kuchinsky_johns/build_deck.py

The temporary Python dependency directory contains python-pptx and PyMuPDF. Reproduction on another machine requires those packages, NumPy, Matplotlib, Pillow, SciPy, the SeqSFG package, and access to the source data listed above. LibreOffice was used for the PDF export.

The shear summaries use the model repository’s existing reduction functions. No new stochastic simulation was run. The SFG response CSV differs from older README numbers, so the current CSV is used throughout the plotted result.
