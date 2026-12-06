# Methodology: does Emotif Voyage train emotional regulation?

A design built to survive the objections that sink most neurofeedback studies: circular outcomes, sham that participants can spot, decoders that read the face or the stimulus, and effects that come from slow breathing rather than the feedback.

## 1. Questions
| | Hypothesis | Why it matters |
|---|---|---|
| H1 | A person's calibrated calm/stress decoder works on an induction method it was not trained on (AUC > 0.5) | Public decoders fail across stimuli (RESULTS 3g); live feedback is only meaningful if the personal one doesn't |
| H2 | After a stressor, people recover more with true closed-loop Voyage than with a yoked sham | The core claim |
| H3 | Time to clear a stage falls across stages faster with true feedback than sham | Learning, not just relaxing |
| H4 | Neither the stage clearing nor H2 is explained by blink or jaw activity | The face can fake "calm" (RESULTS 3, 3f) |

H1 is a gate: if it fails for a person, their session runs, but their data go to a pre-declared secondary analysis, not the primary one.

## 2. Design
Randomized, participant-blind, counterbalanced crossover: two sessions at least 48 h apart, same time of day.

| Session part | Minutes | Notes |
|---|---|---|
| Fit + blink/jaw check | 5 | `research/session_qa.py` must pass |
| Eyes-open / eyes-closed rest | 4 | Outcome EEG, measured with no feedback on screen |
| Calibration (session 1 only) | 28 | Calm, stress, anxiety by two methods: recalled memory and video. Train on one method, test on the other (H1) |
| Stressor | 5 | Timed mental arithmetic with failure feedback and a countdown |
| STAI-6 + SAM | 1 | Post-stressor baseline |
| Voyage | 12 | **True** (the world follows this person's decoder) or **yoked sham** (the world replays another participant's decoded trace from a true session) |
| STAI-6 + SAM, rest | 5 | Outcome |
| Blinding check | 1 | "Which session followed your mind?" + confidence |

**Why yoked sham:** a random walk looks random; a real person's trace has the same stage lengths, gate openings and pacing as true feedback. Only the contingency differs.

**Why the breathing guide stays in both arms:** slow breathing alone lowers arousal. With the guide in both conditions, any difference is the feedback, not the breathing. The logbook records guide use; a sensitivity analysis drops stages where it was shown.

## 3. Sample size
- Primary (H2, within-person, paired): d_z = 0.5, α = 0.05 two-sided, power 0.8 → **34 completers**. Recruit 40 for dropouts and H1 failures.
- If the true effect is d_z = 0.4, 52 are needed. Report the interval, not just p.
- H3 and between-group learning effects are exploratory at this size (a parallel-group test at d = 0.5 needs 64 per arm).

## 4. Outcomes
- **Primary:** change in STAI-6 from post-stressor to post-Voyage, true minus sham. Self-report is independent of the decoder, so the outcome isn't circular.
- **Secondary:** SAM valence and arousal; posterior alpha and frontal alpha asymmetry in the post-session rest (no feedback on screen); time to clear each stage; heart-rate variability (RMSSD) if a chest strap is added.
- **Not an outcome:** decoded calm during Voyage. In the true arm the participant is trained to raise it, so it can't show the training worked.

## 5. Analysis (pre-registered on OSF before the first participant)
- H1: per person, leave-one-method-out AUC with 1,000 label permutations within blocks; group: proportion passing, binomial test against 5 %.
- H2: linear mixed model `ΔSTAI ~ condition + order + session + (1 | participant)`; condition effect with 95 % CI. Equivalent paired t-test reported alongside.
- H3: mixed model of log(seconds to clear) on stage index × condition.
- H4: add blink and jaw indices (stage means) as covariates; report the face-explained share of stage clearing, as the audit does for decoders.
- Blinding: Bang blinding index per arm. If participants guess well above chance, say so and treat H2 as unblinded.
- Multiple comparisons: Holm across secondary outcomes. Primary is a single test.
- Exclusions, fixed in advance: failed blink/jaw check after one refit; > 30 % unusable windows in either Voyage session; did not complete both sessions.

## 6. What would change the conclusion
| Result | Reading |
|---|---|
| H2 positive, blinding intact, H4 face share low | Feedback trains regulation |
| H2 positive, participants identify the true session | Expectation effect can't be ruled out |
| H2 null, H3 positive | People learn the game, but it doesn't transfer to the stressor |
| H1 fails for most | Consumer-EEG emotion isn't reliable enough per person; report it as the finding |

## 7. Data and ethics
IRB approval and informed consent (assent plus guardian consent under 18) before any session. Recordings stay on one encrypted, password-protected laptop; only de-identified summary tables leave it. No synthetic session is ever analysed as participant data (the session loader skips any recording whose `meta.json` has `"synthetic": true`).

## 8. Replication on public data before the study
Run the cross-stimulus test (`research/cross_game.py`) on DREAMER (Emotiv, 18 clips) and FACED (28 clips) with leave-clips-out splits, and test whether decoders follow each person's own ratings *within* a clip category. This tells you, before recruiting, how much of any decoder is stimulus identity.
