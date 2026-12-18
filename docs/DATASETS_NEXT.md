# Datasets to add next

Every dataset below has a published description and a documented route to the data. None is in this repository yet:
each needs a download (and some an account or a signed request) by the researcher, then a loader in
`emotif/datasets.py` written and tested against the real files. Ranked by what each adds to the papers.

| # | Dataset | Headset | People | What it labels | Why it matters | Access |
|---|---|---|---|---|---|---|
| 1 | FACED (Chen et al. 2023, *Scientific Data* 10:740) | 32-ch cap | 123 | 28 video clips, 9 emotion categories, self-ratings per clip | Several clips per category: a true leave-clips-out cross-stimulus test (Paper 1) at 4x GAMEEMO's size | Synapse `syn50614194` (free account, research use) |
| 2 | SAM 40 (Ghosh et al. 2022, *Data in Brief* 40:107772) | Emotiv EPOC Flex, 32 ch, 128 Hz | 40 | Stroop, arithmetic, mirror-image tasks vs relaxation; 1-10 stress rating per task | Stress across three different stressors: train on one task, test on another (Paper 3's cross-task test, Emotiv hardware) | Free download (figshare link in the article) |
| 3 | EEG during mental arithmetic (Zyma et al. 2019, PhysioNet `eegmat`) | 23-ch 10-20 | 36 | Rest vs serial subtraction | A second stressor dataset, open licence (ODC-By); note the recordings were ICA-cleaned and cut to artifact-free 60 s, so face leakage can't be audited on it | PhysioNet / AWS open data |
| 4 | SEED-VII (Jiang et al., *IEEE Trans. Affective Computing* 2025) | 62 ch | 20 | 80 clips, 7 emotions, continuous intensity, 4 sessions | Repeated sessions per person: tests whether a personal model holds across days (Study 1's main question) | Academic licence request (BCMI, SJTU) |
| 5 | DREAMER (Katsigiannis & Ramzan 2018) | Emotiv EPOC, 14 ch | 23 | 18 clips, valence/arousal/dominance ratings | Same headset family as GAMEEMO; per-clip ratings (loader already in `emotif/datasets.py`) | Zenodo request form |
| 6 | DEAP (Koelstra et al. 2012) | 32 ch | 32 | 40 music videos, ratings | The most-cited benchmark: needed so reviewers can compare (loader already written) | Signed EULA |
| 7 | Office workload, Muse S (Zenodo 15681263, 2025) | Muse S + Empatica E4 | 10 | Relaxation, reading, summarizing, workload tasks; ~80 h | Long real-world consumer-headset recordings: artifact realism and the synthetic generator | Zenodo, CC BY 4.0 |
| 8 | NeuroSense (IEEE Access 2024) | Muse, 256 Hz | 30 | 40 music-video sessions per person | Consumer headset with many sessions per person (personal calibration) | Signed request |

**What each adds, by paper**

- **Paper 1 (decoders learn the stimulus):** FACED and SEED-VII give several stimuli per label, so the cross-stimulus test no longer has one game per class.
- **Paper 3 (stress on 5 channels):** SAM 40 is the key one: three stressors in the same people, recorded on Emotiv hardware. Restrict it to AF3, AF4, T7, T8 and Pz-equivalent sites to mimic the Insight.
- **Study 1 (personal calibration):** SEED-VII and NeuroSense repeat sessions per person, so day-to-day transfer can be estimated before running people.
- **Synthetic generator:** the Muse S office recordings give long consumer-headset data to fit and test artifact realism.

**Rules for every new dataset:** record its licence and citation in `docs/DATASETS.md`; checksum the download; never commit raw data; run the split-leakage and face audits (`facecheck`) before reporting any accuracy.
