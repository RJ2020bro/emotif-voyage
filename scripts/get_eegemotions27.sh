#!/usr/bin/env bash
# Downloads the EEGEmotions-27 raw EEG (Phuong et al. 2025, IEEE Access 13:176915): 88 people, Emotiv EPOC X,
# 14 ch, 256 Hz, one clip per emotion. About 3.5 GB of text files; the video clips are not downloaded.
# The repository states no licence: use it for research with citation, and do not redistribute the files.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/huytungst/EEGEmotions-27 "$tmp/ee27"
(cd "$tmp/ee27" && git config gc.auto 0 && git checkout HEAD -- eeg_raw participants_info.csv readme.md emotivX_channels_location.ced)
mkdir -p data/external
rm -rf data/external/eegemotions27
mv "$tmp/ee27" data/external/eegemotions27
rm -rf data/external/eegemotions27/.git "$tmp"
echo "saved to data/external/eegemotions27 ($(ls data/external/eegemotions27/eeg_raw | wc -l) recordings)"
