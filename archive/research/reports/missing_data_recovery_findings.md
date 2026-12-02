# Missing-data recovery check

We cannot promise actual values for every missing field. Recovery must distinguish
an observed value from another recording/source, a newly computed measurement,
and a statistical estimate. Some recordings have no lyrics and some artists have
no assigned genre tags.

## Completed

The local recovery pass rechecked artist credits, preview asset, normalized title
and exact duration for excluded duplicate releases. When donors agreed, it saved
their observed fields with donor track IDs and provenance:

- 4 missing raw lyric texts: 3 training, 1 validation.
- 10 missing six-feature lyric rows: 7 training, 1 validation, 2 test.
- These groups overlap, affecting 11 distinct retained tracks.
- No conflicting donor values were accepted.

The sidecar is `data/processed/observed_recovery_v1/observed_field_patches.csv.gz`.
These are candidate duplicate-release observations, not independent verification
that the lyrics match the audio. The locked dataset and historical experiment
results have not been overwritten. No test targets were read or scored by this
recovery pass.

An alternate cleaned SpotGenTrack source was also checked by Spotify ID:
https://github.com/ElisaCastelli/HitSongPrediction
Its author reports using Musixmatch to update lyrics. The downloaded multilingual
CSV contains 41,333 rows, but covers none of our missing development lyric texts.
Many supplied texts are shorter than the original dataset's texts, so full-song
coverage must be assessed before adopting it. No replacements from that source
were automatically made. Its commit and hash are saved under
`data/external/recovery_sources/`.

## Remaining fields

- Followers and release year are already complete. Refreshing them from today's
  services would change the historical prediction setup.
- Empty genre lists should remain unclassified unless an attributable source can
  provide suitable tags. Other artists' genres are not actual values for this artist.
- Missing audio summaries could be recomputed from accessible previews, but the
  extractor's definitions and library versions must be checked against existing
  rows before mixing regenerated values with old columns.
- Missing lyric summaries can be recomputed from trustworthy text; unsupported
  languages or mismatched/truncated lyrics may still prevent a reliable value.
- Missing raw lyrics require a reliable external recording match. LRCLIB supports
  title/artist/album/duration lookup: https://lrclib.net/docs
  A returned record still needs matching and text-quality checks. Instrumental
  recordings should be represented as instrumental, not assigned fabricated text.

The original HitMusicNet feature extractors were located and saved for inspection,
not executed or assumed compatible. No full external lyric collection, audio
feature regeneration, or model rerun has been performed in this recovery check.
