# Historical code

These files are retained only for provenance. They are not the controlled V4 pipeline and should not be used to reproduce the manuscript ranking.

- `cnn/`: historical convolutional training code with older splitting/preprocessing assumptions.
- `cp/`: fixed-rank (`R=15`) CP attempt; no rank sweep and no controlled grouped result.
- `historical_preprocessing/`: original Raw/Tucker/HDMR/EMPR data organizers. Historical EMPR uses a normalized-ones-support construction and must not be conflated with controlled EMPR-DAS-240.

The controlled methods are under `scripts/controlled/` and `src/mechcube/`.

