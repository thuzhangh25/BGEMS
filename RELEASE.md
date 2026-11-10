# BGEMS v2.0.0

Release identifiers: https://github.com/thuzhangh25/BGEMS/tree/v2.0.0 and https://doi.org/10.5281/zenodo.24110018 . The previous v1.1.1-resubmit release remains at https://doi.org/10.5281/zenodo.23607419 and is the immutable numerical baseline.

## Changes

- Add an independent fixed-hardware regional-allocation comparison entry, reusing the production LP, simulator and evaluator through optional interfaces. Default controller behavior is unchanged.
- Replay four frozen Muztagh Ata controllers exactly, then evaluate three feedback-plus-regional policies and one coupled-command RHC policy. All eight records are valid and electrically complete. An isolated packaged replay reproduces all eight action/state sequences and metrics exactly.
- The new figure shows PID, PID with regional power allocation, original RHC and RHC without regional power allocation, with complete 12-h comfort-score and SOC trajectories. Comparisons demonstrate regional effects and policy trade-offs, not a pure predictive contribution or universal superiority.
- Align Qinling controller-figure horizontal ticks at 0–14 h with 5% margins. Frozen trajectories are unchanged.
- Operation regression suite: 17 tests passed, including budget and coupled-cap boundaries.

## Contents and execution identity

The code package contains the inherited 12 unperturbed records plus eight mechanism records. The separate data archive is reused byte for byte from v1.1.1-resubmit: 4166 records, including four equipment-heater diagnostics. Together these are 4186 stored records, 4185 electrical completions; the inherited initial-reserve rejection remains. Four of the eight mechanism records replay earlier unperturbed cases and are not independent new scenarios or statistical samples.

Both archives have a BGEMS root with disjoint file members. Extract into one parent directory. Use README.md for the numerical commands. Historical record source hashes identify historical execution, not the current packaging version; new records carry their actual execution hashes. The package manifest identifies current distributed files. No new full Monte Carlo or multi-date search was performed.

Manuscript sources, response letters and author review material are kept separately, not in the public scientific package. Scientific release publication does not constitute journal submission.

## Licences and attribution

Software: Apache License 2.0; see LICENSE. Authors' data: CC BY 4.0. Authors: Hong Zhang, Xiang Bai, Xinyue Chang, Jiahui Zhang and Xuan Zhang. Retain Open-Meteo weather attribution (https://open-meteo.com/), its CC BY 4.0 terms and descriptions of BGEMS input processing. Third-party dependencies retain their own licences. Obtain Times New Roman from a licensed source for figure generation.
