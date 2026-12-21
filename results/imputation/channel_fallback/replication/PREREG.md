# Replication on new channels: rules fixed before the run

Question: at 20% history, is the profile with the hour-of-day fallback (profile_hod) tied with ridge, ahead of it, or behind it?
The first run (24 channels, interval -15.3 to +5.4) could not say. This run uses channels the first run never saw.

Data
- Channels: those usable in all six windows of the notebook (155 in file order). The first 24 are the original set (group 0).
- New channels: positions 25 to 144 in that order, five consecutive groups of 24 (groups 1 to 5). The last 11 are unused.
- Each group runs the notebook's part 3 as is: same windows, 4 draws, 5 channels dropped, 24-hour block, ridge alpha 1, 4000 bootstrap reps, band 5%.
- Seed of the windows' draws and masks: 0 for group 0, g for group g. The bootstrap seed stays 0.
- Methods: profile_level, profile_hod, ridge, tensor_4d at (4,7,7,4). Nothing is tuned. No other method is added.
- Group 0 must reproduce units.csv of the first run for these four methods (check, tolerance 1e-9).

Primary contrast (one only)
- profile_hod against ridge at 20% history, pooled over groups 1 to 5 (120 channels), notebook's rule: per-unit gap, median, 95% interval over channels.
- Reading: gain = the profile is ahead of ridge by more than the band; loss = ridge is ahead; no difference = the interval lies inside the band, a tie in the band sense; undetermined = still open.

Secondary (post hoc, labeled as such)
- The same contrast at 90%.
- ridge against profile_level at 20% and 90% (does the article's original 21.7% and 18.6% replicate).
- tensor_4d against ridge at both levels (the declared contrast, replication); profile_hod against tensor_4d at 20%.
- Ratio of mean MAE with a bootstrap over channels; per-group medians of the primary contrast; the primary contrast on units where the fallback fires and where it does not.
- All of the above pooled with group 0 (144 channels).

Not done: changing the primary contrast after the numbers, adding fallbacks, dropping groups, re-running with other seeds.
