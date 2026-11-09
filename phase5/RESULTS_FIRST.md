# Phase V results so far

Commit 757b274 locked 13 comparisons before their first use of schedules 128–255 of the validation cohort. Each of these 128 schedules had new parameters and external events. The endpoint is mean aggregate relative L2 at 80 samples on the original 0.025 ms HNN reference. Every case is included.

| Method | Mean | Paired change relative to its numerical input |
|---|---:|---:|
| Ordinary HNN at 0.05 ms | 0.37183 | |
| Phase IV recurrent correction | 0.26366 | |
| Matched timing at 0.05 ms | 0.04491 | |
| Matched timing plus cell correction | 0.01809 | −0.02682 |
| Middle adaptive solver | 0.01578 | |
| Middle plus cell correction | 0.01255 | −0.00323 |
| Fitted policy p54 | 0.00606 | |
| p54 plus cell correction | 0.00551 | −0.00055 |
| Strict adaptive solver | 0.00249 | |

The paired 95% schedule-bootstrap interval for p54 corrected minus raw is [−0.00081, −0.00035]. Its worst corrected schedule has 0.0882 relative error. Physical integration supplies much of the accuracy. The strict numerical method outperforms this learned correction at a different integration budget. These numbers describe the confirmation run only. The original Phase IV value 0.212 came from its own 32 schedules. The 256-case final cohort is separate.

See [per-method results](results/confirmation.csv) and [paired changes](results/confirmation_differences.csv). Use `bash phase5/RESTART.sh status` to inspect the bounded jobs and [the study protocol](PROTOCOL.md) for the reserved analyses.
