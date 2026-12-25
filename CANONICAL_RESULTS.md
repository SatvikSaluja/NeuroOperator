# Canonical results

Dashes indicate unavailable or inapplicable measures. Each row retains its own cohort and weighting. [Reconciliation](phase12/NOTES.md).

| Result | Model | Training recipe | Updates | Test set | Size | Seeds | RMSE mV | Centered relative L2 | F1 ±1 ms | F1 ±0.5 ms | Other measure | Status | Source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P12 final | GRU60-7200 | GRU width 60, 512 profiles, cosine | 7200 | fresh 870001–870128 | 128 profiles / 1536 traces / 3 templates / 4 drives | 11/29/67 | 3.28892 | 0.15041 | 0.97455 | 0.96795 |  | locked test | phase12/final.csv |
| P12 final | GRU60-30000 | GRU width 60, 512 profiles, cosine | 30000 | fresh 870001–870128 | 128 profiles / 1536 traces / 3 templates / 4 drives | 11/29/67 | 1.99388 | 0.09089 | 0.98934 | 0.98475 |  | locked test | phase12/final.csv |
| P12 human | flat | 16 training donors, equal donor weights | closed form | human validation | 22 donors / 145 sweeps | fixed | 14.58312 | 1.00000 | 0.00000 | 0.00000 |  | exploratory | phase12/human.csv |
| P12 human | mean | 16 training donors, equal donor weights | closed form | human validation | 22 donors / 145 sweeps | fixed | 8.77314 | 0.95929 | 0.00000 | 0.00000 |  | exploratory | phase12/human.csv |
| P12 human | glm | 16 training donors, equal donor weights | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 8.96032 | 0.80503 | 0.00000 | 0.00000 |  | exploratory | phase12/human.csv |
| P12 human | alif | 16 training donors, equal donor weights | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 9.60906 | 0.69617 | 0.00513 | 0.00342 |  | exploratory | phase12/human.csv |
| P12 human | proxy | 16 training donors, equal donor weights | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.65841 | 0.69222 | 0.00000 | 0.00000 |  | exploratory | phase12/human.csv |
| P12 human | pretrained | 16 training donors, equal donor weights | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 9.44178 | 0.78327 | 0.00000 | 0.00000 |  | exploratory | phase12/human.csv |
| P12 human | scratch | 16 training donors, equal donor weights | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 9.43548 | 0.82400 | 0.00000 | 0.00000 |  | exploratory | phase12/human.csv |
| P12 within | other_sweeps | other sweeps diagnostic | closed form | human validation | 22 donors / 145 sweeps | fixed | 9.64104 | 1.21672 | 0.00000 | 0.00000 |  | exploratory | phase12/within.csv |
| P12 within | proxy | other sweeps diagnostic | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.65841 | 0.69222 | 0.00000 | 0.00000 |  | exploratory | phase12/within.csv |
| P12 events | frozen-left | L5 deposition, train-test labels | 7200 | 64000–64063 | 64 profiles | 11/29/67 | 5.37364 | 0.22861 | 0.98077 | 0.93956 |  | exploratory | phase12/events.csv |
| P12 events | frozen-fractional | L5 deposition, train-test labels | 7200 | 64000–64063 | 64 profiles | 11/29/67 | 3.92928 | 0.16812 | 0.98078 | 0.95886 |  | exploratory | phase12/events.csv |
| P12 events | frozen-linear | L5 deposition, train-test labels | 7200 | 64000–64063 | 64 profiles | 11/29/67 | 3.92928 | 0.16812 | 0.98078 | 0.95886 |  | exploratory | phase12/events.csv |
| P12 events | frozen-nearest | L5 deposition, train-test labels | 7200 | 64000–64063 | 64 profiles | 11/29/67 | 4.96645 | 0.21242 | 0.97669 | 0.94652 |  | exploratory | phase12/events.csv |
| P12 events | frozen-cubic | L5 deposition, train-test labels | 7200 | 64000–64063 | 64 profiles | 11/29/67 | 3.99144 | 0.17059 | 0.97931 | 0.96284 |  | exploratory | phase12/events.csv |
| P12 events | left-left | L5 deposition, train-test labels | 7200+300 | 64000–64063 | 64 profiles | 11/29/67 | 6.22340 | 0.26461 | 0.94896 | 0.85519 |  | exploratory | phase12/events.csv |
| P12 events | left-fractional | L5 deposition, train-test labels | 7200+300 | 64000–64063 | 64 profiles | 11/29/67 | 6.39303 | 0.27189 | 0.95317 | 0.87603 |  | exploratory | phase12/events.csv |
| P12 events | fractional-left | L5 deposition, train-test labels | 7200+300 | 64000–64063 | 64 profiles | 11/29/67 | 6.21784 | 0.26391 | 0.97947 | 0.91382 |  | exploratory | phase12/events.csv |
| P12 events | fractional-fractional | L5 deposition, train-test labels | 7200+300 | 64000–64063 | 64 profiles | 11/29/67 | 4.09157 | 0.17529 | 0.98901 | 0.95889 |  | exploratory | phase12/events.csv |
| P12 short | 64ms-1.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 6.18288 | 0.25275 | 0.94575 | 0.92051 |  | exploratory | phase12/short.csv |
| P12 short | 256ms-1.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 7.69785 | 0.31081 | 0.93258 | 0.90001 |  | exploratory | phase12/short.csv |
| P12 short | 64ms-1.5 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 6.90052 | 0.28376 | 0.93565 | 0.90374 |  | exploratory | phase12/short.csv |
| P12 short | 256ms-1.5 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 8.39229 | 0.34221 | 0.92029 | 0.87895 |  | exploratory | phase12/short.csv |
| P12 short | 64ms-2.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 8.22698 | 0.34168 | 0.90917 | 0.86971 |  | exploratory | phase12/short.csv |
| P12 short | 256ms-2.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 9.58130 | 0.39390 | 0.89150 | 0.84461 |  | exploratory | phase12/short.csv |
| P12 short | 64ms-2.5 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 9.33966 | 0.38619 | 0.88826 | 0.84279 |  | exploratory | phase12/short.csv |
| P12 short | 256ms-2.5 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 10.64078 | 0.43684 | 0.86673 | 0.81476 |  | exploratory | phase12/short.csv |
| P12 short | 64ms-3.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 10.29145 | 0.42845 | 0.86588 | 0.80760 |  | exploratory | phase12/short.csv |
| P12 short | 256ms-3.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 11.16678 | 0.46185 | 0.85156 | 0.79136 |  | exploratory | phase12/short.csv |
| P12 short | 64ms-3.5 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 10.84572 | 0.45035 | 0.85917 | 0.79696 |  | exploratory | phase12/short.csv |
| P12 short | 256ms-3.5 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 12.25948 | 0.50682 | 0.82381 | 0.75953 |  | exploratory | phase12/short.csv |
| P12 short | 64ms-4.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 12.40061 | 0.51220 | 0.82010 | 0.76064 |  | exploratory | phase12/short.csv |
| P12 short | 256ms-4.0 | sparse sweep, gain suffix | 30000+300 | stress-v1 | 64 schedules | 11/29/67 | 13.07441 | 0.53972 | 0.80479 | 0.73783 |  | exploratory | phase12/short.csv |
| P12 long | 64ms-0 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 4.04600 | 0.15929 | 0.98208 | 0.96252 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-0 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 5.60901 | 0.22503 | 0.97140 | 0.95016 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-32 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 6.49425 | 0.33902 | 0.90064 | 0.86143 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-32 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 8.67312 | 0.41429 | 0.85646 | 0.80805 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-64 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 12.89248 | 1.02982 | 0.74246 | 0.67836 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-64 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 8.95207 | 0.53868 | 0.85298 | 0.79107 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-96 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 16.12047 | 1.18845 | 0.45145 | 0.36009 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-96 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 12.02298 | 0.77261 | 0.63177 | 0.52953 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-128 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 14.49850 | 1.33082 | 0.66125 | 0.58802 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-128 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 8.85650 | 0.57007 | 0.85269 | 0.80634 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-160 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 14.24137 | 1.22645 | 0.24749 | 0.21149 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-160 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 10.85992 | 0.75409 | 0.60829 | 0.51758 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-192 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 16.21598 | 1.10653 | 0.40333 | 0.31294 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-192 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 9.30913 | 0.54584 | 0.82457 | 0.75905 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-224 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 14.43921 | 1.09811 | 0.08964 | 0.08964 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-224 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 10.07466 | 0.76025 | 0.66521 | 0.53060 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-256 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 18.07470 | 0.99078 | 0.32106 | 0.24795 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-256 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 7.97556 | 0.41866 | 0.87926 | 0.83820 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-288 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 15.85224 | 1.10074 | 0.05609 | 0.03956 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-288 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 9.79213 | 0.64063 | 0.73425 | 0.62767 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-320 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 20.12751 | 1.01065 | 0.16993 | 0.12122 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-320 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 9.86245 | 0.53297 | 0.83600 | 0.75676 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-352 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 17.24508 | 1.06783 | 0.01140 | 0.00570 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-352 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 11.69720 | 0.69938 | 0.58486 | 0.47193 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-384 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 22.20362 | 0.98045 | 0.12027 | 0.06660 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-384 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 10.94473 | 0.57561 | 0.81217 | 0.74812 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-416 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 20.16521 | 1.32026 | 0.02168 | 0.01626 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-416 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 11.49264 | 0.66940 | 0.44579 | 0.37297 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-448 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 23.46904 | 1.06044 | 0.07820 | 0.04805 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-448 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 10.65032 | 0.55665 | 0.78524 | 0.70461 |  | exploratory | phase12/long.csv |
| P12 long | 64ms-480 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 24.19921 | 1.39670 | 0.00580 | 0.00000 |  | exploratory | phase12/long.csv |
| P12 long | 256ms-480 | sparse 1x, 512 ms in 32 ms windows, start ms | 30000+300 | stress-v1 extended | 8 schedules | 11/29/67 | 12.09011 | 0.70449 | 0.45060 | 0.38926 |  | exploratory | phase12/long.csv |
| History | FNO | dipole study | see source | historical ID | 48 ID | see source | — | — | — | — | aggregate relative L2 .855 nominal, .452 fixed events, variance fraction .726 | exploratory | docs/REPORT.md |
| History | event vs nominal | dipole study | see source | historical ID | 64 schedules | see source | — | — | — | — | gain MAE .177 vs .208, reassignment fractions .319 and .127 | exploratory | phase2/REPORT.md |
| History | coarse to constrained | dipole study | see source | historical ID | 64 schedules | see source | — | — | — | — | graph change ratio .063, aggregate relative L2 .385 to .274 | exploratory | phase3/REPORT.md |
| History | coarse / linear / Fourier / recurrent | dipole study | see source | historical ID | 32 schedules | see source | — | — | — | — | aggregate relative L2 .331 / .260 / .214 / .212 | exploratory | phase4/REPORT.md |
| P5 dipole | C16 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.5030194666379366 correlation 0.8663000831649404 | exploratory | phase5/results/forward.csv |
| P5 dipole | C20 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.36617315731075595 correlation 0.9276747027730732 | exploratory | phase5/results/forward.csv |
| P5 dipole | C25 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.2437933704360426 correlation 0.9669615242577221 | exploratory | phase5/results/forward.csv |
| P5 dipole | C30 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.14733776678338845 correlation 0.9865598551567926 | exploratory | phase5/results/forward.csv |
| P5 dipole | C32 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.11880407510215817 correlation 0.9906345952293966 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.050457193646337786 correlation 0.9976517539691696 | exploratory | phase5/results/forward.csv |
| P5 dipole | F20 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.01188339470987507 correlation 0.9993868875328303 | exploratory | phase5/results/forward.csv |
| P5 dipole | F10 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.04315834869549675 correlation 0.998235268229917 | exploratory | phase5/results/forward.csv |
| P5 dipole | Fvar | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.007088780462909919 correlation 0.9994773265043126 | exploratory | phase5/results/forward.csv |
| P5 dipole | mid8 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.021287211095548163 correlation 0.998552411938946 | exploratory | phase5/results/forward.csv |
| P5 dipole | loose4 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.048490268082860985 correlation 0.9969992929045239 | exploratory | phase5/results/forward.csv |
| P5 dipole | rapid4 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.07633559109678795 correlation 0.9953022569982463 | exploratory | phase5/results/forward.csv |
| P5 dipole | tight8 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.004673788793135001 correlation 0.9997700901770115 | exploratory | phase5/results/forward.csv |
| P5 dipole | p54 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.009739564375611614 correlation 0.9993064970322716 | exploratory | phase5/results/forward.csv |
| P5 dipole | p57 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.03649919190156889 correlation 0.9979782196658555 | exploratory | phase5/results/forward.csv |
| P5 dipole | p34 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.00024189507373736777 correlation 0.9999994279138724 | exploratory | phase5/results/forward.csv |
| P5 dipole | reference | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 5.16009671019331e-08 correlation 0.9999999999999967 | exploratory | phase5/results/forward.csv |
| P5 dipole | P2nom | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.8518570892021226 correlation 0.49993311403735313 | exploratory | phase5/results/forward.csv |
| P5 dipole | P2event | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.7271481372162396 correlation 0.6585363288435027 | exploratory | phase5/results/forward.csv |
| P5 dipole | P2hybrid | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.6808763722801598 correlation 0.7031562029699696 | exploratory | phase5/results/forward.csv |
| P5 dipole | linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.2950227206154574 correlation 0.9514987107115842 | exploratory | phase5/results/forward.csv |
| P5 dipole | P3 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.2582093969443114 correlation 0.9619308928960637 | exploratory | phase5/results/forward.csv |
| P5 dipole | P4 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.25798001807339166 correlation 0.9619221217024562 | exploratory | phase5/results/forward.csv |
| P5 dipole | P4fast | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.3031927708694284 correlation 0.9479207330966133 | exploratory | phase5/results/forward.csv |
| P5 dipole | grid | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.2666636781106426 correlation 0.9597420688605895 | exploratory | phase5/results/forward.csv |
| P5 dipole | patch | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.15894519779727756 correlation 0.9818680510041131 | exploratory | phase5/results/forward.csv |
| P5 dipole | patch32 | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.06888361687519079 correlation 0.994992351548805 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20patch | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.03195019452587795 correlation 0.9983052667254984 | exploratory | phase5/results/forward.csv |
| P5 dipole | C20cell | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.11235134776452346 correlation 0.9879848895428925 | exploratory | phase5/results/forward.csv |
| P5 dipole | C20long | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.10765415525511374 correlation 0.9890456161137373 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.03608604172505489 correlation 0.9982247607298309 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20small | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.027188730239788003 correlation 0.998447262692048 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.024891826050345435 correlation 0.9985332890097786 | exploratory | phase5/results/forward.csv |
| P5 dipole | paired | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.027100261021541627 correlation 0.9984514894395233 | exploratory | phase5/results/forward.csv |
| P5 dipole | gainloss | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.027434890983732783 correlation 0.9984444876163514 | exploratory | phase5/results/forward.csv |
| P5 dipole | F20linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.01137327715318156 correlation 0.9993963758732914 | exploratory | phase5/results/forward.csv |
| P5 dipole | F20net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.01062978079710248 correlation 0.9994069009149029 | exploratory | phase5/results/forward.csv |
| P5 dipole | F10linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.04159638295741368 correlation 0.9983074832379436 | exploratory | phase5/results/forward.csv |
| P5 dipole | F10net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.030158611543043057 correlation 0.9986966709442682 | exploratory | phase5/results/forward.csv |
| P5 dipole | Fvarlinear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.007501509403291761 correlation 0.9994777372560009 | exploratory | phase5/results/forward.csv |
| P5 dipole | Fvarnet | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.00690783024116428 correlation 0.9994818657572956 | exploratory | phase5/results/forward.csv |
| P5 dipole | mid8linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.022380261371096784 correlation 0.9985915401262133 | exploratory | phase5/results/forward.csv |
| P5 dipole | mid8net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.017651564299512812 correlation 0.9987969722819168 | exploratory | phase5/results/forward.csv |
| P5 dipole | tight8linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.005042283599434136 correlation 0.9997716010342688 | exploratory | phase5/results/forward.csv |
| P5 dipole | tight8net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.004489054764913928 correlation 0.9997836660031876 | exploratory | phase5/results/forward.csv |
| P5 dipole | loose4linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.04460985888324234 correlation 0.9973790296316801 | exploratory | phase5/results/forward.csv |
| P5 dipole | loose4net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.032329273062241294 correlation 0.998089460464107 | exploratory | phase5/results/forward.csv |
| P5 dipole | rapid4linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.058183606318089 correlation 0.9966590686364276 | exploratory | phase5/results/forward.csv |
| P5 dipole | rapid4net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.03912072214713766 correlation 0.9977090055172779 | exploratory | phase5/results/forward.csv |
| P5 dipole | p54linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.010353633297759655 correlation 0.9993118017586522 | exploratory | phase5/results/forward.csv |
| P5 dipole | p54net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.008947248307435741 correlation 0.9993262091292487 | exploratory | phase5/results/forward.csv |
| P5 dipole | p57linear | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.03267793241746128 correlation 0.9981820568451627 | exploratory | phase5/results/forward.csv |
| P5 dipole | p57net | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.024732305366362665 correlation 0.9985526726569425 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20one | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.028146459582558146 correlation 0.9984195518602448 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20shiftShort | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.02688078723330701 correlation 0.99845012837013 | exploratory | phase5/results/forward.csv |
| P5 dipole | D20shift | numerical study | see source | final | 256 | see source | — | — | — | — | raw relative L2 0.024949347935814655 correlation 0.9985208578700304 | exploratory | phase5/results/forward.csv |
| P6 ring | E/I GRUs | isolated + pair | 9216 | wiring-v1 | 128 schedules | 11/29/67 | 5.73760 | 0.23513 | 0.95654 | 0.93806 |  | exploratory | phase12/historical.csv |
| P6 sparse | E/I GRUs | isolated + pair | 9216 | wiring-v1 | 128 schedules | 11/29/67 | 5.72024 | 0.23386 | 0.96146 | 0.94362 |  | exploratory | phase12/historical.csv |
| P5 inverse | p54net | noise .001 | see source | continuous | 64 | see source | — | — | — | — | exc/inhib MAE 0.04387823364421953 / 0.18146751583844256 | exploratory | phase5/results/inversion.csv |
| P5 coverage | p54net | constant | see source | final | 256 | see source | — | — | — | — | nominal 90% coverage 0.90234375 | exploratory | phase5/results/conformal.csv |
| P5 coverage | p54net | ensemble | see source | final | 256 | see source | — | — | — | — | nominal 90% coverage 0.8828125 | exploratory | phase5/results/conformal.csv |
| phase7 | frozen-L5 | coverage / stress | see source | layer.csv | 128 | 11/29/67 | 32.26726 | 2.68104 | 0.16989 | 0.12999 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-L2 | coverage / stress | see source | layer.csv | 128 | 11/29/67 | 8.50739 | 0.41283 | 0.93822 | 0.88027 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-silent | coverage / stress | see source | layer.csv | 20 | 11/29/67 | 17.91135 | 9.50544 | 0.00000 | 0.00000 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-burst | coverage / stress | see source | layer.csv | 8 | 11/29/67 | 33.62239 | 1.27929 | 0.33898 | 0.23729 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-other | coverage / stress | see source | layer.csv | 100 | 11/29/67 | 35.03003 | 1.42830 | 0.15699 | 0.12270 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-step | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 30.00940 | 4.42012 | 0.23973 | 0.19812 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-ramp | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 29.00179 | 2.56358 | 0.07333 | 0.06000 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-noise | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 34.69458 | 2.29777 | 0.22065 | 0.15084 |  | exploratory | phase7/layer.csv |
| phase7 | frozen-synaptic | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 35.36326 | 1.44271 | 0.10923 | 0.08824 |  | exploratory | phase7/layer.csv |
| phase7 | tune-L5 | coverage / stress | see source | layer.csv | 128 | 11/29/67 | 12.94554 | 0.62726 | 0.49949 | 0.45914 |  | exploratory | phase7/layer.csv |
| phase7 | tune-L2 | coverage / stress | see source | layer.csv | 128 | 11/29/67 | 29.97919 | 1.10416 | 0.02303 | 0.01808 |  | exploratory | phase7/layer.csv |
| phase7 | tune-silent | coverage / stress | see source | layer.csv | 20 | 11/29/67 | 1.97375 | 0.75597 | nan | nan |  | exploratory | phase7/layer.csv |
| phase7 | tune-burst | coverage / stress | see source | layer.csv | 8 | 11/29/67 | 15.47163 | 0.58380 | 0.47143 | 0.47143 |  | exploratory | phase7/layer.csv |
| phase7 | tune-other | coverage / stress | see source | layer.csv | 100 | 11/29/67 | 14.93782 | 0.60499 | 0.50236 | 0.45790 |  | exploratory | phase7/layer.csv |
| phase7 | tune-step | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 11.77558 | 0.65154 | 0.47561 | 0.45314 |  | exploratory | phase7/layer.csv |
| phase7 | tune-ramp | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 11.23664 | 0.62409 | 0.47116 | 0.38624 |  | exploratory | phase7/layer.csv |
| phase7 | tune-noise | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 13.85138 | 0.63092 | 0.51368 | 0.47692 |  | exploratory | phase7/layer.csv |
| phase7 | tune-synaptic | coverage / stress | see source | layer.csv | 32 | 11/29/67 | 14.91857 | 0.60248 | 0.52252 | 0.49249 |  | exploratory | phase7/layer.csv |
| phase7 | low-1 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 5.70483 | 0.23217 | 0.96428 | 0.94148 |  | exploratory | phase7/feedback.csv |
| phase7 | low-4 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 10.72030 | 0.43450 | 0.86558 | 0.82059 |  | exploratory | phase7/feedback.csv |
| phase7 | base-1 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 5.33915 | 0.22352 | 0.95973 | 0.94661 |  | exploratory | phase7/feedback.csv |
| phase7 | base-4 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 10.48905 | 0.44191 | 0.85979 | 0.81678 |  | exploratory | phase7/feedback.csv |
| phase7 | high-1 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 4.80271 | 0.19477 | 0.97773 | 0.96683 |  | exploratory | phase7/feedback.csv |
| phase7 | high-4 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 9.50009 | 0.41015 | 0.87979 | 0.83389 |  | exploratory | phase7/feedback.csv |
| phase7 | short-1 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 5.55516 | 0.23177 | 0.96313 | 0.94657 |  | exploratory | phase7/feedback.csv |
| phase7 | short-4 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 10.73557 | 0.45393 | 0.86286 | 0.80813 |  | exploratory | phase7/feedback.csv |
| phase7 | long-1 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 4.96084 | 0.20295 | 0.97571 | 0.96192 |  | exploratory | phase7/feedback.csv |
| phase7 | long-4 | coverage / stress | see source | feedback.csv | 24 | 11/29/67 | 11.35878 | 0.47529 | 0.84604 | 0.79673 |  | exploratory | phase7/feedback.csv |
| phase7 | 1.0frozen | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 5.64098 | 0.23139 | 0.96559 | 0.94540 |  | exploratory | phase7/feedback.csv |
| phase7 | 1.0mixed | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 5.75007 | 0.23592 | 0.96106 | 0.93862 |  | exploratory | phase7/feedback.csv |
| phase7 | 1.0jitter | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 5.77768 | 0.23663 | 0.96122 | 0.94201 |  | exploratory | phase7/feedback.csv |
| phase7 | 1.0rollout | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 6.00964 | 0.24602 | 0.95438 | 0.93380 |  | exploratory | phase7/feedback.csv |
| phase7 | 1.0forced | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 4.69898 | 0.19008 | 0.97513 | 0.96351 |  | exploratory | phase7/feedback.csv |
| phase7 | 4.0frozen | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 11.30945 | 0.46889 | 0.85014 | 0.79852 |  | exploratory | phase7/feedback.csv |
| phase7 | 4.0mixed | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 11.14768 | 0.46204 | 0.85081 | 0.79935 |  | exploratory | phase7/feedback.csv |
| phase7 | 4.0jitter | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 11.41979 | 0.47339 | 0.84266 | 0.79085 |  | exploratory | phase7/feedback.csv |
| phase7 | 4.0rollout | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 11.84570 | 0.49060 | 0.82815 | 0.77473 |  | exploratory | phase7/feedback.csv |
| phase7 | 4.0forced | coverage / stress | see source | feedback.csv | 64 | 11/29/67 | 5.15851 | 0.21205 | 0.96584 | 0.95491 |  | exploratory | phase7/feedback.csv |
| phase7 | weak-continuous-16ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 3.58557 | 0.21102 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-16 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 4.94908 | 0.33244 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-32 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 5.75413 | 0.33305 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-48 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 4.32078 | 0.37121 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 11.01607 | 1.20381 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-80 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 17.85518 | 1.93909 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-96 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 16.98099 | 1.65613 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-112 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 11.08993 | 1.20582 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 12.28410 | 1.39486 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-144 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 17.61155 | 2.17595 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-160 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.53038 | 1.50934 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-176 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 8.72966 | 0.93595 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 12.28993 | 1.55322 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-208 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 17.83639 | 2.41129 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-224 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.45583 | 1.59793 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-16ms-240 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 9.84959 | 1.11493 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-64ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 5.74551 | 0.23845 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-64ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 17.71725 | 0.85572 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-64ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 16.87588 | 0.85713 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-continuous-64ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 17.29136 | 0.88849 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 3.58557 | 0.21102 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-16 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 4.94908 | 0.33244 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-32 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 5.75413 | 0.33305 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-48 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 4.32078 | 0.37121 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 18.04815 | 2.62814 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-80 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 20.75605 | 2.42576 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-96 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 17.26761 | 1.66303 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-112 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 11.03740 | 1.29444 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 19.60316 | 2.93667 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-144 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 19.33654 | 2.30967 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-160 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.67969 | 1.60437 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-176 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 9.20202 | 1.10763 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 17.77502 | 2.78806 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-208 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 19.34097 | 2.88954 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-224 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.71303 | 2.22223 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-16ms-240 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 10.41095 | 1.12913 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-64ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 5.74551 | 0.23845 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-64ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 20.35862 | 0.98514 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-64ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 19.34718 | 0.99146 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | weak-reset-64ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 19.21492 | 0.98349 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 4.54733 | 0.28563 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-16 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 8.13356 | 0.55634 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-32 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 12.08740 | 0.88411 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-48 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 11.15970 | 0.98620 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 12.77434 | 1.73977 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-80 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 24.83233 | 2.60789 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-96 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 22.20340 | 2.40273 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-112 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 16.42027 | 1.90745 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 15.18807 | 1.90169 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-144 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 24.79823 | 2.77864 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-160 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 21.59289 | 2.23844 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-176 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.71628 | 1.59019 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.05145 | 1.92895 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-208 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 23.20209 | 2.85062 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-224 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 19.76807 | 2.00010 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-16ms-240 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.69298 | 1.75779 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-64ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 11.28183 | 0.46782 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-64ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 22.88990 | 1.13012 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-64ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 22.95613 | 1.22289 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-continuous-64ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 21.94729 | 1.16615 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 4.54733 | 0.28563 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-16 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 8.13356 | 0.55634 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-32 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 12.08740 | 0.88411 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-48 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 11.15970 | 0.98620 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 20.07374 | 3.23071 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-80 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 27.75851 | 2.90400 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-96 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 20.78761 | 2.17509 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-112 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 14.84415 | 1.69833 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 23.32742 | 3.89808 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-144 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 25.50418 | 2.69231 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-160 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 23.34895 | 2.48908 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-176 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 15.42373 | 1.75732 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 20.99361 | 3.59702 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-208 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 24.93326 | 3.11110 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-224 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 20.18702 | 2.12675 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-16ms-240 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 15.36274 | 1.80883 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-64ms-0 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 11.28183 | 0.46782 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-64ms-64 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 24.69629 | 1.22024 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-64ms-128 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 25.59747 | 1.37049 | — | — |  | exploratory | phase7/drift.csv |
| phase7 | strong-reset-64ms-192 | coverage / stress | see source | drift.csv | 24 | 11/29/67 | 24.19660 | 1.28789 | — | — |  | exploratory | phase7/drift.csv |
| phase8 | frozen | coverage / stress | see source | coverage.csv | 24 | 11/29/67 | 32.51082 | 3.18927 | 0.15742 | — |  | exploratory | phase8/coverage.csv |
| phase8 | n4 | coverage / stress | see source | coverage.csv | 24 | 11/29/67 | 15.33990 | 0.88136 | 0.49003 | — |  | exploratory | phase8/coverage.csv |
| phase8 | n16 | coverage / stress | see source | coverage.csv | 24 | 11/29/67 | 13.29070 | 0.68702 | 0.55581 | — |  | exploratory | phase8/coverage.csv |
| phase8 | n32 | coverage / stress | see source | coverage.csv | 24 | 11/29/67 | 13.36840 | 0.66636 | 0.49605 | — |  | exploratory | phase8/coverage.csv |
| phase8 | adapt | coverage / stress | see source | coverage.csv | 24 | 11/29/67 | 13.78955 | 0.72946 | 0.41485 | — |  | exploratory | phase8/coverage.csv |
| P9 L5 | GRU | constant-2400 | 2400 | long9 | 128 profiles | 11/29/67 | 7.62647 | 0.39621 | 0.89024 | — |  | exploratory | phase9/long_scores.csv |
| P9 L5 | GRU | constant-7200 | 7200 | long9 | 128 profiles | 11/29/67 | 6.30325 | 0.30764 | 0.95952 | — |  | exploratory | phase9/long_scores.csv |
| P9 L5 | GRU | cosine-7200 | 7200 | long9 | 128 profiles | 11/29/67 | 3.50228 | 0.18678 | 0.98263 | — |  | exploratory | phase9/long_scores.csv |
| P10 matched | gru | 41000–41511 cosine | 7200 | 43000–43127 | 128 profiles / 1536 traces / 3 templates / 4 drives | 11/29/67 | 4.40521 | 0.21016 | 0.95319 | 0.94067 |  | exploratory | phase10/matched_test.csv |
| P10 matched | wide | 41000–41511 cosine | 7200 | 43000–43127 | 128 profiles / 1536 traces / 3 templates / 4 drives | 11/29/67 | 3.26221 | 0.15473 | 0.96903 | 0.96342 |  | exploratory | phase10/matched_test.csv |
| P10 matched | multi | 41000–41511 cosine | 7200 | 43000–43127 | 128 profiles / 1536 traces / 3 templates / 4 drives | 11/29/67 | 4.39679 | 0.21316 | 0.94800 | 0.93016 |  | exploratory | phase10/matched_test.csv |
| P10 horizon | GRU | train/test ms 64 256 | 7200 | L5 horizon | 128 profiles | 11/29/67 | 18.67361 | 0.88350 | 0.60515 | 0.58026 |  | exploratory | phase10/horizon_scores.csv |
| P10 horizon | GRU | train/test ms 64 512 | 7200 | L5 horizon | 128 profiles | 11/29/67 | 26.10676 | 1.13021 | 0.40142 | 0.38487 |  | exploratory | phase10/horizon_scores.csv |
| P10 horizon | GRU | train/test ms 128 256 | 7200 | L5 horizon | 128 profiles | 11/29/67 | 11.56315 | 0.59382 | 0.68481 | 0.66613 |  | exploratory | phase10/horizon_scores.csv |
| P10 horizon | GRU | train/test ms 128 512 | 7200 | L5 horizon | 128 profiles | 11/29/67 | 16.20249 | 0.82988 | 0.45005 | 0.43763 |  | exploratory | phase10/horizon_scores.csv |
| P10 horizon | GRU | train/test ms 256 256 | 7200 | L5 horizon | 128 profiles | 11/29/67 | 7.49940 | 0.39525 | 0.78061 | 0.74025 |  | exploratory | phase10/horizon_scores.csv |
| P10 horizon | GRU | train/test ms 256 512 | 7200 | L5 horizon | 128 profiles | 11/29/67 | 12.03531 | 0.65497 | 0.54223 | 0.51113 |  | exploratory | phase10/horizon_scores.csv |
| P10 pilot | gru -1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 17.29267 | 0.82958 | 0.22542 | 0.17834 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | gru 0 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.35365 | 0.89352 | 0.14933 | 0.10671 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | gru 1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.49961 | 1.00723 | 0.01415 | 0.00354 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | gru 2 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 24.93838 | 2.19319 | 0.01065 | 0.00558 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | gru 3 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.63603 | 1.02588 | 0.04640 | 0.01933 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | gru 4 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 23.50446 | 1.05328 | 0.01766 | 0.00434 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | local -1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 19.35538 | 0.92403 | 0.08558 | 0.08039 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | local 0 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 23.92354 | 0.92190 | 0.13170 | 0.12421 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | local 1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 20.79733 | 0.92853 | 0.00602 | 0.00602 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | local 2 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 23.65470 | 1.74554 | 0.00000 | 0.00000 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | local 3 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 19.91350 | 0.91367 | 0.03189 | 0.02592 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | local 4 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.08609 | 0.97188 | 0.00000 | 0.00000 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | multi -1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 15.49759 | 0.73764 | 0.46482 | 0.42319 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | multi 0 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.89265 | 0.94755 | 0.32376 | 0.22890 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | multi 1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.34884 | 1.01838 | 0.07819 | 0.06753 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | multi 2 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 24.66796 | 2.46565 | 0.01552 | 0.01016 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | multi 3 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 23.60123 | 1.08237 | 0.21829 | 0.12310 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | multi 4 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 24.79835 | 1.12260 | 0.07488 | 0.04680 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | spectral -1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 20.16402 | 1.00132 | 0.00101 | 0.00101 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | spectral 0 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.95784 | 0.91666 | 0.00798 | 0.00399 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | spectral 1 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 21.01273 | 0.95246 | 0.00000 | 0.00000 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | spectral 2 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 21.74170 | 1.45233 | 0.00000 | 0.00000 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | spectral 3 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 20.95831 | 0.95204 | 0.00000 | 0.00000 |  | exploratory | phase10/grid_scores.csv |
| P10 pilot | spectral 4 | held label, -1 all, 4 joint | 300 | grid validation | 24 profiles | 11/29/67 | 22.87803 | 1.02965 | 0.00000 | 0.00000 |  | exploratory | phase10/grid_scores.csv |
| P11 scaling | deriv | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.20850 | 0.15233 | 0.97199 | 0.96732 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | distill | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 4.67651 | 0.21885 | 0.94716 | 0.93409 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | exp | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.23559 | 0.15348 | 0.97155 | 0.96473 |  | exploratory | phase11/learning_means.csv |
| P11 horizon | hclock | cosine 256 ms | 1800 | 512 ms L5 | 64 profiles | 11/29/67 | 9.58392 | 0.52817 | 0.58798 | 0.54652 |  | exploratory | phase11/learning_means.csv |
| P11 horizon | hclock | cosine 512 ms | 1800 | 512 ms L5 | 64 profiles | 11/29/67 | 8.24702 | 0.45527 | 0.61450 | 0.58354 |  | exploratory | phase11/learning_means.csv |
| P11 horizon | hrandom | cosine 256 ms | 1800 | 512 ms L5 | 64 profiles | 11/29/67 | 8.20164 | 0.44999 | 0.78376 | 0.70667 |  | exploratory | phase11/learning_means.csv |
| P11 horizon | hrandom | cosine 512 ms | 1800 | 512 ms L5 | 64 profiles | 11/29/67 | 7.86760 | 0.43311 | 0.72526 | 0.67464 |  | exploratory | phase11/learning_means.csv |
| P11 horizon | hzero | cosine 256 ms | 1800 | 512 ms L5 | 64 profiles | 11/29/67 | 8.97151 | 0.49455 | 0.69663 | 0.62705 |  | exploratory | phase11/learning_means.csv |
| P11 horizon | hzero | cosine 512 ms | 1800 | 512 ms L5 | 64 profiles | 11/29/67 | 8.76416 | 0.48373 | 0.59850 | 0.55447 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | linear | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.16859 | 0.15001 | 0.96905 | 0.96340 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | raw | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 4.34899 | 0.20695 | 0.95954 | 0.94304 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | residual | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.42252 | 0.16474 | 0.97102 | 0.96439 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | spike | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.33013 | 0.15491 | 0.97388 | 0.96805 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w128 | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 2.77462 | 0.13040 | 0.97959 | 0.97340 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w192 | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 2.75509 | 0.12869 | 0.97909 | 0.97212 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w60 | cosine 1024 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.22502 | 0.15817 | 0.96737 | 0.96072 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w60 | cosine 2048 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.28006 | 0.15728 | 0.96944 | 0.96378 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w60 | cosine 4096 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.27496 | 0.15751 | 0.97326 | 0.96801 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w60 | cosine 512 profiles | 15000 | 42000–42063 validation | 64 profiles | 11/29/67 | 2.53153 | 0.12006 | 0.97832 | 0.97348 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w60 | cosine 512 profiles | 30000 | 42000–42063 validation | 64 profiles | 11/29/67 | 2.16260 | 0.10263 | 0.98162 | 0.97739 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w60 | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 3.35328 | 0.15635 | 0.97066 | 0.96345 |  | exploratory | phase11/learning_means.csv |
| P11 scaling | w96 | cosine 512 profiles | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 2.99007 | 0.13836 | 0.97356 | 0.96889 |  | exploratory | phase11/learning_means.csv |
| P11 ensemble | GRU60 x3 | prediction average | 7200 | 42000–42063 validation | 64 profiles | 11/29/67 | 2.96947 | 0.13781 | 0.97004 | 0.96592 |  | exploratory | phase11/ensemble.csv |
| P11 events | left | frozen wide | 7200 | L5 pyramidal | 64 profiles | 11/29/67 | 5.37364 | 0.22861 | 0.98077 | 0.93956 |  | exploratory | phase11/offset.csv |
| P11 events | exact | frozen wide | 7200 | L5 pyramidal | 64 profiles | 11/29/67 | 4.06060 | 0.17389 | 0.98081 | 0.93704 |  | exploratory | phase11/offset.csv |
| P11 events | nearest | frozen wide | 7200 | L5 pyramidal | 64 profiles | 11/29/67 | 4.96645 | 0.21242 | 0.97669 | 0.94652 |  | exploratory | phase11/offset.csv |
| P11 events | fractional | frozen wide | 7200 | L5 pyramidal | 64 profiles | 11/29/67 | 3.92928 | 0.16812 | 0.98078 | 0.95886 |  | exploratory | phase11/offset.csv |
| P11 events | solver | frozen wide | 7200 | L5 pyramidal | 64 profiles | fixed | 4.87993 | 0.20743 | 0.97976 | 0.97976 |  | exploratory | phase11/offset.csv |
| P11 events | left | frozen wide | 7200 | L2 pyramidal | 64 profiles | 11/29/67 | 6.12244 | 0.23944 | 0.97004 | 0.94474 |  | exploratory | phase11/type0-offset.csv |
| P11 events | exact | frozen wide | 7200 | L2 pyramidal | 64 profiles | 11/29/67 | 4.30271 | 0.16732 | 0.97639 | 0.96690 |  | exploratory | phase11/type0-offset.csv |
| P11 events | nearest | frozen wide | 7200 | L2 pyramidal | 64 profiles | 11/29/67 | 5.47818 | 0.21200 | 0.96658 | 0.93795 |  | exploratory | phase11/type0-offset.csv |
| P11 events | fractional | frozen wide | 7200 | L2 pyramidal | 64 profiles | 11/29/67 | 4.72744 | 0.18335 | 0.96974 | 0.96020 |  | exploratory | phase11/type0-offset.csv |
| P11 events | solver | frozen wide | 7200 | L2 pyramidal | 64 profiles | fixed | 5.87526 | 0.22973 | 0.99526 | 0.95735 |  | exploratory | phase11/type0-offset.csv |
| P11 events | left | frozen wide | 7200 | L2 basket | 64 profiles | 11/29/67 | 6.73877 | 0.30438 | 0.96457 | 0.95419 |  | exploratory | phase11/type1-offset.csv |
| P11 events | exact | frozen wide | 7200 | L2 basket | 64 profiles | 11/29/67 | 3.45294 | 0.15590 | 0.98090 | 0.97394 |  | exploratory | phase11/type1-offset.csv |
| P11 events | nearest | frozen wide | 7200 | L2 basket | 64 profiles | 11/29/67 | 6.08468 | 0.27442 | 0.96181 | 0.96007 |  | exploratory | phase11/type1-offset.csv |
| P11 events | fractional | frozen wide | 7200 | L2 basket | 64 profiles | 11/29/67 | 4.07789 | 0.18353 | 0.97824 | 0.97302 |  | exploratory | phase11/type1-offset.csv |
| P11 events | solver | frozen wide | 7200 | L2 basket | 64 profiles | fixed | 7.35785 | 0.33186 | 0.97698 | 0.97187 |  | exploratory | phase11/type1-offset.csv |
| P11 predicted feedback | isolated False | frozen wide | 7200 | 62000+ | 16 schedules | 11/29/67 | 3.58487 | 0.15943 | 0.95768 | 0.94597 |  | exploratory | phase11/circuits.csv |
| P11 predicted feedback | ring True | frozen wide | 7200 | 62000+ | 16 schedules | 11/29/67 | 6.47486 | 0.30073 | 0.90673 | 0.87091 |  | exploratory | phase11/circuits.csv |
| P11 predicted feedback | ring False | frozen wide | 7200 | 62000+ | 16 schedules | 11/29/67 | 17.63016 | 0.87001 | 0.62306 | 0.55335 |  | exploratory | phase11/circuits.csv |
| P11 predicted feedback | sparse True | frozen wide | 7200 | 62000+ | 16 schedules | 11/29/67 | 8.03495 | 0.35433 | 0.86968 | 0.82857 |  | exploratory | phase11/circuits.csv |
| P11 predicted feedback | sparse False | frozen wide | 7200 | 62000+ | 16 schedules | 11/29/67 | 16.51736 | 0.75835 | 0.64553 | 0.54081 |  | exploratory | phase11/circuits.csv |
| P11 input kHz | 1 native | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.31829 | 1.20960 | 0.06917 | 0.03597 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 1 converted | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.86774 | 0.18622 | 0.95794 | 0.94603 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 2 native | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.89839 | 0.18706 | 0.95446 | 0.94497 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 2 converted | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.89839 | 0.18706 | 0.95446 | 0.94497 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 4 native | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.58167 | 1.26992 | 0.10634 | 0.07285 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 4 converted | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.89731 | 0.18703 | 0.95446 | 0.94497 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 8 native | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.34715 | 1.30571 | 0.15050 | 0.08075 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 8 converted | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.89709 | 0.18702 | 0.95446 | 0.94497 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 16 native | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.49212 | 1.31697 | 0.05313 | 0.03812 |  | exploratory | phase11/resample.csv |
| P11 input kHz | 16 converted | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.89704 | 0.18702 | 0.95446 | 0.94497 |  | exploratory | phase11/resample.csv |
| P11 trunk, in/out kHz | frozen 1.0 2 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.73296 | 0.18151 | 0.95561 | 0.79897 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.89839 | 0.18706 | 0.95446 | 0.94497 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 2 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.06848 | 0.19370 | 0.95446 | 0.93785 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 2 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.09943 | 0.19480 | 0.95446 | 0.92125 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 2 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.10077 | 0.19480 | 0.95446 | 0.91176 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.025 1.0 2 1 | solver | — | 61000+ | 16 profiles | fixed | 0.96907 | 0.03907 | 0.99647 | 0.91873 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.025 1.0 2 2 | solver | — | 61000+ | 16 profiles | fixed | 1.08979 | 0.04387 | 0.99647 | 0.99647 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.025 1.0 2 4 | solver | — | 61000+ | 16 profiles | fixed | 1.08604 | 0.04374 | 0.99647 | 0.99647 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.025 1.0 2 8 | solver | — | 61000+ | 16 profiles | fixed | 1.08270 | 0.04362 | 0.99647 | 0.99647 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.025 1.0 2 16 | solver | — | 61000+ | 16 profiles | fixed | 1.08282 | 0.04363 | 0.99647 | 0.99647 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.05 1.0 2 1 | solver | — | 61000+ | 16 profiles | fixed | 2.62356 | 0.10726 | 0.99291 | 0.84397 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.05 1.0 2 2 | solver | — | 61000+ | 16 profiles | fixed | 2.86634 | 0.11719 | 0.99291 | 0.98582 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.05 1.0 2 4 | solver | — | 61000+ | 16 profiles | fixed | 2.84607 | 0.11628 | 0.99291 | 0.98582 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.05 1.0 2 8 | solver | — | 61000+ | 16 profiles | fixed | 2.85103 | 0.11651 | 0.99291 | 0.98582 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | 0.05 1.0 2 16 | solver | — | 61000+ | 16 profiles | fixed | 2.85022 | 0.11649 | 0.98582 | 0.98582 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 2 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.00871 | 0.19629 | 0.97386 | 0.80039 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.19833 | 0.20418 | 0.96797 | 0.91578 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 2 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.37971 | 0.21112 | 0.96560 | 0.88731 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 2 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.40967 | 0.21210 | 0.96560 | 0.88256 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 2 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.41105 | 0.21208 | 0.96085 | 0.87307 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 2 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.87007 | 0.24055 | 0.92087 | 0.75304 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.04919 | 0.24679 | 0.88721 | 0.83726 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 2 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.23405 | 0.25352 | 0.87769 | 0.82773 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 2 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.26514 | 0.25446 | 0.87532 | 0.82058 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 2 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.26623 | 0.25440 | 0.87294 | 0.80870 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 1 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.52359 | 1.22388 | 0.08022 | 0.02213 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 1 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.31829 | 1.20960 | 0.06917 | 0.03597 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 1 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.26036 | 1.20418 | 0.06087 | 0.03320 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 1 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.24858 | 1.20214 | 0.05535 | 0.02766 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 1 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.24151 | 1.20134 | 0.04982 | 0.02766 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 1 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.84232 | 1.21665 | 0.06886 | 0.02205 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 1 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.63569 | 1.20317 | 0.05508 | 0.03584 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 1 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.57735 | 1.19806 | 0.04684 | 0.02754 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 1 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.56494 | 1.19615 | 0.04684 | 0.02476 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 1 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 26.55754 | 1.19541 | 0.04684 | 0.02476 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 1 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 22.81358 | 0.97074 | 0.15302 | 0.00000 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 1 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 22.35771 | 0.95094 | 0.07899 | 0.00000 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 1 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 22.25237 | 0.94622 | 0.02717 | 0.00000 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 1 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 22.23204 | 0.94504 | 0.01235 | 0.00000 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 1 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 22.22437 | 0.94480 | 0.00988 | 0.00000 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 4 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.33774 | 1.25840 | 0.08469 | 0.03065 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 4 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.58167 | 1.26992 | 0.10634 | 0.07285 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 4 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.58419 | 1.26713 | 0.09973 | 0.06841 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 4 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.49953 | 1.26053 | 0.09973 | 0.06643 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 4 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.47657 | 1.25859 | 0.09973 | 0.06234 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 4 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.53492 | 1.23352 | 0.11011 | 0.03435 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 4 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.67487 | 1.23163 | 0.11175 | 0.06957 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 4 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.66817 | 1.22987 | 0.09192 | 0.05909 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 4 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.57838 | 1.22364 | 0.08999 | 0.05708 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 4 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.55391 | 1.22184 | 0.08999 | 0.05282 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 4 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 15.17226 | 0.66570 | 0.51299 | 0.14298 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 4 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 15.19802 | 0.66342 | 0.48373 | 0.25442 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 4 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 15.20167 | 0.66487 | 0.47211 | 0.12579 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 4 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 15.15338 | 0.66272 | 0.46684 | 0.06513 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 4 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 15.13959 | 0.66221 | 0.46217 | 0.04457 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 8 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.38359 | 1.33177 | 0.08923 | 0.02451 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 8 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.34715 | 1.30571 | 0.15050 | 0.08075 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 8 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.38326 | 1.30690 | 0.18447 | 0.07941 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 8 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.39532 | 1.30590 | 0.17915 | 0.07157 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 8 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.32238 | 1.30089 | 0.17779 | 0.06157 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 8 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.67538 | 1.23130 | 0.13139 | 0.04375 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 8 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.92720 | 1.24276 | 0.16209 | 0.08645 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 8 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.94491 | 1.23503 | 0.18299 | 0.08515 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 8 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.96019 | 1.23412 | 0.17138 | 0.07650 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 8 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.89043 | 1.22978 | 0.16682 | 0.06763 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 8 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.20957 | 0.75547 | 0.49153 | 0.07821 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 8 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.30915 | 0.75574 | 0.41123 | 0.09603 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 8 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.30462 | 0.75684 | 0.30853 | 0.06385 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 8 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.30588 | 0.75746 | 0.26732 | 0.04430 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 8 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.29204 | 0.75711 | 0.25090 | 0.04106 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 16 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.23110 | 1.32968 | 0.06332 | 0.01844 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 16 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.49212 | 1.31697 | 0.05313 | 0.03812 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 16 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.44919 | 1.31145 | 0.05899 | 0.03674 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 16 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.42132 | 1.30773 | 0.07283 | 0.04248 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.0 16 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.41375 | 1.30602 | 0.07489 | 0.04094 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 16 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 23.84578 | 1.24598 | 0.08992 | 0.02427 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 16 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.06277 | 1.22855 | 0.09718 | 0.04889 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 16 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.10625 | 1.22587 | 0.07291 | 0.04193 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 16 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.12536 | 1.22343 | 0.07457 | 0.04194 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.0 16 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 24.13123 | 1.22347 | 0.07554 | 0.04140 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 16 1 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.81896 | 0.78513 | 0.42048 | 0.05397 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 16 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.86408 | 0.78267 | 0.29835 | 0.09043 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 16 4 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.86623 | 0.78400 | 0.20597 | 0.09029 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 16 8 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.86939 | 0.78467 | 0.17014 | 0.09029 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.0 16 16 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 17.86873 | 0.78510 | 0.14636 | 0.08691 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 0.8 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.81632 | 0.22305 | 0.95101 | 0.93640 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 0.8 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.41407 | 0.25477 | 0.95981 | 0.86998 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 0.8 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 6.28511 | 0.29615 | 0.86984 | 0.80824 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 0.9 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.08162 | 0.19352 | 0.95446 | 0.94483 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 0.9 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.60875 | 0.22127 | 0.96560 | 0.89205 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 0.9 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.46384 | 0.26316 | 0.87533 | 0.82063 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.1 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 3.99576 | 0.19181 | 0.95921 | 0.93311 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.1 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.11733 | 0.20108 | 0.97746 | 0.92527 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.1 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.01449 | 0.24598 | 0.90384 | 0.85393 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | frozen 1.2 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.24606 | 0.20302 | 0.97251 | 0.92446 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | w60 1.2 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 4.22345 | 0.20678 | 0.98571 | 0.94048 |  | exploratory | phase11/transfer.csv |
| P11 trunk, in/out kHz | exp 1.2 2 2 | frozen wide | 7200 | 61000+ | 16 profiles | 11/29/67 | 5.13007 | 0.25179 | 0.91425 | 0.86656 |  | exploratory | phase11/transfer.csv |
| P11 human | proxy | trace weights, 1 train donors | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 8.69262 | 0.76833 | 0.00097 | 0.00000 |  | exploratory | phase11/adaptation_means.csv |
| P11 human | proxy | trace weights, 16 train donors | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.06327 | 0.65422 | 0.00000 | 0.00000 |  | exploratory | phase11/adaptation_means.csv |
| P11 human | proxy | trace weights, 4 train donors | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.61431 | 0.69964 | 0.00000 | 0.00000 |  | exploratory | phase11/adaptation_means.csv |
| P11 human | rest | trace weights, 1 train donors | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 8.50109 | 0.94914 | 0.00306 | 0.00306 |  | exploratory | phase11/adaptation_means.csv |
| P11 human | rest | trace weights, 16 train donors | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.25553 | 0.74307 | 0.00000 | 0.00000 |  | exploratory | phase11/adaptation_means.csv |
| P11 human | rest | trace weights, 4 train donors | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.51996 | 0.76415 | 0.00000 | 0.00000 |  | exploratory | phase11/adaptation_means.csv |
| P12 normalized | pretrained | 16 donors, rest and current | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.65841 | 0.69222 | 0.00000 | 0.00000 |  | exploratory | phase12/normalized.csv |
| P12 normalized | scratch | 16 donors, rest and current | 300 | human validation | 22 donors / 145 sweeps | 11/29/67 | 7.74157 | 0.73513 | 0.00000 | 0.00000 |  | exploratory | phase12/normalized.csv |
| P5 coverage | Fvarnet | ensemble | see source | final | 256 | see source | — | — | — | — | nominal 90% coverage 0.91015625 | exploratory | phase5/results/conformal.csv |
| Paired normalized_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | normalized_pairs | 22 | 11/29/67 | — | — | — | — | rmse change -0.08315298575645258 95% CI [-0.1851299678335911, 0.018814814812054784] | exploratory | phase12/normalized_pairs.csv |
| Paired normalized_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | normalized_pairs | 22 | 11/29/67 | — | — | — | — | relative change -0.04291211312305854 95% CI [-0.06858943857996665, -0.020130522222891644] | exploratory | phase12/normalized_pairs.csv |
| Paired normalized_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | normalized_pairs | 22 | 11/29/67 | — | — | — | — | F1 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/normalized_pairs.csv |
| Paired normalized_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | normalized_pairs | 22 | 11/29/67 | — | — | — | — | F05 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/normalized_pairs.csv |
| P12 seed | GRU60-7200 | cosine | 7200 | fresh | 128 profiles | 11 | 3.27345 | 0.14979 | 0.97604 | 0.96936 |  | locked test | phase12/final_seeds.csv |
| P12 seed | GRU60-7200 | cosine | 7200 | fresh | 128 profiles | 29 | 3.30503 | 0.15230 | 0.97549 | 0.96908 |  | locked test | phase12/final_seeds.csv |
| P12 seed | GRU60-7200 | cosine | 7200 | fresh | 128 profiles | 67 | 3.28826 | 0.14915 | 0.97212 | 0.96540 |  | locked test | phase12/final_seeds.csv |
| P12 seed | GRU60-30000 | cosine | 30000 | fresh | 128 profiles | 11 | 1.90712 | 0.08598 | 0.98925 | 0.98484 |  | locked test | phase12/final_seeds.csv |
| P12 seed | GRU60-30000 | cosine | 30000 | fresh | 128 profiles | 29 | 1.98100 | 0.09204 | 0.99007 | 0.98510 |  | locked test | phase12/final_seeds.csv |
| P12 seed | GRU60-30000 | cosine | 30000 | fresh | 128 profiles | 67 | 2.09353 | 0.09466 | 0.98871 | 0.98430 |  | locked test | phase12/final_seeds.csv |
| Paired final_pairs | GRU60-30000 vs GRU60-7200 | profile or donor bootstrap | see arms | final_pairs | 128 | 11/29/67 | — | — | — | — | rmse change -1.2950342575824003 95% CI [-1.355258369493186, -1.2392407668270342] | locked test | phase12/final_pairs.csv |
| Paired final_pairs | GRU60-30000 vs GRU60-7200 | profile or donor bootstrap | see arms | final_pairs | 128 | 11/29/67 | — | — | — | — | relative change -0.059523113397129776 95% CI [-0.06262243022446255, -0.05656157600764008] | locked test | phase12/final_pairs.csv |
| Paired final_pairs | GRU60-30000 vs GRU60-7200 | profile or donor bootstrap | see arms | final_pairs | 128 | 11/29/67 | — | — | — | — | F1 change 0.014790152195253703 95% CI [0.011781800773771996, 0.017994168845056547] | locked test | phase12/final_pairs.csv |
| Paired final_pairs | GRU60-30000 vs GRU60-7200 | profile or donor bootstrap | see arms | final_pairs | 128 | 11/29/67 | — | — | — | — | F05 change 0.016801283510859966 95% CI [0.013358566461562702, 0.020446616341953484] | locked test | phase12/final_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-left | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | rmse change -1.4443675345058153 95% CI [-1.9637472547862607, -0.9253888846809473] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-left | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | relative change -0.060494040077828326 95% CI [-0.08224523049684285, -0.03874414099323446] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-left | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F1 change 1.1197894795644814e-05 95% CI [-0.0080971659919028, 0.008401084010840058] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-left | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F05 change 0.019294111550003823 95% CI [-0.010764262033213234, 0.04946135391350266] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-nearest | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | rmse change -1.0371786825207705 95% CI [-1.4551099611844995, -0.6289676819408067] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-nearest | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | relative change -0.04429697469726224 95% CI [-0.06229571134290003, -0.026803493548299636] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-nearest | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F1 change 0.004092692868822523 95% CI [-0.005723699285930975, 0.017980922007704396] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-nearest | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F05 change 0.012334113973458183 95% CI [-0.004161329619114703, 0.029788341356487457] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-linear | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-linear | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-linear | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F1 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-linear | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F05 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-cubic | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | rmse change -0.06216288390530167 95% CI [-0.13574530944479862, 0.026207997810449548] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-cubic | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | relative change -0.0024712676966014147 95% CI [-0.005610352269284619, 0.0013251171349052222] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-cubic | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F1 change 0.0014741499872085173 95% CI [-0.0026219394640447646, 0.006706355514116747] | exploratory | phase12/events_pairs.csv |
| Paired events_pairs | frozen-fractional vs frozen-cubic | profile or donor bootstrap | see arms | events_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.003979268376774869 95% CI [-0.017729263746702785, 0.005600076085186981] | exploratory | phase12/events_pairs.csv |
| Paired human_pairs | proxy vs flat | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | rmse change -6.924702629799836 95% CI [-8.141271608600281, -5.711174502066978] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs flat | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | relative change -0.30778377265384094 95% CI [-0.4198511283284154, -0.18519407562415335] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs flat | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F1 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs flat | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F05 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs mean | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | rmse change -1.1147291125088907 95% CI [-1.8159464246877057, -0.4200485593382377] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs mean | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | relative change -0.2670737389581632 95% CI [-0.4123805450981813, -0.1399455106253026] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs mean | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F1 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs mean | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F05 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs glm | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | rmse change -1.30190720778901 95% CI [-1.6512318359183558, -0.9694982726259175] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs glm | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | relative change -0.11281225922281923 95% CI [-0.20616539025068886, 0.00023574281073869986] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs glm | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F1 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs glm | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F05 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs alif | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | rmse change -1.9506465451941244 95% CI [-2.7259934357494036, -1.1897829552954267] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs alif | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | relative change -0.0039573648460393684 95% CI [-0.1018587845605218, 0.11655623917039015] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs alif | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F1 change -0.005128205128205128 95% CI [-0.014814814814814814, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | proxy vs alif | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F05 change -0.003418803418803419 95% CI [-0.0125, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | rmse change 0.006302997115431808 95% CI [-0.07132394409622207, 0.08015291546420841] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | relative change -0.04073391230864032 95% CI [-0.054320170286090735, -0.02816698250627531] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F1 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired human_pairs | pretrained vs scratch | profile or donor bootstrap | see arms | human_pairs | 22 | 11/29/67 | — | — | — | — | F05 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/human_pairs.csv |
| Paired within_pairs | proxy vs other_sweeps | profile or donor bootstrap | see arms | within_pairs | 22 | 11/29/67 | — | — | — | — | rmse change -1.9826223304534745 95% CI [-3.1023814897163158, -0.8406633359739855] | exploratory | phase12/within_pairs.csv |
| Paired within_pairs | proxy vs other_sweeps | profile or donor bootstrap | see arms | within_pairs | 22 | 11/29/67 | — | — | — | — | relative change -0.5245058207019057 95% CI [-0.8182408653572456, -0.29948958745510335] | exploratory | phase12/within_pairs.csv |
| Paired within_pairs | proxy vs other_sweeps | profile or donor bootstrap | see arms | within_pairs | 22 | 11/29/67 | — | — | — | — | F1 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/within_pairs.csv |
| Paired within_pairs | proxy vs other_sweeps | profile or donor bootstrap | see arms | within_pairs | 22 | 11/29/67 | — | — | — | — | F05 change 0.0 95% CI [0.0, 0.0] | exploratory | phase12/within_pairs.csv |
| Paired interaction | interaction vs control | profile or donor bootstrap | see arms | interaction | 64 | 11/29/67 | — | — | — | — | rmse change 2.295898376816732 95% CI [1.6391077695626493, 2.9615823855764045] | exploratory | phase12/interaction.csv |
| Paired interaction | interaction vs control | profile or donor bootstrap | see arms | interaction | 64 | 11/29/67 | — | — | — | — | relative change 0.09589855155238017 95% CI [0.06837656799630516, 0.1237583905812385] | exploratory | phase12/interaction.csv |
| Paired interaction | interaction vs control | profile or donor bootstrap | see arms | interaction | 64 | 11/29/67 | — | — | — | — | F1 change -0.005339212552897932 95% CI [-0.02419843756020148, 0.01288418053842519] | exploratory | phase12/interaction.csv |
| Paired interaction | interaction vs control | profile or donor bootstrap | see arms | interaction | 64 | 11/29/67 | — | — | — | — | F05 change -0.0242371333578264 95% CI [-0.06620698494930057, 0.012965521887800641] | exploratory | phase12/interaction.csv |
| Paired short_pairs | 256ms-1.0 vs 64ms-1.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 1.5149719045255292 95% CI [1.261388813190087, 1.7716499943670545] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-1.0 vs 64ms-1.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.05805360203662491 95% CI [0.04753532456258456, 0.06868260117735092] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-1.0 vs 64ms-1.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F1 change -0.013173712652962077 95% CI [-0.020091619425187567, -0.00673877753365682] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-1.0 vs 64ms-1.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.020491412552246735 95% CI [-0.028713005535800314, -0.012250617236574491] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-1.5 vs 64ms-1.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 1.4917677114798673 95% CI [1.1928528508052423, 1.7807425508206638] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-1.5 vs 64ms-1.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.05844611734888239 95% CI [0.04623050988967903, 0.07037253189758827] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-1.5 vs 64ms-1.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F1 change -0.015355631893156585 95% CI [-0.022460300971055565, -0.008350165903804194] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-1.5 vs 64ms-1.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.024790079527068243 95% CI [-0.033823031683258994, -0.015998571993201042] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.0 vs 64ms-2.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 1.3543226635849415 95% CI [0.9913742633166158, 1.731742530877177] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.0 vs 64ms-2.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.052215419074026326 95% CI [0.03735261105451419, 0.06784928125346754] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.0 vs 64ms-2.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F1 change -0.017671192407850533 95% CI [-0.026897206366166014, -0.009194359139075568] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.0 vs 64ms-2.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.02510298760090146 95% CI [-0.03698200089234399, -0.013731420077861274] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.5 vs 64ms-2.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 1.301114552773317 95% CI [0.9204313886173281, 1.6712940159628644] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.5 vs 64ms-2.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.05064242880020037 95% CI [0.03546385226755677, 0.06586234993434831] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.5 vs 64ms-2.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F1 change -0.02153270893017245 95% CI [-0.030717957847396265, -0.012390087980565621] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-2.5 vs 64ms-2.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.02803376045822048 95% CI [-0.03954386974452862, -0.01677171812410839] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.0 vs 64ms-3.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 0.8753301674628773 95% CI [0.42006156197272565, 1.294465745996812] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.0 vs 64ms-3.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.03340373341695829 95% CI [0.014731722045597867, 0.05088929409851515] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.0 vs 64ms-3.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F1 change -0.014322029952640647 95% CI [-0.02521968372318841, -0.0027933329707810787] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.0 vs 64ms-3.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.016241089215961235 95% CI [-0.029818676134409645, -0.002590804564574099] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.5 vs 64ms-3.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 1.4137605222006044 95% CI [0.9377237146455127, 1.8923561662813007] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.5 vs 64ms-3.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.056463036855521676 95% CI [0.03681564378486984, 0.07603298168003918] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.5 vs 64ms-3.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F1 change -0.035358062563051074 95% CI [-0.049084134623182965, -0.021699389818873913] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-3.5 vs 64ms-3.5 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.03742728779905102 95% CI [-0.05318883203871705, -0.02157462034888863] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-4.0 vs 64ms-4.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | rmse change 0.673800407461675 95% CI [0.20927576258473862, 1.1406538084657862] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-4.0 vs 64ms-4.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | relative change 0.02751500891521108 95% CI [0.008403608478407012, 0.04711651087384208] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-4.0 vs 64ms-4.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F1 change -0.015305086659706313 95% CI [-0.029289555457571368, -0.0021038326349644312] | exploratory | phase12/short_pairs.csv |
| Paired short_pairs | 256ms-4.0 vs 64ms-4.0 | profile or donor bootstrap | see arms | short_pairs | 64 | 11/29/67 | — | — | — | — | F05 change -0.022813112011587644 95% CI [-0.03917494077638382, -0.006722834320752416] | exploratory | phase12/short_pairs.csv |
| Paired long_pairs | 256ms-0 vs 64ms-0 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change 1.5630196827067824 95% CI [0.9978498963121316, 2.0262905733469014] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-0 vs 64ms-0 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change 0.06573504515881493 95% CI [0.029601090072993747, 0.10812268960451163] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-0 vs 64ms-0 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change -0.010678676743196003 95% CI [-0.0270035650065367, 0.004780803474914065] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-0 vs 64ms-0 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change -0.012360240495798758 95% CI [-0.03141368637935875, 0.009378644597889951] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-32 vs 64ms-32 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change 2.1788710636937116 95% CI [1.1220291455605116, 3.343497246698813] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-32 vs 64ms-32 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change 0.07527537762604669 95% CI [0.026896658150400127, 0.12773925850721984] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-32 vs 64ms-32 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change -0.04417362424351068 95% CI [-0.0988945126573253, 0.0032851343559089363] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-32 vs 64ms-32 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change -0.05337939229890232 95% CI [-0.10224943673085424, -0.005639056125402164] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-64 vs 64ms-64 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -3.9404081311439434 95% CI [-4.743463626745074, -3.124192326212455] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-64 vs 64ms-64 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.49113428853224617 95% CI [-0.720854284206172, -0.30617228856778683] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-64 vs 64ms-64 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.11052040048554435 95% CI [0.07771582291540405, 0.1486435732440886] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-64 vs 64ms-64 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.11271980367226053 95% CI [0.0722925954351679, 0.16803454570106327] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-96 vs 64ms-96 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -4.09749722280751 95% CI [-6.160588675734188, -1.793849927273815] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-96 vs 64ms-96 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.4158392211305345 95% CI [-0.662042832279399, -0.1709222801755352] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-96 vs 64ms-96 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.18031703721242065 95% CI [0.0647537305398555, 0.27838211404225743] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-96 vs 64ms-96 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.1694423193656155 95% CI [0.06988044239553227, 0.2545993415060204] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-128 vs 64ms-128 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -5.6420016555015735 95% CI [-6.757335553257657, -4.665515088312752] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-128 vs 64ms-128 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.7607488417904166 95% CI [-1.0117092836543433, -0.5617021787282699] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-128 vs 64ms-128 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.19144157854735078 95% CI [0.1578226470595261, 0.2235261718453937] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-128 vs 64ms-128 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.21832746119550794 95% CI [0.17647101570909465, 0.25283464645589837] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-160 vs 64ms-160 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -3.3814525487301186 95% CI [-4.989357893826499, -1.785482813879121] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-160 vs 64ms-160 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.4723605295290316 95% CI [-0.8866902822494854, -0.18720571187662138] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-160 vs 64ms-160 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.3607990401996911 95% CI [0.2569657076117443, 0.46524655171784346] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-160 vs 64ms-160 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.3060930654869678 95% CI [0.2091876855060142, 0.40656284428980183] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-192 vs 64ms-192 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -6.906852208041421 95% CI [-8.623734214612293, -5.223887525671618] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-192 vs 64ms-192 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.5606923976000165 95% CI [-0.7803325434357438, -0.3550529618980196] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-192 vs 64ms-192 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.42124134598749363 95% CI [0.3558053382496356, 0.49207507620292773] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-192 vs 64ms-192 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.4461100857867785 95% CI [0.3541766906200277, 0.5468289592784721] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-224 vs 64ms-224 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -4.364550498973539 95% CI [-5.5751807009816385, -3.2663817044449868] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-224 vs 64ms-224 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.3378633368118804 95% CI [-0.5461835803362015, -0.13832128951870015] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-224 vs 64ms-224 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.5755720925050535 95% CI [0.4804452619461278, 0.665394990022873] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-224 vs 64ms-224 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.4409596740937523 95% CI [0.3159000550453028, 0.5714413488539186] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-256 vs 64ms-256 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -10.099139929964007 95% CI [-10.881618113347068, -9.252102210556673] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-256 vs 64ms-256 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.5721193179729744 95% CI [-0.7167073768727333, -0.4477444100151997] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-256 vs 64ms-256 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.5582002114320004 95% CI [0.5297378024565345, 0.5930488585680996] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-256 vs 64ms-256 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.5902524709140007 95% CI [0.5407563042320314, 0.6415671443297389] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-288 vs 64ms-288 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -6.060108897481172 95% CI [-6.708528026531705, -5.357606516179347] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-288 vs 64ms-288 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.46011161516643717 95% CI [-0.5433905424397765, -0.3633401422443606] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-288 vs 64ms-288 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.6781588470711848 95% CI [0.6152751440365174, 0.7469896855964304] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-288 vs 64ms-288 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.5881139893315218 95% CI [0.5353702183113147, 0.6473279200147262] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-320 vs 64ms-320 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -10.265058009669085 95% CI [-10.980631680903052, -9.493628517401088] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-320 vs 64ms-320 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.47767851720919685 95% CI [-0.5531355494980583, -0.40831900512750996] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-320 vs 64ms-320 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.6660612722520249 95% CI [0.6241290670703287, 0.7104024205294518] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-320 vs 64ms-320 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.6355450766713858 95% CI [0.5776177425446752, 0.6974044978913827] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-352 vs 64ms-352 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -5.547880584513996 95% CI [-6.64834343514936, -4.513654893412891] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-352 vs 64ms-352 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.3684583407073154 95% CI [-0.445357649900596, -0.2966362809087171] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-352 vs 64ms-352 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.573461979131095 95% CI [0.4654207303337738, 0.6711283034547827] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-352 vs 64ms-352 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.4662303568299692 95% CI [0.36018512618513965, 0.5743833090765427] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-384 vs 64ms-384 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -11.258891125255866 95% CI [-12.054375683283043, -10.436086384032256] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-384 vs 64ms-384 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.4048412784052072 95% CI [-0.45573446652199, -0.3518866313289214] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-384 vs 64ms-384 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.691900089292647 95% CI [0.6256584397669908, 0.7538263488642067] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-384 vs 64ms-384 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.6815256425188291 95% CI [0.5985604844712182, 0.7560519748142863] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-416 vs 64ms-416 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -8.67257603547456 95% CI [-9.840353109158853, -7.450677815915659] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-416 vs 64ms-416 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.6508603315034206 95% CI [-0.882828591241885, -0.49134077703906814] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-416 vs 64ms-416 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.4241056244837728 95% CI [0.34828756552361334, 0.4976258096162744] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-416 vs 64ms-416 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.3567086677907127 95% CI [0.2747138757158247, 0.4262757306316058] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-448 vs 64ms-448 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -12.818714827621042 95% CI [-13.537717257456093, -11.97780360734767] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-448 vs 64ms-448 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.5037868478655396 95% CI [-0.6272198718902338, -0.3897563267394383] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-448 vs 64ms-448 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.7070367061976107 95% CI [0.6508458726291245, 0.7703736879802556] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-448 vs 64ms-448 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.6565672286232892 95% CI [0.5868501982171854, 0.7339704522359891] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-480 vs 64ms-480 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | rmse change -12.109105410373804 95% CI [-13.769935274645329, -10.618868796793315] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-480 vs 64ms-480 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | relative change -0.692214375780597 95% CI [-0.8750476977493379, -0.5173920848857186] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-480 vs 64ms-480 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F1 change 0.44480249975273545 95% CI [0.35884575952652725, 0.514774026657949] | exploratory | phase12/long_pairs.csv |
| Paired long_pairs | 256ms-480 vs 64ms-480 | profile or donor bootstrap | see arms | long_pairs | 8 | 11/29/67 | — | — | — | — | F05 change 0.3892558579305567 95% CI [0.3196766075585242, 0.4453733788215328] | exploratory | phase12/long_pairs.csv |
| P5 CPU | C40 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.0 mean ms 499.9138313750488 | exploratory | phase5/results/timing.csv |
| P5 CPU | C16 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 2.138452655035149 mean ms 233.77362608331018 | exploratory | phase5/results/timing.csv |
| P5 CPU | C20 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.777576005657628 mean ms 281.2334492499531 | exploratory | phase5/results/timing.csv |
| P5 CPU | C20cell | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.7210076004559434 mean ms 290.4774105835486 | exploratory | phase5/results/timing.csv |
| P5 CPU | C20long | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.7422382712644429 mean ms 286.9376936670278 | exploratory | phase5/results/timing.csv |
| P5 CPU | C25 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.49801068359401 mean ms 333.7184686664993 | exploratory | phase5/results/timing.csv |
| P5 CPU | C30 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.2825621671057672 mean ms 389.7774659166468 | exploratory | phase5/results/timing.csv |
| P5 CPU | C32 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.2114298880685075 mean ms 412.6642707916896 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 18.14604169786484 mean ms 27.54947000005359 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 9.189596711687345 mean ms 54.39997499991023 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 14.76476887733268 mean ms 33.85856124998554 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20one | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 15.1811519680395 mean ms 32.92990100010229 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20patch | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 8.938286671116876 mean ms 55.929491833201915 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20shift | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 14.715325264524711 mean ms 33.972326291708065 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20shiftShort | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 15.013232019237813 mean ms 33.29821525001838 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20small | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 15.388984181183224 mean ms 32.48517416674682 | exploratory | phase5/results/timing.csv |
| P5 CPU | F10 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 30.953974934459026 mean ms 16.150230541749504 | exploratory | phase5/results/timing.csv |
| P5 CPU | F10linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 30.766160208779564 mean ms 16.248821041775347 | exploratory | phase5/results/timing.csv |
| P5 CPU | F10net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 22.56358625142494 mean ms 22.155779041706108 | exploratory | phase5/results/timing.csv |
| P5 CPU | F20 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 17.2396994448751 mean ms 28.99782754180554 | exploratory | phase5/results/timing.csv |
| P5 CPU | F20linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 17.176114210082414 mean ms 29.105176250027398 | exploratory | phase5/results/timing.csv |
| P5 CPU | F20net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 14.078999414041332 mean ms 35.507767041773754 | exploratory | phase5/results/timing.csv |
| P5 CPU | Fvar | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 12.153675039428435 mean ms 41.13272979187362 | exploratory | phase5/results/timing.csv |
| P5 CPU | Fvarlinear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 12.129977259998931 mean ms 41.21308891679595 | exploratory | phase5/results/timing.csv |
| P5 CPU | Fvarnet | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 10.559899505951227 mean ms 47.34077545845139 | exploratory | phase5/results/timing.csv |
| P5 CPU | P2event | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 193.09501868219203 mean ms 2.588952500104824 | exploratory | phase5/results/timing.csv |
| P5 CPU | P2hybrid | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 185.983396850101 mean ms 2.6879487085504175 | exploratory | phase5/results/timing.csv |
| P5 CPU | P2nom | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 252.7834666658595 mean ms 1.977636583471091 | exploratory | phase5/results/timing.csv |
| P5 CPU | P3 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.7669584427218898 mean ms 282.92336666671264 | exploratory | phase5/results/timing.csv |
| P5 CPU | P4 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.7274183686506654 mean ms 289.3993953332483 | exploratory | phase5/results/timing.csv |
| P5 CPU | P4fast | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 2.1158654496889886 mean ms 236.2691972916006 | exploratory | phase5/results/timing.csv |
| P5 CPU | gainloss | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 15.400693299250868 mean ms 32.46047575009925 | exploratory | phase5/results/timing.csv |
| P5 CPU | grid | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.771870493402899 mean ms 282.139035124942 | exploratory | phase5/results/timing.csv |
| P5 CPU | linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.775923228977061 mean ms 281.495181333374 | exploratory | phase5/results/timing.csv |
| P5 CPU | loose4 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 13.471374444684455 mean ms 37.10934125005375 | exploratory | phase5/results/timing.csv |
| P5 CPU | loose4linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 13.39700560399761 mean ms 37.3153409166207 | exploratory | phase5/results/timing.csv |
| P5 CPU | loose4net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 11.467799668249299 mean ms 43.59282912476677 | exploratory | phase5/results/timing.csv |
| P5 CPU | mid8 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 11.892467776761308 mean ms 42.036172875062526 | exploratory | phase5/results/timing.csv |
| P5 CPU | mid8linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 11.863428775184994 mean ms 42.139067958222164 | exploratory | phase5/results/timing.csv |
| P5 CPU | mid8net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 10.208144987049062 mean ms 48.972054375137 | exploratory | phase5/results/timing.csv |
| P5 CPU | p34 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 9.828020883163438 mean ms 50.866175124989844 | exploratory | phase5/results/timing.csv |
| P5 CPU | p54 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 10.929928105928969 mean ms 45.738071333137974 | exploratory | phase5/results/timing.csv |
| P5 CPU | p54linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 10.902152158759947 mean ms 45.854600458255845 | exploratory | phase5/results/timing.csv |
| P5 CPU | p54net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 9.464776896906233 mean ms 52.81834287488133 | exploratory | phase5/results/timing.csv |
| P5 CPU | p57 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 15.295226343282676 mean ms 32.68430424990735 | exploratory | phase5/results/timing.csv |
| P5 CPU | p57linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 15.23734520733771 mean ms 32.808460041602906 | exploratory | phase5/results/timing.csv |
| P5 CPU | p57net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 12.811732605953265 mean ms 39.020001958419925 | exploratory | phase5/results/timing.csv |
| P5 CPU | paired | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 15.503018728028811 mean ms 32.24622508332686 | exploratory | phase5/results/timing.csv |
| P5 CPU | patch | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.7707534033785743 mean ms 282.3170241667867 | exploratory | phase5/results/timing.csv |
| P5 CPU | patch32 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 1.2073762352386357 mean ms 414.049752500091 | exploratory | phase5/results/timing.csv |
| P5 CPU | rapid4 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 16.638933409184023 mean ms 30.044824333458564 | exploratory | phase5/results/timing.csv |
| P5 CPU | rapid4linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 16.587471139431322 mean ms 30.1380377498693 | exploratory | phase5/results/timing.csv |
| P5 CPU | rapid4net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 13.85309695825394 mean ms 36.08679220837985 | exploratory | phase5/results/timing.csv |
| P5 CPU | reference | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 9.066854843941357 mean ms 55.136410583334815 | exploratory | phase5/results/timing.csv |
| P5 CPU | tight8 | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 10.75145969881482 mean ms 46.497298541718614 | exploratory | phase5/results/timing.csv |
| P5 CPU | tight8linear | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 10.731869014728849 mean ms 46.58217787497657 | exploratory | phase5/results/timing.csv |
| P5 CPU | tight8net | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 9.317979674838881 mean ms 53.650453083188644 | exploratory | phase5/results/timing.csv |
| P5 CPU | direct | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 2.5105830517724317 mean ms 199.12260262496298 | exploratory | phase5/results/timing.csv |
| P5 CPU | exact | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 2.8743626861763807 mean ms 173.92162575004022 | exploratory | phase5/results/timing.csv |
| P5 CPU | D20original | paired CPU benchmark | see source | stock C40 comparator | 24 timing cases | see source | — | — | — | — | stock speed 9.233267022578334 mean ms 54.14268104156387 | exploratory | phase5/results/timing.csv |
| P7 Allen | GLM | historical donor split | see source | L2/3 test | 8 donors | see source | 5.85389 | 1.19661 | 0.01981 | 0.01340 |  | exploratory | phase7/fitted-ci.csv |
| P7 Allen | LIF | historical donor split | see source | L2/3 test | 8 donors | see source | 13.42127 | 2.26975 | 0.02411 | 0.01182 |  | exploratory | phase7/fitted-ci.csv |
| P7 Allen | scratch | historical donor split | see source | L2/3 test | 8 donors | see source | 4.50194 | 0.71733 | 0.00000 | 0.00000 |  | exploratory | phase7/fitted-ci.csv |
| P7 Allen | tune | historical donor split | see source | L2/3 test | 8 donors | see source | 4.60428 | 0.84144 | 0.00000 | 0.00000 |  | exploratory | phase7/fitted-ci.csv |
| P10 recipe | warm | L5 cosine | 7200 | long9 | 128 profiles | 11 | 3.45019 | 0.18294 | 0.98291 | 0.97829 |  | exploratory | phase10/cold-comparison.csv |
| P10 recipe | cold | L5 cosine | 7200 | long9 | 128 profiles | 11 | 3.58442 | 0.19337 | 0.97636 | 0.96523 |  | exploratory | phase10/cold-comparison.csv |
| P9 sampling | human5 | crossing count | none | 2000 Hz | see group | fixed | — | — | — | — | 124 sampled / 124 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | human5 | crossing count | none | 8000 Hz | see group | fixed | — | — | — | — | 124 sampled / 124 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | human23 | crossing count | none | 2000 Hz | see group | fixed | — | — | — | — | 78 sampled / 78 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | human23 | crossing count | none | 8000 Hz | see group | fixed | — | — | — | — | 78 sampled / 78 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | mouse5 | crossing count | none | 2000 Hz | see group | fixed | — | — | — | — | 89 sampled / 89 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | mouse5 | crossing count | none | 8000 Hz | see group | fixed | — | — | — | — | 89 sampled / 89 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | mouse23 | crossing count | none | 2000 Hz | see group | fixed | — | — | — | — | 115 sampled / 115 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | mouse23 | crossing count | none | 8000 Hz | see group | fixed | — | — | — | — | 115 sampled / 115 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | mouse5a | crossing count | none | 2000 Hz | see group | fixed | — | — | — | — | 182 sampled / 430 native | exploratory | phase9/grid_summary.csv |
| P9 sampling | mouse5a | crossing count | none | 8000 Hz | see group | fixed | — | — | — | — | 424 sampled / 430 native | exploratory | phase9/grid_summary.csv |
| P11 timing | GRU60 | batch and solver dt 1 0.025 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 49.45399 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 1 0.05 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 24.08374 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 4 0.025 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 142.34319 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 4 0.05 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 69.32010 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 16 0.025 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 333.24906 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 16 0.05 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 162.28988 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 64 0.025 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 425.41888 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 64 0.05 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 207.17592 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 128 0.025 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 418.35543 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 128 0.05 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 203.73607 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 256 0.025 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 437.94310 | exploratory | phase11/cost.csv |
| P11 timing | GRU60 | batch and solver dt 256 0.05 | 7200 | grid pilot | 16 profiles | 11/29/67 | — | — | — | — | mean speed ratio 213.27512 | exploratory | phase11/cost.csv |
