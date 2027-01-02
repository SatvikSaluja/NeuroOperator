# Independent checks outstanding

## Human review

Give a new reviewer only [the blind kit](blind.zip) first. Ask them to record assumptions, derivations, counterexamples, independently written checks and prior work on the [form](FORM.md) before reading the results. Record review date and conflicts, preserve their verdict, and append responses separately. No external reviewer has supplied this assessment.

## External biology

Current data are historical. The 121 reserved UHN assets lack a verified independent donor count and release. Szeged retains an unresolved unit conversion. Both remain withheld. A cohort needs authorized access and a provenance map connecting subjects, specimens, sessions and previous exports. Verify units, offsets, recording clock, filters, layer, morphology and acquisition order before outcomes. Establish independent subject count and power for the locked endpoint. Preserve the pre-access selection rule, frozen checkpoints and donor-level paired analysis. Report all exclusions. A reconstruction endpoint cannot substitute for forecasting.

[Eligibility and study-specific thresholds](https://satviksaluja.github.io/NeuroOperator/guide.html#ch10)

## Execution record · 2 January 2027

[Blind reviewer download](blind.zip) contains the independent questions, random inputs generator, blank form and checksums. A reviewer should report previous access to solutions or scores. Someone who has read the study can provide an informed review. Only someone who has avoided the answers can provide a blinded assessment. The computational checks below are internal.

* Run `python validation/review/checks.py` after the blind assessment. This checks 29,523 partial paths of lengths 1–9 against exhaustive binary completions. The unrestricted minimum counts forced rises between consecutive pins. Each interior gap of width d with endpoint signs a,b permits at most floor((d+b−a)/2) rises by alternating signs. Free boundaries allow a low start and high end. Every intermediate total occurs because flipping one free tick changes the count by at most one. Dwell and amplitude constraints need additional arguments. Four exact arithmetic examples cover extremal paths, refinement, copied evidence and projection.
* Run `python validation/review/planning.py` for the [historical screening record](../results/external_screen.csv) and [recruitment scenarios](../results/planning.csv). Three of four mandatory upper limits are above zero. Published mouse visual cortex candidates [000020](https://dandiarchive.org/dandiset/000020) and [001455](https://dandiarchive.org/dandiset/001455) share Allen provenance. The latter targets excitatory projection cells. Neither establishes an independent collecting lab for the proposed L5 aspiny study.
* Run `python validation/review/endpoint.py` for a synthetic dry run of the proposed reconstruction analysis. It checks roster completeness, averages within cells then donors, bootstraps 50 donors 100,000 times, and tests both the interval and 2.5% margin. It rejects missing, duplicated or nonfinite inputs. It cannot authenticate provenance or authorize dataset use.

The earlier planning figure estimates detection of a difference alone. This follow-up approximates the two-part decision using normal independent paired differences, a fixed baseline 0.17807 mV, historical paired SD 0.00287243 mV and a t interval. The proposed endpoint uses a percentile bootstrap. The planning approximation does not estimate the exact bootstrap probability. At a true effect equal to the practical threshold, about half of sample means clear the margin. If exclusions are independent with probability 20%, reaching 50 eligible animals out of 63 has probability 62.26%. Under independence of recruitment and outcomes with twice the historical SD, reaching 50 and passing both conditions has approximate probability 31.13% at a hypothetical 2.5% gain. The historical point estimate actually favors the point network. These planning assumptions supply no external results or change to the frozen protocol.
