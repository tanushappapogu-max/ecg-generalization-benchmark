# IEEE BIBM 2026 paper

**A Directional Benchmark for Cross-Dataset Generalization in 12-Lead ECG
Classification: Label Harmonization and Descriptive Shift Indicators**

Siddharth Vishwanath, Tanush Appapogu, Sydney Ma, Leslie Chung, and Kiran Nijjer.
IEEE BIBM 2026, pages 10545–10552; paper S51224.

## Final publication

[Read the proceedings PDF](bibm2026-paper.pdf) ·
[Official conference copy](https://www3.cs.stonybrook.edu/~bibm2026/documents/Workshops/ws49/papers/S51224.pdf)

The bundled eight-page PDF is the conference proceedings version. Its
SHA-256 is `c3bad1ba70d71c96038a48e55df629ebf7e2965b535e126475adb5c8a3d2d059`.
Anonymous drafts, earlier venue versions, and replacement workflow drawings are
outside this publication package.

## Original figures

These PDFs preserve the vector artwork extracted directly from the bundled
proceedings paper. The crops exclude captions and surrounding article text.

| Figure | Original artwork | Paper page | Crop rectangle in PDF points (x, y, width, height) |
| --- | --- | --- | --- |
| 1 | [Methods pipeline](figures/fig1_methods_pipeline.pdf) | 4 | 60, 450, 492, 292 |
| 2 | [Four-model transfer matrices](figures/fig2_four_model_heatmaps.pdf) | 5 | 148, 488, 320, 246 |
| 3 | [Generalization summary](figures/fig3_generalization_summary.pdf) | 5 | 312, 194, 253, 91 |
| 4 | [Endpoint sensitivity](figures/fig4_endpoint_sensitivity.pdf) | 6 | 312, 642, 253, 99 |

Coordinates use the PDF bottom-left origin. The README preview of Figure 1 is
a 300 dpi rasterization of its vector crop.

## Reproduce the numerical plots

```bash
python scripts/summarize_results.py
python scripts/reproduce_figures.py --png
```

These read the complete four-model saved tables and write to
`output/bibm2026/`. Replotted figures have a separate layout and are explicitly
reproductions; they never overwrite the original artwork above. Figure 1 is
copied from the original rather than redrawn.

## Research poster

[Poster PDF](../docs/assets/ecg-research-poster.pdf) ·
[Preview](../docs/assets/ecg-research-poster.png)

The poster retains the earlier working title *Decomposing Cross-Dataset
Generalization Gaps in 12-Lead ECG Classification* and its existing author
credits. Use the final paper for publication details and citation.
The poster's branding was edited for this repository; the proceedings PDF is
unchanged. One existing reporting difference is retained rather than silently
rewritten: the poster gives the shift-group ANOVA p-value as 0.87, while the
proceedings text on page 5 gives 0.14. Both describe a nonsignificant result.
The published Figure 3 also plots ECG-FM alongside the other models, whereas
its caption specifies the three from-scratch models as the direct comparison.
Use the final paper and saved numerical tables to interpret these distinctions;
the cleanup does not change experimental results.

The publication and third-party artwork retain their original rights; the
repository's MIT code license does not relicense them.
