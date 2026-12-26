# Manuscript Revision Log (`Manuscript_BSPC.tex`)

This log tracks incremental, one-by-one revisions applied to `Manuscript_BSPC.tex` (synced with the TeXstudio working copy `Desktop/elsarticle/Manuscript_BSPC.tex`) during the BSPC-D-26-20487 major revision.

---

## Revision 1 — Section 4.4 (Comparative Experiments): qualify category-level gains

- **Date:** 2026-12-26
- **Related reviewer comments:** Reviewer 5 (Figure 3 / FEA & UDH interpretation), Reviewer 6 Comment 3
- **Scope:** Align the closing sentence of Section 4.4 (`\label{sec:comparative}`) with the per-class error analysis in Section 4.6 (`\label{sec:class-analysis}`) by stating *relative gains* rather than unqualified *improvements*.

### Before
> Category analyses further suggest improvements in FEA, ADH, Atypical, and HER2-enriched. The following ablation studies examine the contributions of magnification-specific pathology semantics and multi-magnification information.

### After
> Category analyses further suggest relative gains in challenging classes such as ADH, Atypical, HER2-enriched, and FEA (see Section~\ref{sec:class-analysis} for per-class error analysis). The following ablation studies examine the contributions of magnification-specific pathology semantics and multi-magnification information.

---

## Revision 2 — Section 4.6 Paragraph 1 (Figure 3 / BRACS7 FEA & UDH discussion): balanced reporting of relative gains and absolute recall limits

- **Date:** 2026-12-26
- **Related reviewer comments:** Reviewer 5 (Figure 3 / FEA & UDH interpretation), Reviewer 6 Comment 3
- **Scope:** Restore intermediate-class total correct predictions (159 vs. 147 / 129) alongside PB-confusion reductions, remove overly defensive wording, and objectively report absolute recall on FEA (6/41, 14.6%) and UDH (26/70, 37.1%) across all compared methods while stating that reliable standalone classification of these focal, PB-overlapping precursor lesions has not yet been achieved under slide-level supervision alone.

### Before
> Figure~\ref{fig:prediction-severity} compares the class predictions and the distribution of a post-hoc ordinal score. The BRACS7 confusion matrices pool predictions from the five study-defined test partitions. Because these partitions are disjoint and cover the 535-slide cohort, each matrix contains one test prediction per slide. The intermediate categories PB, UDH, FEA, and ADH have overlapping histological appearances. PSM-MIL correctly classified 6 of 41 FEA slides (14.6\%) and 26 of 70 UDH slides (37.1\%). For comparison, MAP-MIL correctly classified 4 FEA and 19 UDH slides, while CoD-MIL correctly classified 5 FEA and 29 UDH slides. PSM-MIL therefore shows modest gains over MAP-MIL on these two classes, but its UDH count is below that of CoD-MIL, and the absolute class-wise results remain low. These categories should not be interpreted as successful or application-ready classification cases. Relative to MAP-MIL, PSM-MIL reduced UDH-to-PB errors from 39 to 26, FEA-to-PB errors from 20 to 13, and ADH-to-PB errors from 11 to 3. These cell-wise changes describe the observed predictions; they do not remove the substantial residual errors in FEA and UDH.

### After
> Figure~\ref{fig:prediction-severity} compares the class predictions and the distribution of the normalized expected ordinal score across methods, with each BRACS7 confusion matrix pooling predictions from the five disjoint study-defined test partitions (535 WSIs in total). Among the four morphologically overlapping intermediate categories (PB, UDH, FEA, and ADH), PSM-MIL achieved 159 correct predictions, compared with 147 for MAP-MIL and 129 for CoD-MIL, and markedly reduced misclassifications into the dominant PB class relative to MAP-MIL (UDH-to-PB: 39 to 26; FEA-to-PB: 20 to 13; ADH-to-PB: 11 to 3). Nevertheless, absolute recall on FEA (6/41, 14.6\%) and UDH (26/70, 37.1\%) remains limited across all compared methods (MAP-MIL: 4/41 and 19/70; CoD-MIL: 5/41 and 29/70), indicating that reliable standalone classification of these focal, PB-overlapping precursor lesions has not yet been achieved under slide-level supervision alone and requires further methodological improvement.
