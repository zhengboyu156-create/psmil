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

---

## Revision 3 — Section 4.6 Paragraph 2 (Ordinal score rationale and concise qualification)

- **Date:** 2026-12-26
- **Related reviewer comments:** Reviewer 3 (Figure 3 severity score methodology), Reviewer 6 Comment 7 (clinical/pathological justification of ordinal ordering), Reviewer 5
- **Scope:** Clarify the pathological progression basis of the BRACS7 rank ordering (normal/benign → atypical precursor → DCIS/invasive carcinoma), retain the normalized expected ordinal score formula and Spearman rationale, and condense redundant disclaimers into one concise closing qualification.

### Before
> For the score analysis, we assigned the BRACS7 classes the prespecified ordinal ranks $r_c\in\{0,1,\ldots,6\}$ in the order N, PB, UDH, FEA, ADH, DCIS, and IC. Let $p_{ic}$ be the fused Softmax probability assigned by the classifier to class $c$ for slide $i$. We calculated the normalized expected ordinal score as
> $$s_i=\frac{1}{6}\sum_{c=1}^{7}r_c p_{ic},\qquad s_i\in[0,1].$$
> This probability-weighted rank summarizes whether a slide's predicted probability mass is concentrated toward lower- or higher-ranked categories. We examined its Spearman rank correlation with the ground-truth histological category rank because this nonparametric statistic assesses monotonic rank association without treating the differences between adjacent categories as calibrated clinical intervals. Because the score is derived from the same classifier probabilities, this correlation is an internal descriptive consistency check against the selected category order, not an independent severity endpoint. Under this descriptive score, the PSM-MIL medians for PB, UDH, FEA, and ADH were approximately 0.17, 0.32, 0.43, and 0.57. MAP-MIL produced medians of approximately 0.36 for UDH and 0.39 for FEA. The slide-level Spearman correlations were 0.87 for PSM-MIL, 0.85 for MAP-MIL, and 0.84 for CoD-MIL. These values are descriptive; no inferential test of the between-method correlation differences was performed. The score is an ordinal summary derived from classifier probabilities, not an independently annotated or clinically validated measure of lesion severity. It therefore supports only a descriptive analysis of alignment with the selected class order, and does not establish clinical utility or reliable severity assessment.

### After
> To assess whether the predicted probability distributions reflect the histological progression spectrum of breast lesions in BRACS7, we assigned ordinal ranks $r_c\in\{0,1,\ldots,6\}$ from normal and benign tissue (N, PB, UDH) through atypical precursor lesions (FEA, ADH) to carcinoma in situ and invasive carcinoma (DCIS, IC). Given the fused Softmax probability $p_{ic}$ for class $c$ on slide $i$, the normalized expected ordinal score is defined as
> $$s_i=\frac{1}{6}\sum_{c=1}^{7}r_c p_{ic},\qquad s_i\in[0,1].$$
> We evaluated its Spearman rank correlation with the ground-truth histological category rank because this nonparametric metric captures monotonic association without assuming equal intervals between adjacent categories. Under this score, the medians for PB, UDH, FEA, and ADH under PSM-MIL were approximately 0.17, 0.32, 0.43, and 0.57, showing clearer monotonic separation than MAP-MIL, whose medians for UDH (0.36) and FEA (0.39) remained close. Across all 535 slides, the Spearman rank correlation reached $\rho=0.87$ for PSM-MIL, compared with $0.85$ for MAP-MIL and $0.84$ for CoD-MIL. Since $s_i$ is computed from the predicted class probabilities, this correlation reflects the ordinal consistency of model outputs with the histological spectrum rather than an independently graded clinical severity score.

---

## Revision 4 — Section 5 (Conclusions): concise two-sentence alignment on FEA/UDH and ordinal score

- **Date:** 2026-12-26
- **Related reviewer comments:** Reviewer 5 (Figure 3 / FEA & UDH interpretation), Reviewer 3, Reviewer 6 Comment 7
- **Scope:** Align the Conclusions statement concisely with the revised Section 4.6 without defensive phrasing or parenthetical clutter.

### Before
> Experiments on BRACS7, BRACS3, BRCA4, and TCGA-Lung demonstrate competitive overall performance across different visual encoders. However, BRACS7 FEA and UDH recognition remains limited, and the normalized expected ordinal score is a descriptive analysis rather than a clinically validated severity measure.

### After
> Experiments on BRACS7, BRACS3, BRCA4, and TCGA-Lung demonstrate competitive overall performance across different visual encoders. Standalone recognition of focal precursor lesions such as FEA and UDH in BRACS7 remains limited under slide-level supervision, and the ordinal score reflects histological rank consistency rather than independent severity grading.
