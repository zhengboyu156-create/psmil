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
