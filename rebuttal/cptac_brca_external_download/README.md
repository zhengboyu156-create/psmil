# CPTAC-BRCA external download audit

## Current state

All local data and temporary files remain under `E:\cptac`. No model training, inference, or DICOM download was started.

The official PathDB API returned 654 image records across seven populated pages and one empty terminal page. Each record had a unique slide ID, image ID, and direct HTTPS URL ending in `.svs`. The current TCIA landing page lists 642 SVS, while a 2025 study reports 653 CPTAC-BRCA WSIs, including 382 subtype-labelled and 271 excluded WSIs. The PathDB inventory is therefore 12 above the landing-page count and one above the study count. Its four-class counts match the study exactly, but the remaining one-record discrepancy is unresolved.

The local PAM50 crosswalk yielded 382 four-class slide candidates: Basal-like 123, HER2-enriched 39, Luminal A 176, and Luminal B 44 across 115 matched subjects. These counts agree with the published CPTAC-BRCA WSI counts in [Tafavvoghi et al. (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11667687/). Thirteen Normal-like slides were excluded. Another 259 PathDB records across 79 subjects have no PAM50 match in the currently available clinical table and remain unresolved, one more than the 258 unlabeled slides implied by the 2025 study's table. Two PAM50-labelled target cases do not currently have a matched PathDB subject record. The primary Krug et al. Table S1A cross-check remains pending.

BRCA4 class indices were verified from the local `BRCA_Molecular_PAM50_4class.csv` used by the BRCA4/CONCH data split: LumA 0, LumB 1, Basal 2, HER2 3. The 517-row source file contains 234 LumA, 129 LumB, 98 Basal, and 56 HER2 slides.

## Download verification

The PathDB HTTPS endpoint returned HTTP 206 and advertised byte-range support for a selected SVS with a total size of 253,687,139 bytes. A partial transfer stopped at 167,311 bytes. A separate 1 MiB range request received 32,168 bytes and then timed out after 90 seconds. The partial file has a TIFF header but is not a complete or OpenSlide-validated SVS. No file is counted as successfully downloaded. Bulk download has not started because the single-file preflight did not pass.

The direct URL and the partial file are kept only in the local manifest and `E:\cptac\validation`. Do not upload either.

IDC metadata was checked as a backup only. IDC lists CPTAC-BRCA as collection `cptac_brca` with Slide Microscopy modality and 198 subjects. IDC harmonizes images to DICOM, so this route does not provide the original SVS representation. No IDC images were downloaded.

## Reproduction

The local inventory and manifest contain patient identifiers and direct image URLs and must not be committed. The downloader accepts that local manifest and resumes incomplete `.part` files using HTTP Range requests:

```powershell
python .\download_pathdb_svs.py --manifest E:\cptac\cptac_brca_manifest.csv --output E:\cptac\svs
```

The default performs a one-file preflight. Run `--all` only after the preflight file is complete, readable through OpenSlide, and consistent with its manifest. The script limits concurrency to three workers and writes only a sanitized status CSV in its output directory.

## Sources

- [TCIA CPTAC-BRCA collection](https://www.cancerimagingarchive.net/collection/cptac-brca/)
- [TCIA PathDB API tutorial](https://github.com/kirbyju/TCIA_Notebooks/blob/main/TCIA_PathDB_Queries.ipynb)
- [tcia_utils PathDB implementation](https://github.com/kirbyju/tcia_utils/blob/main/src/tcia_utils/pathdb.py)
- [cBioPortal CPTAC-BRCA clinical table](https://github.com/cBioPortal/datahub/tree/master/public/brca_cptac_2020)
- [IDC CPTAC-BRCA collection metadata](https://portal.imaging.datacommons.cancer.gov/collections/cptac_brca/)
