# CPTAC-BRCA external download audit

## Current state

Image data, patient-level metadata, private manifests, temporary fragments, and diagnostic outputs remain under `E:\cptac`. Git contains only this aggregate audit and the transport benchmark.

The PathDB inventory contains 654 records across seven non-empty pages and one terminal empty page. The TCIA collection page lists 642 original SVS files. The 12-record difference remains unresolved. The four-class candidate counts are Basal-like 123, HER2-enriched 39, Luminal A 176, and Luminal B 44 across 115 matched subjects. These counts agree with the published WSI cohort. Thirteen Normal-like slides were excluded. Another 259 records remain unmatched to the available clinical table. The primary Krug et al. Table S1A cross-check is still pending.

An exact crosswalk from the PathDB image identifier to IDC `ContainerIdentifier`, with a `PatientID` cross-check, matched 382 labelled candidates to IDC series metadata. This count describes the candidate set and does not resolve the separate 654-versus-642 inventory discrepancy.

## Transport and preflight results

The detailed local-network measurements and limitations are in [transport_benchmark.md](transport_benchmark.md).

IDC AWS and GCS listed the same objects and sizes for a matched series. Two 16 MiB HTTP Range requests succeeded from GCS in 2.42 and 2.94 seconds. AWS took about 78 seconds and 86.28 seconds for the same range. Two PathDB Range tests timed out at 90 seconds after receiving 89,454 and 40,350 bytes. The Aspera CLI public-package browse returned exit code 6, which the installed CLI documents as a network or TLS failure. No Aspera transfer succeeded and no system network setting was changed.

Two complete IDC DICOM series were downloaded to the local preflight area. The first had seven files totaling 260,836,486 bytes. Its DICOM headers were consistent, but OpenSlide 4.0.1 rejected the VOLUME images because they use `YBR_FULL_422` with JPEG2000 transfer syntax `.91`. The series is retained as a documented failed reader preflight.

The second series had six files totaling 47,538,554 bytes. All listed bytes were received and the six DICOM instances belonged to one series. OpenSlide 4.0.1 opened the VOLUME pyramid and reported 20× objective power and 0.4942 µm/pixel. A small 256×256 RGB read-and-resample check succeeded at 20×, 10×, and 5× physical scales. This validated the WSI reader and patch-scale path before the separate CONCH extraction run below.

## Follow-up CONCH feature preflight

The established CODMIL-DYNREFER multi-resolution extraction script was subsequently run on the second IDC DICOM VOLUME sample with the local CONCH checkpoint. The full 5×/10×/20× pipeline completed, producing finite 512-dimensional features for 51, 162, and 599 patches, respectively, plus the cross-scale maps. The verified local output and detailed run log remain under `E:\cptac\conch_preflight_codmil` and are not included in Git.

This confirms that the selected DICOM sample works with the previous CONCH feature-extraction pipeline. It does not resolve the first sample's JPEG2000 reader failure or establish compatibility for all candidate series. No batch feature extraction or batch download was started.

No batch download, model inference, or training was started. CONCH extraction was run only for the single IDC DICOM VOLUME sample described above. The original TCIA SVS preflight remains incomplete because the Aspera transfer path failed. The DICOM preflight used the official IDC representation and should be described as such.

## Local-only data and reproduction

The local inventory and manifest contain patient identifiers and direct image URLs. They must not be committed. The PathDB downloader accepts the private manifest and resumes incomplete `.part` files using HTTP Range requests:

```powershell
python .\download_pathdb_svs.py --manifest E:\cptac\cptac_brca_manifest.csv --output E:\cptac\svs
```

The default performs a one-file preflight. Use `--all` only after a full file passes size and reader checks. Do not upload the manifests, URLs, DICOM/SVS data, patches, or patient-level identifiers.

## Sources

- [TCIA CPTAC-BRCA collection](https://www.cancerimagingarchive.net/collection/cptac-brca/)
- [TCIA PathDB API tutorial](https://github.com/kirbyju/TCIA_Notebooks/blob/main/TCIA_PathDB_Queries.ipynb)
- [IDC s5cmd download documentation](https://learn.canceridc.dev/data/downloading-data/downloading-data-with-s5cmd)
- [IDC cohort manifests](https://learn.canceridc.dev/portal/cohort-manifests)
- [OpenSlide DICOM support](https://openslide.org/formats/dicom/)
- [IDC CPTAC-BRCA collection metadata](https://portal.imaging.datacommons.cancer.gov/collections/cptac_brca/)
- [Tafavvoghi et al. (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11667687/)
