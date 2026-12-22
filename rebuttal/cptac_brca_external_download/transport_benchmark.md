# CPTAC-BRCA transport benchmark and one-series preflight

Date of local measurements 2026-12-22. All data and temporary files remain under `E:\cptac`.

## Scope and safeguards

The PathDB manifest already had 654 image records and 382 four-class candidates. Those indexes were reused. The selected slide was cross-matched to IDC through an exact PathDB image identifier to IDC `ContainerIdentifier` match and a `PatientID` check. No patient-level identifier, object URL, query token, WSI, patch, or model weight is included in this Git record.

The IDC AWS and GCS listings for the selected series each contained the same seven object names and byte sizes. Four 16 MiB Range fragments from the two stores had identical SHA-256 values. Measurements used one local computer and the configured network. HTTP Range tests were serial and limited to 90 seconds.

## HTTP Range measurements

| Channel | Run | HTTP | Bytes received | First byte (s) | Total (s) | Result |
|---|---:|---:|---:|---:|---:|---|
| PathDB HTTPS SVS | 1 | 206 | 89,454 | 1.248 | 90.008 | Timed out, incomplete range |
| PathDB HTTPS SVS | 2 | 206 | 40,350 | 2.846 | 90.001 | Timed out, incomplete range |
| IDC AWS S3 | 1 | 206 | 16,777,216 | Not captured | About 78 | Completed. Elapsed time is inferred from local file timestamps because the process output was not retained |
| IDC AWS S3 | 2 | 206 | 16,777,216 | 1.016 | 86.285 | Completed. Curl reported 194,439 bytes/s |
| IDC GCS | 1 | 206 | 16,777,216 | 1.321 | 2.936 | Completed. Curl reported 5,714,409 bytes/s |
| IDC GCS | 2 | 206 | 16,777,216 | 0.615 | 2.416 | Completed. Curl reported 6,944,096 bytes/s |

The two-run GCS median rate was about 6.04 MiB/s. The PathDB runs averaged about 721 bytes/s and did not complete the requested range. The AWS results averaged about 0.20 MiB/s, with the first run approximate. These rates describe this computer and network path, not cloud-provider capacity.

The installed Aspera CLI was 4.29.1. Browsing the official public package returned exit code 6, corresponding to a network or TLS failure in the CLI help. A separate HTTPS HEAD request to the TCIA Faspex website returned HTTP 302. The CLI did not obtain a package inventory or transfer any file. The root cause remains unconfirmed. No firewall, proxy, DNS, hosts, or TLS settings were changed, and no Aspera speed is reported.

## Complete IDC series downloads

| Preflight series | Files | Expected and received bytes | Transfer time | OpenSlide result |
|---|---:|---:|---:|---|
| Initial matched series | 7 | 260,836,486 | 28.8 s | Failed. VOLUME images use `YBR_FULL_422` with JPEG2000 transfer syntax `.91`, a combination OpenSlide 4.0.1 reports as unsupported |
| Format-compatible matched series | 6 | 47,538,554 | 12.51 s | Passed. One DICOM series opened with three VOLUME levels |

Both downloads were made with s5cmd 2.3.0 and the official GCS endpoint. Every downloaded file length matched the GCS object listing. The second series reported 20× objective power, 0.4942 µm/pixel, and level downsamples near 1×, 4×, and 8×. A small tissue-region test read a 256×256 RGB patch at 20×, 10×, and 5× physical scales. The 10× crop was downsampled from a 512×512 level-0 read. No CONCH embedding was computed during this original reader-only check. One series failed its reader preflight and a second format-compatible series was therefore used to complete the multi-scale read check. Neither sample was selected by model performance.

## Follow-up run with the established CONCH extractor

After the reader preflight, the previous CODMIL-DYNREFER `extract_features_multi_resolution.py` pipeline was run against the second DICOM VOLUME sample. It used `conch_v1`, the explicitly selected local CONCH checkpoint, 5×/10×/20× target resolutions, 256-pixel physical patch windows, 224-pixel encoder inputs, cascade maps, and CUDA FP16 inference. The exact local checkpoint remains under D drive and was not uploaded. Its SHA-256 was `40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c`.

The script exited successfully and reported 26.7 seconds for the slide. It saved finite 512-dimensional feature matrices with 51 rows at 5×, 162 at 10×, and 599 at 20×. The matching HDF5 feature and coordinate arrays had consistent row counts. Four directional cross-scale mapping tensors and the map metadata were also produced. There were no error or traceback lines in the run log. The local outputs and full log remain in `E:\cptac\conch_preflight_codmil` and were not uploaded.

This is a successful end-to-end CONCH extraction check for one IDC DICOM VOLUME. The first sample's transfer syntax failure remains unresolved, and one passing sample cannot establish compatibility for the full cohort. No batch feature extraction or batch WSI download was started. Original TCIA SVS feature extraction also remains untested.

## Cohort estimate and limits

The local 382-candidate manifest crosswalk matched 382 IDC series by image/container identifier and patient cross-check. IDC `series_size_MB` metadata sums to about 69.94 GB decimal, or 65.14 GiB, for those candidates. Applying the two observed complete-series transfer rates gives a rough transfer-time band of about 2.15 to 5.11 hours. This excludes retries and protocol overhead. Two series are not enough to guarantee full-cohort throughput. No batch download was started.

The PathDB inventory still has 654 records, while the TCIA collection page lists 642 original SVS files. The 12-record discrepancy remains unresolved. The preflight used IDC-harmonized DICOM series. Original TCIA SVS reader compatibility and CONCH embedding generation remain unverified. This is a transport and small patch-read preflight, not external model validation.

## Tool versions

- s5cmd 2.3.0 Windows x64. The downloaded official release asset passed its published SHA-256 check.
- idc-index 0.14.0 and idc-index-data 26.0.0 in an isolated environment under `E:\cptac\tools`.
- pydicom 3.0.2.
- OpenSlide 4.0.1.
- IBM Aspera CLI 4.29.1.

## Official references

- [IDC s5cmd instructions](https://learn.canceridc.dev/data/downloading-data/downloading-data-with-s5cmd)
- [IDC cohort manifests](https://learn.canceridc.dev/portal/cohort-manifests)
- [TCIA CPTAC-BRCA collection](https://www.cancerimagingarchive.net/collection/cptac-brca/)
- [OpenSlide DICOM format support](https://openslide.org/formats/dicom/)
- [Aspera CLI source](https://github.com/IBM/aspera-cli)
