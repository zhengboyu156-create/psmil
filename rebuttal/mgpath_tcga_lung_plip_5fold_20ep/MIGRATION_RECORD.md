# Remote run directory migration record

On 2026-12-18, at the user's request, the completed run directory was moved out of `/root/autodl-tmp` and into mounted storage.

- Source: `/root/autodl-tmp/mgpath_tcga_lung_plip_psm5fold_20ep`
- Destination: `/mnt/b-2/mgpath_tcga_lung_plip_psm5fold_20ep`
- Reason: keep the experiment artifacts under mounted storage rather than the root temporary area.
- Method: copied with `rsync -a --no-owner --no-group --no-perms --info=stats2`.
- Completion: 2026-12-18 10:58 China Standard Time.
- Transfer status: rsync exit code 0. It reported 20,554,350,501 bytes transferred. The source and destination each contained 14,561 regular files at the completion check.
- Content checks: `metrics_summary.json`, `metrics_per_fold.csv`, `predictions_per_slide.csv`, `run_status.json`, and `remote_input_manifest.json` matched byte-for-byte between source and destination.
- Cleanup: the original source directory was removed only after the copy completed successfully and the content checks passed. The destination remains present at the path above.

The run status remains `ALL_FOLDS_FINISHED`, with five fixed folds, 1,016 slides, a 20-epoch maximum budget, and early stopping disabled. The `results` path recorded in the original `run_status.json` reflects the path at training time. The directory was relocated after training completed.
