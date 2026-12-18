# NAVSIM data

LaDrive uses the standard NAVSIM data (OpenScene v1.1 logs and camera blobs, nuPlan maps). Only the front
camera (`CAM_F0`) is read; LiDAR is not needed.

## Download

The download scripts of NAVSIM v2.2 are in `navsim_v2/download/` (unmodified). Read the
[nuPlan license](https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/LICENSE) first.

```bash
cd navsim_v2/download
./download_maps.sh                 # nuPlan maps
./download_trainval.sh             # training (navtrain is a subset of trainval; ./download_navtrain_hf.sh fetches only that subset)
./download_test.sh                 # navtest
./download_navhard_two_stage.sh    # navhard (two-stage, synthetic scenes)
```

The test and trainval scripts also fetch LiDAR, which LaDrive does not use; you can delete the
`sensor_blobs/*/MergedPointCloud` folders afterwards.

## Layout

Move the downloads so that `$OPENSCENE_DATA_ROOT` looks like this:

```
$OPENSCENE_DATA_ROOT
├── maps                         # nuPlan maps ($NUPLAN_MAPS_ROOT)
├── navsim_logs
│   ├── trainval                 # navtrain
│   └── test                     # navtest
├── sensor_blobs
│   ├── trainval
│   └── test
└── navhard_two_stage
    ├── openscene_meta_datas
    ├── sensor_blobs
    ├── synthetic_scene_pickles
    └── synthetic_scenes_attributes.csv
```

## Splits

| split | used for | devkit |
|---|---|---|
| `navtrain` (trainval logs, 85,109 samples per epoch with LaDrive's sensors) | training | v2 |
| `navtest` (test logs, 12,146 scenes) | PDMS (v1) and EPDMS (v2) | v1 and v2 |
| `navhard_two_stage` | two-stage EPDMS | v2 |

## Metric caches

Scoring reads precomputed metric caches. Build each once (CPU only; `NUM_WORKERS` sets the Ray threads):

```bash
bash scripts/cache_metrics.sh v1 navtest              # $METRIC_CACHE_NAVTEST_V1
bash scripts/cache_metrics.sh v2 navtest              # $METRIC_CACHE_NAVTEST_V2
bash scripts/cache_metrics.sh v2 navhard_two_stage    # $METRIC_CACHE_NAVHARD
```

The v1 and v2 caches have different contents and must be kept apart.
