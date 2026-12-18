# Getting the data for P5

Put both datasets in the `data` folder at the top of this repository, then run the preparation script. On Windows, `get_data_and_run.bat` (top folder) downloads both datasets into `data` and runs everything; the steps below do the same by hand.

## 1. BreakHis (about 4 GB)

1. Download `BreaKHis_v1.tar.gz` from the official UFPR page: https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/ (direct link given there: http://www.inf.ufpr.br/vri/databases/BreaKHis_v1.tar.gz). The page asks you to fill in a short form after downloading.
2. Extract it so that the folder `data\BreaKHis_v1\BreaKHis_v1\histology_slides\breast\...` exists. On Windows 10/11: `tar -xzf BreaKHis_v1.tar.gz -C data\BreaKHis_v1` in a Command Prompt from the top folder, or use 7-Zip.
3. Terms: non-commercial research; cite Spanhol et al. (2016), IEEE TBME 63(7):1455-1462.

## 2. PCam (about 7.7 GB compressed, about 9 GB once decompressed)

1. Go to https://github.com/basveeling/pcam and download, from the Google Drive folder or the Zenodo mirror (record 2546921):
   - `camelyonpatch_level_2_split_{train,valid,test}_x.h5.gz`
   - `camelyonpatch_level_2_split_{train,valid,test}_y.h5.gz`
   - `camelyonpatch_level_2_split_{train,valid,test}_meta.csv` (needed for slide ids)
2. Put all nine files in `data\pcam\`. Leave them compressed; the script checks the published MD5 sums first, then decompresses.
3. Licence CC0. Cite Veeling et al. (2018), MICCAI 2018, LNCS 11071, 210-218, and Ehteshami Bejnordi et al. (2017), JAMA 318(22):2199-2210.

## 3. Run the preparation

From the `05_P5_data` folder in an Anaconda Prompt (or any terminal with Python 3.10 or later):

```
pip install -r requirements.txt
python -m pytest -q test_p5.py
python p5_prepare.py --data ..\data
```

Expected time on a laptop: about 10 minutes for BreakHis and 20-40 minutes for PCam (most of it decompression and checksums). Results appear in `05_P5_data\outputs\`.

## Expected folder layout

```
data\
  BreaKHis_v1\BreaKHis_v1\histology_slides\breast\benign\SOB\adenosis\SOB_B_A_14-22549AB\40X\SOB_B_A-14-22549AB-40-001.png
  ...
  pcam\camelyonpatch_level_2_split_train_x.h5.gz
  pcam\camelyonpatch_level_2_split_train_meta.csv
  ...
```

The BreakHis loader reads file names only, so any folder layout under `BreaKHis_v1` works.
