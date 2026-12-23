Running the pipeline
1. Check `config.yaml` to define zone of sky being queried, and the Rubin/Euclid tap query links, as well as the rsp token and friendly path.

2. Run the `script/build_dataset.py` file
    `python scripts/build_dataset.py \ `
    `    --config config.yaml \ `
    `    --with-copaings \ `
    `    --case-name skycircle_test \ `
    `    --out-root ./data/copaings_runs \ `
    `    --query-type all \ `
    <!-- `    --purity-min 0.9 \ `
    `    --entropy-max 0.0 \ ` -->
    `    --mode full_patch \ `
    `    --bands r i \ `
    `    --cutout-pix 59 \ `
    `    --out data/copaings_ri.parquet `
    which :
        i) `--with-copaings` queries DP2 and DR1, runs the copaings pipeline, saves inside `data/copaings_runs` 
        ii) apply sample cuts associated to the `--query-type`
        iii) download coadd stamps, segmaps (0=sky, 1=target, 2=neighbour)
    Once the `lsst_sb.parquet` exists in `data/copaings_runs`, apply `--reuse-coapings` to skip re-running copaings.
    `python scripts/build_dataset.py \ `
    `    --with-copaings \ `
    `    --reuse-copaings \ `
    `    --case-name skycircle_test \ `
    `    --out-root ./data/copaings_runs \ `
    `    --query-type all \ `
    `    --mode full_patch \ `
    `    --bands r i \ `
    `    --out data/copaings_ri.parquet `

3. Inspect the results
    - Using the `scripts/run_workflow.py` script, which calls the created datasets, applies cuts and plots some diagnostics as well as stamps with their segmaps, before and after being masked. Also plot some stamps that are rejected according to some chosen cut. The results get saved in `results`.
    - In `notebooks/evaluate_cuts.ipynb`: calls the same cuts and plotting functions but inside a jupyter notebook.


Cuts
- before matching: 
    Euclid `spurious_flag == 0`, `extended_flag == 1`
- after matching:
    Blending entropy `S_b == 0.0`
    Stamp of size cutout_pix x cutout_pix
    Cut on `NO_DATA`, `SAT`, `BAD`, `EDGE` pixel in target footprint and on `CR` pixels in k x ellipse
    Cut on `SNR_i ModelFlux > 5`
    Check center coordinates `r_center_xy == i_center_xy`
    Target footprint is valid (converged using moments)
    Segmentation map is valid (not empty)
    Valid companions (companions inside the cutout have a footprint, whether using moments, Sersic or circular, in that order for fallbacks)
    Target has no close companion (within a disk of 5px)
    Overlap between target and companion footprints is less than 15%

Building a dataset
- config file: parameters for zone of sky to look at (circle around some `ra`,`dec` with some `radius` or skybox or for a given tract), TAP urls
- Build a dataset using
`python src/dp2_masking/scripts/build_dataset.py --config config.yaml` `--with-copaings`
`--compare --case-name skycircle_test_random --out-root ./data/copaings_runs --mode full_patch --bands i --cutout-pix 59 --save-cleaned --out data/test_random >> out_test.txt`

Masking of companions
- Footprint computed with moments (or Sersic or circular approximation if no convergence)
- Enlarge footprints using binary dilation `n_iter` times until difference in unmasked sky flux is comparable to sky noise
- Fill using noise realization maps from rubin DP2 cutouts
Functions in `masks.py`

Thoughts/TO DO
- documentation !!!
- ellipticity distribution in ECDFS doesn't match the one in EDFS at all, is that a problem?