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

3. Inspect the results in `notebooks/`
    - `evaluate_cuts.ipynb`: try out a series of a couple of cuts, seeing their impact on statistics. look at problematic target foorptins with n_targets > 1

Cuts
- before matching: 
    Euclid `spurious_flag == 0`, `extended_flag == 1`
- after matching:
    Blending entropy `S_b == 0.0`
    Stamp of size cutout_pix x cutout_pix
    Cut on `NO_DATA`, `SAT`, `BAD`, `EDGE` pixel in target footprint and on `CR` pixels in k x ellipse
    Cut on `SNR_i ModelFlux > 5`
    Check center coordinates `r_center_xy == i_center_xy`

Exploration for some masking strategies for DP2-cutouts

Building a dataset
- config file: parameters for zone of sky to look at (circle around some `ra`,`dec` with some `radius` or skybox or for a given tract), TAP urls
- Build a dataset using
`python src/dp2_masking/scripts/build_dataset.py --config config.yaml \`
 ` --with-copaings \`
 ` --case-name skycircle_test \`
 ` --out-root ./data/copaings_runs \`
 ` --mode full_patch \`
 ` --bands r i \`
 ` --cutout-pix 59 \`
 ` --out data/circle_ri.parquet`

Masking of companions
- Enlarged footprints using binary dilation
- Fill with a window of contiguous sky pixels that do not contain a Euclid detection
- Compare to sky distribution
Functions in `masks.py`

1-1 matching of isolated sources to Euclid
- `copaings` package
- config file: copaings parameters
- execute using
`python -m dp2_masking.cli --case-name skybox_test --verify --refresh-tap`

Thoughts/TO DO
- documentation !!!

Done
- Rubin cutout extraction using TAP+SIA
- Euclid cutout extraction using TAP
- Implemented `copaings` and cross-checked the results in smaller skybox
- Masking of neighbours using binary-dilation, filling with a window of conitugous sky pixels
- For target footprint, create a central source ellipse, dilate it, make a window of "sky" then have the neighbour footprints be: `detected & ~target_fp`