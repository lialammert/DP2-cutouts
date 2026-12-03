Exploration for some masking strategies for DP2-cutouts

Building a dataset
- config file: parameters for zone of sky to look at (circle around some `ra`,`dec` with some `radius` or skybox or for a given tract), TAP urls
- Build a dataset using
`python scripts/build_dataset.py --mode parallel --bands r i --out data/clean_ri.parquet`

Masking of companions
- Enlarged footprints using binary dilation
- Fill with random sky pixels
- Compare to sky distribution
Execute in `notebooks/mask_neighbours.ipynb` which calls `masks.py`

1-1 matching of isolated sources to Euclid
- `copaings` package
- config file: copaings parameters
- execute using
`python -m dp2_masking.cli --case-name skybox_test --verify --refresh-tap`


Thoughts/TO DO
- implement copaings matching and masking of companions together
- upgrade to Euclid DR1?
- documentation !!!

Done
- Rubin cutout extraction using TAP+SIA
- Euclid cutout extraction using TAP
- Implemented `copaings` and cross-checked the results in smaller skybox
- Masking of neighbours using binary-dilation, filling with random sky pixels
- 