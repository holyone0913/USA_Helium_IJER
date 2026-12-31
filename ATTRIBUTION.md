# Data sources and reuse

The present study uses the observations and spatial holdouts of [Kim, IJAEOG](https://doi.org/10.1016/j.jag.2026.105722), [release v1.1.0](https://github.com/holyone0913/USA_Helium/releases/tag/v1.1.0). We retained 10,274 of the 10,279 analyses, removed 12 duplicates for the main analysis, computed 9,337 well medians, derived basement depth, assigned reporting regions, and generated new predictions. The earlier archive is not included and is not a licence for upstream products.

## Data in this release

- Brennan et al. (2021), [USGS helium concentrations](https://www.usgs.gov/data/dataset-helium-concentrations-united-states-wells), [doi:10.5066/P92QL79J](https://doi.org/10.5066/P92QL79J), with credit to the Bureau of Land Management; and [natural gas compositions](https://www.usgs.gov/data/natural-gas-compositional-analyses-dataset-gases-united-states-wells), [doi:10.5066/P9TR93E3](https://doi.org/10.5066/P9TR93E3). Both are marked CC0 1.0. This analysis uses selected records, gas sample attributes and transformed concentrations.
- Sweetkind, Zellman and Goldberg (2024), [USGS three-layer geologic model](https://www.usgs.gov/data/digital-data-a-3-layer-geologic-model-conterminous-united-states-using-land-surface-top), [doi:10.5066/P9LGSI6Q](https://doi.org/10.5066/P9LGSI6Q), version 1.1, April 2025, CC0 1.0. Depth (km) = (land-surface elevation in m minus basement-top elevation in m) / 1,000. The plotting grid uses reduced precision.
- Coleman and Cahan (2012), [USGS OFR 2012-1111](https://pubs.usgs.gov/publication/ofr20121111); Lund et al. (2015), [USGS DS 898](https://pubs.usgs.gov/publication/ds898). We assigned polygons to locations, measured distances to boundaries, and selected and simplified outlines. The basement-domain source was designed for 1:5,000,000 use. The reporting regions are our own.
- U.S. Geological Survey (2020), [Quaternary Fault and Fold Database for the Nation](https://doi.org/10.5066/P9BCVRCK). Only distances are included, not fault geometries. [Source and citation instructions](https://www.usgs.gov/programs/earthquake-hazards/earthquake-geology).
- [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/), 1:10m Admin 1, public domain. State and coastal outlines were projected and simplified.
- Meyer, B., Saltus, R., and Chulliat, A. (2017), [EMAG2v3, version 3](https://doi.org/10.7289/V5H70CVX). NOAA National Centers for Environmental Information. Accessed 18 September 2026. [Provider terms](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ngdc.mgg.geophysical_models%3AEMAG2_V3/html). The upward-continued grid was used for local magnetic anomalies and regional means. The provider states that the product is not subject to copyright protection in the United States.

- The 5 km center mask uses the [U.S. Census Bureau 2024 state cartographic boundaries, 1:500,000](https://www.census.gov/geographies/mapping-files/2024/geo/carto-boundary-file.html). No original boundary archive is bundled.

## Inputs needed only for model replay

This repository does not redistribute the following nine predictor columns or their source grids because we could not confirm redistribution permission for the derived sample-level values. This is not a claim that the providers prohibit access or reuse. See [model replay](MODEL_REPLAY.md) for the exact column names and alignment checks.

| Inputs | Product and processing |
|---|---|
| Two gravity inputs | Gravity Anomaly Map Committee (1999), [SEG US Bouguer Gravity Anomaly Grid, G01393](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ngdc.mgg.geophysics%3AG01393). Credit: ad hoc Gravity Anomaly Map Committee, Society of Exploration Geophysicists, U.S. Geological Survey, and NOAA National Geophysical Data Center (now NCEI). Accessed 18 September 2026. |
| Six radiometric inputs | Duval, Carson, Holman and Darnley (2005), [USGS OFR 2005-1413](https://doi.org/10.3133/ofr20051413), prepared with the Geological Survey of Canada. [Downloads](https://pubs.usgs.gov/of/2005/1413/datafiles.htm), [processing](https://pubs.usgs.gov/of/2005/1413/dataproc.htm). NAMrad_K, NAMrad_U and NAMrad_Th. Accessed 19 September 2026. |
| One topographic input | Duval et al. (2005), [Topo2km](https://pubs.usgs.gov/of/2005/1413/datafiles.htm), [elevation source](https://pubs.usgs.gov/of/2005/1413/maps.htm). This elevation is **not** the land-surface elevation in the USGS three-layer geologic model. The latter is solely for the basement-depth calculation. |

The local gravity, magnetic and radiometric measurements were linked on a 4 km grid. Regional summaries use available cells in a centered 51 by 51 window. The original source grids are not included. See [DATA.md](DATA.md) for transformations and the scope of the archived analysis. Downloading raw products is not by itself sufficient to recreate the original sampling and numerical precision.

## Attribution and software

Please cite the present study, the earlier data release and each applicable source. These derivatives are research outputs, not official agency products. No endorsement is implied. No blanket licence is asserted for third-party data. The [TabICLv2 regression checkpoint](https://huggingface.co/jingang/TabICL/blob/main/tabicl-regressor-v2-20260212.ckpt) is obtained separately under its provider's terms; see [MODEL_REPLAY.md](MODEL_REPLAY.md) for the version and digest. Dependencies, fonts and model weights are not distributed here.
