# Dataset setup

This repository does not bundle driving datasets or dataset-derived manifests. Download the data directly from the official project pages and follow their terms of use.

- **nuScenes v1.0-mini:** register and accept the terms at [nuscenes.org/download](https://www.nuscenes.org/download). Configure the local dataset root in `configs/nuscenes.json`, then generate a local split manifest with `prepare_nuscenes_proxy.py`.
- **Talk2Car:** obtain annotations from [talk2car.github.io](https://talk2car.github.io/) and use them with the corresponding licensed nuScenes images. Verify sample-token and image-file alignment before running language-conditioned experiments.
- **BDD100K:** obtain videos and annotations from [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu/). The adapter is included, but the dataset was not installed for the reported run.

Keep downloaded images, videos, raw annotations, local manifests, and generated model weights outside version control. The `.gitignore` includes common exclusions. The benchmark JSON and report contain aggregate results only.
