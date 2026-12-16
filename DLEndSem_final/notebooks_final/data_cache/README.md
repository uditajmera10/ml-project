# data_cache: the prepared datasets

These are the exact files that notebook 1 (`1_data.ipynb`) builds. They were produced on 16 Dec 2026 by a clean run of notebook 1 with an empty cache and an empty Hugging Face cache, so everything was downloaded from the public sources below at the pinned revisions. A second build gave byte-identical files.

**Notebook 1 reuses these files if they exist.** To rebuild them from the public sources, delete this folder (or a single file) and run notebook 1 again; the splits use fixed seeds, so the rebuilt files are the same.

| File | Dataset | Public source | Pinned revision | Licence | Split sizes stored |
|---|---|---|---|---|---|
| `sentfin.json` | SEntFiN 1.0 (financial headline + entity sentiment) | Hugging Face `tasksource/sentfin` | `d6294b768091ae7198051294c7fdeee2fbfbd224` | MIT (as listed on the dataset card; see source) | train 4,000 / val 1,424 / test 1,436 |
| `dolly.json` | Dolly-15K, information-extraction category | Hugging Face `databricks/databricks-dolly-15k` | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC BY-SA 3.0 | train 950 / val 119 / test 119 |
| `dialogsum.json` | DialogSum | Hugging Face `knkarthick/dialogsum` | `a968e7aee0602e257935f1321a02e4287f7d5848` | CC BY-NC-SA 4.0 (non-commercial) | train 12,460 / val 500 (the first 200 are used) / test 500 |
| `chebi.json` | ChEBI-20 (molecule SMILES -> description) | GitHub `blender-nlp/MolT5`, `ChEBI-20_data/` | commit `754f9bffa4a638e2f1386d0ca19b5c3ed0a5b4aa` | MolT5 repo: BSD-3-Clause; ChEBI data: see source | train 10,000 / val 3,301 (the first 200 are used) / test 1,000 |
| `chebi20_raw/` | the three raw ChEBI-20 files (train/validation/test .txt) | same as above | same commit | same as above | 26,407 / 3,301 / 3,300 rows |
| `tweets.json` | Financial tweets, test-only probe | Hugging Face `zeroshot/twitter-financial-news-sentiment` (`sent_valid.csv`) | `ccbe24de388e287beb92dd393a335c376b350ac3` | MIT | test 2,388 |
| `sst2.json` | SST-2 validation, test-only forgetting probe | Hugging Face `nyu-mll/glue` (`sst2`) | `bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c` | see source (GLUE card lists "other") | test 872 |

Total size about 44 MB; the largest file is `dialogsum.json` (about 15 MB). The licences are as stated on each source; please check the source before reusing the data outside this coursework.
