# Local clones in `external/`

The authors' repositories of the models are cloned in `external/` (not tracked by this
repository). This table gives the commit of each clone, so other docs can point here when they
say "the local clones in `external/`".

| folder | remote URL | commit (HEAD) | tracked files changed | commit planned (docs/experiment_plan.md, section 2) | matches | used for |
|---|---|---|---|---|---|---|
| `external/aasist` | https://github.com/clovaai/aasist.git | `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` | none | `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` | yes | AASIST (model 1) |
| `external/asvspoof2021` | https://github.com/asvspoof-challenge/2021.git | `9b33f5eca887bd3bf629e3fb79428cd9bb7ac972` | none | `9b33f5eca887bd3bf629e3fb79428cd9bb7ac972` | yes | RawNet2, ASVspoof 2021 baseline B04 (model 2) |
| `external/SSL_Anti-spoofing` | https://github.com/TakHemlata/SSL_Anti-spoofing.git | `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2` | none | `4acaa61dcef5f7610f43aa4d0b29c4559b970cd2` | yes | wav2vec 2.0 + AASIST, LA and DF checkpoints (models 3 and 4), with the bundled fairseq that loads XLS-R 300M |
| `external/sonics` | https://github.com/awsaf49/sonics.git | `9156ffad151f797c71556923c4a02fa01fa8fc91` | none | `9156ffad151f797c71556923c4a02fa01fa8fc91` | yes | SONICS `sonics-spectttra-alpha-5s` and `sonics-spectttra-alpha-120s` (models 5 and 6; code only, the weights are on Hugging Face) |
