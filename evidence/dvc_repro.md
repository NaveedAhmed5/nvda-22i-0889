# DVC reproducibility check (fresh clone, offline)

## Run 1: Windows host

Goal: in a fresh clone, `git checkout data-v1 && dvc checkout` gives the v1 hash and
`git checkout data-v2 && dvc checkout` gives the v2 hash, with no network.

Why no network is needed: `.dvc/config` sets both `cache.dir` and the default remote
`localstore` to the Git-committed `dvc-storage/` (DECISIONS D-020). The clone was made from
the local repository path, and a fresh clone has no `.dvc/cache`. The only data source is
`dvc-storage/` inside the clone.

Expected (evidence/data_manifest.json):

| Tag | md5 (DVC) | sha256 | lines (incl. header) |
|---|---|---|---|
| data-v1 | 08e71526e36b29eb59ae7a9720831579 | 179ad05412fe50c1504887eb727fbe2b7efacc13dafc0e6c5cce051a3de6efd6 | 1010 |
| data-v2 | 42b763422347afac23e5491c4f9b03a7 | 7d6111d0d9ec78b6b310038e1a65dd78ac76769dde5d3c96e46cdef531e17d48 | 1260 |

Run on 2026-12-05, Windows host, Git Bash, DVC 3.67.1. Output verbatim except the clone's
absolute temp path, shortened to `<clone>`:

```text
$ git clone -q <local repo path> clone && cd clone
$ ls .dvc  # no cache directory in a fresh clone
config
$ dvc remote list && dvc cache dir
localstore      <clone>\dvc-storage  (default)
<clone>\dvc-storage

$ git checkout data-v1 && dvc checkout
c4aacff (HEAD, tag: data-v1) data: training snapshot v1
A       data\train.csv
$ grep md5 data/train.csv.dvc
- md5: 08e71526e36b29eb59ae7a9720831579
  hash: md5
$ md5sum data/train.csv; sha256sum data/train.csv; wc -l < data/train.csv
08e71526e36b29eb59ae7a9720831579 *data/train.csv
179ad05412fe50c1504887eb727fbe2b7efacc13dafc0e6c5cce051a3de6efd6 *data/train.csv
1010
$ dvc status
Data and pipelines are up to date.

$ git checkout data-v2 && dvc checkout
f73af26 (HEAD, tag: data-v2, origin/main, origin/HEAD, main) data: training snapshot v2
M       data\train.csv
$ grep md5 data/train.csv.dvc
- md5: 42b763422347afac23e5491c4f9b03a7
  hash: md5
$ md5sum data/train.csv; sha256sum data/train.csv; wc -l < data/train.csv
42b763422347afac23e5491c4f9b03a7 *data/train.csv
7d6111d0d9ec78b6b310038e1a65dd78ac76769dde5d3c96e46cdef531e17d48 *data/train.csv
1260
$ dvc status
Data and pipelines are up to date.
```

Result: both tags reproduce the exact md5 and sha256, and `dvc status` is clean after
each checkout. (`origin/main` in the second log line is the clone's name for the local
source repository, not GitHub.)

## Run 2: Linux container with networking disabled (`docker run --network none`)

Same check in `python:3.11-slim` + git 2.47.3 + DVC 3.67.1, repository mounted read-only
and cloned inside the container. The first command proves there is no network.

```text
$ python -c "socket.create_connection((\"github.com\", 443), 5)"  # network check
network: unavailable (container started with --network none)
$ git --version && dvc --version
git version 2.47.3
3.67.1
$ git clone -q /src /tmp/clone && cd /tmp/clone
$ ls data/ ; ls .dvc/
train.csv.dvc
config

$ git checkout data-v1 && dvc checkout
c4aacff (HEAD, tag: data-v1) data: training snapshot v1
A       data/train.csv
$ grep md5 data/train.csv.dvc
- md5: 08e71526e36b29eb59ae7a9720831579
  hash: md5
$ md5sum data/train.csv && sha256sum data/train.csv && wc -l data/train.csv
08e71526e36b29eb59ae7a9720831579  data/train.csv
179ad05412fe50c1504887eb727fbe2b7efacc13dafc0e6c5cce051a3de6efd6  data/train.csv
1010 data/train.csv
$ head -2 data/train.csv && tail -1 data/train.csv
date,open,high,low,close,volume
2013-02-08,12.37,12.4699,12.29,12.37,7677336
2017-02-09,118.86,119.06,115.6,116.38,21064178
$ dvc status
Data and pipelines are up to date.

$ git checkout data-v2 && dvc checkout
f73af26 (HEAD, tag: data-v2, origin/main, origin/HEAD, main) data: training snapshot v2
M       data/train.csv
$ grep md5 data/train.csv.dvc
- md5: 42b763422347afac23e5491c4f9b03a7
  hash: md5
$ md5sum data/train.csv && sha256sum data/train.csv && wc -l data/train.csv
42b763422347afac23e5491c4f9b03a7  data/train.csv
7d6111d0d9ec78b6b310038e1a65dd78ac76769dde5d3c96e46cdef531e17d48  data/train.csv
1260 data/train.csv
$ head -2 data/train.csv && tail -1 data/train.csv
date,open,high,low,close,volume
2013-02-08,12.37,12.4699,12.29,12.37,7677336
2018-02-07,229.58,234.97,226.7,228.8,20073316
$ dvc status
Data and pipelines are up to date.
```

Result: identical md5/sha256 for both tags with no network access.
