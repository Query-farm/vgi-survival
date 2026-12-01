<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Survival Analysis — Kaplan-Meier, Cox PH & Log-Rank in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-survival/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-survival/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-survival/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-survival?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/survival/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-survival</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **survival / time-to-event
analysis** to DuckDB/SQL: Kaplan-Meier survival curves, Cox
proportional-hazards regression, the log-rank test, and median survival —
backed by [lifelines](https://lifelines.readthedocs.io/) (MIT).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/survival/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'survival' AS survival (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-survival@v0.5.0 vgi-survival-worker'
);

-- Kaplan-Meier survival curve for a small cohort, projected and ordered by
-- time
SELECT time, survival, at_risk
FROM survival.main.kaplan_meier(
  (SELECT * FROM (VALUES (5,1),(8,0),(12,1),(3,1),(9,0)) AS c(t, e)),
  duration := 't',
  event := 'e'
)
ORDER BY time;

-- Cox hazard ratio and Wald p-value for a single covariate
SELECT covariate, hazard_ratio, p_value
FROM survival.main.cox_hazard_ratios(
  (
    SELECT * FROM (
      VALUES (5,1,1.0),
      (8,0,0.0),
      (12,1,2.0),
      (3,1,3.0),
      (9,0,0.0),
      (6,1,1.0)
    ) AS c(t, e, prio)
  ),
  duration := 't',
  event := 'e'
)
ORDER BY covariate;

-- Log-rank test comparing survival between two treatment arms
SELECT test_statistic, p_value, degrees_freedom
FROM survival.main.logrank_test(
  (
    SELECT * FROM (
      VALUES (5,1,'a'),
      (8,0,'a'),
      (12,1,'b'),
      (3,1,'b'),
      (9,0,'a'),
      (6,1,'b')
    ) AS c(t, e, arm)
  ),
  duration := 't',
  event := 'e',
  "group" := 'arm'
);
```

## Documentation

- **[Orchard: Survival Analysis — Kaplan-Meier, Cox PH & Log-Rank](https://query.farm/products/orchard/connectors/survival/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/survival/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make test-unit   # pytest unit + in-proc tables
make test-sql    # haybarn-unittest SQL E2E
make lint        # ruff + mypy
make check       # everything CI runs
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
