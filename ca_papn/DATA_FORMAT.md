# Input data format

The scripts read one pickle file (`--data`) containing a Python dict:

| key | type / shape | content |
|---|---|---|
| `storage_rate` | float array (N reservoirs, T days) | daily storage rate in [0, 1], no gaps |
| `dates` | array of T strings `YYYY-MM-DD` | consecutive calendar days |
| `capacity` | float array (N,) | storage capacity (used only for the size strata in `analyze.py`) |
| `terrain_group` | string array (N,) | `mountain`, `plain` or other (used only for the terrain strata in `analyze.py`) |

The manuscript used 403 reservoirs in Jeollabuk-do, Republic of Korea, from
1 January 1991 to 31 December 2020, obtained from the Rural Agricultural Water
Resource Information System (RAWRIS) of the Korea Rural Community Corporation (KRC).
These data cannot be redistributed; requests should be directed to KRC.

The test splits are defined in `common.py` (`FOLDS`): validation and test periods
start on 1 January of 2009/2012 (F1), 2012/2015 (F2) and 2015/2018 (F3); training
always starts at the beginning of the record.
