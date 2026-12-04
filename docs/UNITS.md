# Units

COMET converts all data to SI on ingest. Analysis code works in SI only.

## Data files

Column names end in their unit: `PT202_psig`, `LCThrust_N`, `LCFill_kg`. Ingest
fails on a column with a missing or unknown unit.

Pressure columns must be gauge or absolute: `psig`, `psia`, `barg`, `bara`, `kPag`
or `kPaa`. Plain `psi` fails ingest. N2O properties need absolute pressure, so specifying gauge or absolute helps reduce errors. `Pa` always counts as absolute per SI convention.

## Descriptors

```yaml
data: hot-fire.csv
ambient: 14.5 psia
channels:
  PT202:       {tags: [tank_pressure], range: [-15 psig, 1000 psig]}
  valve_AV205: {tags: [run_valve], debounce: 0.1 s}
```

`ambient` is the air pressure at the test site. It's what turns gauge readings into
absolute ones. If you leave it out, ingest warns and uses 101325 Pa (14.696 psia),
which is close enough near sea level.

`range` and `debounce` need units too. Columns not listed under `channels` are ignored.

## Plugins

```python
@metric
def total_impulse(thrust: Thrust, region: Burn) -> Impulse: ...

@detector(kind="burn")
def thrust_above(thrust: Thrust, threshold: Force = N(100)) -> Region: ...
```

Every input and output gets a type with a dimension. `Thrust` is a force channel and
`Impulse` is N*s. If a metric returns a channel, wrap it in `Series`, e.g.
`-> Series[MassFlowRate]`. The API won't accept a channel or result in the wrong unit.

Use the unit helpers for defaults. `N(100)` is just 100 N. `psia(45)` is 45 psia,
stored in Pa.

Settings passed through the API are text with a unit, like `threshold="0.1 kN"`.
A plain number gets refused unless the setting has no unit (e.g. fractions).

## Reports

Pressures show in psig, pressure differences in psi and pressure rates in psi/s.
Everything else stays in SI.
