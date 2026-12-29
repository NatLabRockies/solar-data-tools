# Shade regression inputs

These CSVs contain observations from `ShadeAnalysis.transform_data(power=8)`,
before fitting any components. Each case has three consecutive, fully observed
declinations, the minimum needed for a second difference across rows.
The tests solve these small problems with Clarabel and the package defaults
for the basis and weights.

For each record, we ran `DataHandler.run_pipeline` in kW at the native cadence
with NumPy seed 42, Clarabel for both solvers and `fix_shifts=False`. SDT divides
power by the record's apparent capacity (the 95th percentile of valid AC
readings before filling gaps). It interpolates each day's daylight samples
onto 256 points and rescales them to preserve the day's sum of normalized
samples. It then averages clear days by rounded Cooper declination in degrees.
`bin` runs from 0 to 255 across daylight. Values are rounded to six decimals.

The tests compute loss as total fitted shade divided by total fitted clear
production, giving each declination one appearance. These results describe
the selected window. Fitting the entire year changes the neighboring rows
and the smoothness penalty.

## Synthetic controls

`synthetic.csv` covers −12°, −13° and −14° in Phoenix, Arizona, in 2022–23
(12 calendar days per angle). The simulations used pvlib 0.15.0 at 33.45° N,
112.07° W and 320 m elevation, with a 20° tilt and 5 kW AC rating.

- `south_5min` uses a south-facing array sampled at five-minute interval starts.
- `east_west_5min` averages the AC outputs of equal east and west arrays.
- `obstructed_5min` halves the south array's direct beam before solar noon
  below 25° apparent elevation. This removes 3.41% of the unobstructed AC
  energy over these 36 days, calculated before SDT preprocessing.
- `south_15min` averages successive groups of three south AC samples.

The simulation uses Ineichen clear sky (Linke turbidity 3), Perez transposition
(albedo 0.2), physical beam incidence losses (refractive index 1.5) and the
SAPM close-mount glass/glass cell temperature model at 25 °C and 2 m/s.
PVWatts uses a DC/AC ratio of 1.166, a DC temperature coefficient of
−0.00398 per °C, zero generic shading loss and 96% nominal inverter efficiency.

## Measured examples

`measured.csv` contains anonymized winter averages from two five-minute
AC records. Missing readings were excluded from the capacity estimate.
The file omits site identifiers, dates, raw readings and absolute capacities.

| Case | Clear days at −19°, −20°, −21° | Feature to preserve |
| --- | --- | --- |
| `classic` | 15, 12, 12 | Substantial loss through the middle of the day |
| `minor` | 14, 11, 12 | Little loss through the middle of the day |

The regression ranges cover the observed fits over the full daylight window
and its central quarter (bins 96–159). Actual shading losses are unknown.
