# Bike hire in Washington, D.C.

Hadi Fanaee-T (2013), Bike Sharing, UCI Machine Learning Repository, https://doi.org/10.24432/C5W894

Licensed under Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/

Described in: Fanaee-T, H. and Gama, J. (2013), Event labeling combining ensemble detectors and background knowledge, Progress in Artificial Intelligence, https://doi.org/10.1007/s13748-013-0040-3

`bikes.csv` is made from `day.csv`: 731 days in 2011 and 2012. The changes:

- It keeps eight columns, some under clearer names: the date, rentals (`cnt`), temp, humidity (`hum`), wind (`windspeed`), weather (`weathersit`), weekday and holiday.
- Weather, weekday and holiday are words rather than codes. "Rain or snow" is code 3, light rain or snow; the heavier code 4 never comes up in the daily figures.
- `casual` and `registered` are left out, because they add up to the rentals.

Temp, humidity and wind are as published, scaled to between 0 and 1.
