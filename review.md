# Mistakes I found and fixed

All but the last two were fixed before I committed the protocol. None of them changed a test result.

| What was wrong | How I found it | Fix | Test |
|---|---|---|---|
| "WBTC" was read as the coin W priced in bitcoin | Reading a sample of notices | Bitcoin and ether need a separator to count as a quote | `test_extraction` |
| "TUSD", a dollar coin, was read as the coin T | The first 200 labels | Dollar coins are removed before the search | `test_extraction` |
| Some Bybit items have no publish time, a zero date or a date in 2003 | The collector stopped on them | Missing and impossible times are stored as empty, and wrong units still fail | `test_later_time_is_used_and_units_are_checked` |
| OKX's "X-Perp" contract name was hidden as if it were the coin X | Printing the masked text | The contract name is handled first | `test_contract_name_x_perp_is_not_the_coin_x` |
| The test run crashed at the very end, while saving forecasts, because two columns had the same name | A rehearsal of the test code on development dates only | Renamed the column | `test_headline_matches_saved_forecasts` reads that file |
| Without the encoder, the test run would have stopped with an error instead of leaving that model out | Reading the code after the test | The comparison is skipped when there is no encoder | No test covers the full run. `test_no_encoder_when_offline` covers the encoder itself |

The last fix came after the test. The encoder was available in that run, so it changed nothing, and I didn't run the test again.

I also recomputed the depth change for 12 events (6 development, 6 test) from the raw Binance files with SQL. The largest difference was 0.000000009.
