# Does the wording of an exchange announcement help predict liquidity?

No, not in my test. Once I knew what kind of notice it was, reading the words didn't improve the forecast.

Bybit and OKX post notices when they list a coin, delist it, change its risk limits or pause its network. I took 510 groups of these notices from July 2025 to November 2026. For each one I forecast how the coin's order book depth on Binance would change over the next hour. Depth is the dollar value of orders waiting within 1% of the price.

| What the forecast could see | Squared error | Change from the row it builds on |
|---|---:|---:|
| Nothing (always predict no change) | 0.02699 | |
| Market data | 0.02546 | |
| Market data and kind of notice | 0.02543 | 0.1% better (−0.5% to 0.8%) |
| **The same, plus the words (TF-IDF)** | **0.02548** | **0.2% worse (−1.7% to 1.3%)** |
| The same, plus my keyword rules | 0.02599 | 2.2% worse (−4.8% to −0.0%) |
| The same, plus a sentence encoder | 0.02549 | 0.2% worse (−1.3% to 0.7%) |

The ranges are 95% intervals, where a positive number is an improvement. TF-IDF counts words and gives rare ones more weight. The bold row is the one I chose as the main test beforehand. I had set 2% as the smallest improvement worth having, and its whole interval is below that.

Two side results looked better. Words cut the error of a boosted tree model by 1.8% (0.3% to 3.4%), and they cut the error of a volume forecast by 4.9% (1.3% to 9.0%). I ran nine side comparisons, and neither survives the correction for that (p = 0.17 and 0.08). I'd need new dates to believe them.

## What happens around a notice

![Depth around each kind of notice](figures/depth-path.png)

Each line compares a coin with itself one and two weeks earlier at the same time of day, when there was no notice. The band is a 95% interval.

When Bybit or OKX delisted a coin's futures, its depth on Binance fell by about 7% over the next hour (2% to 13%, 55 groups). In the older data I used to build the models there was no visible drop, so I wouldn't lean on it. The other kinds showed no clear change in depth.

Prices did move more after notices, by about 45% on average. For risk limit changes it was about double. That doesn't mean the notice caused it, because exchanges change limits when a coin is already jumping around.

## Could you trade on it?

No. I imagined an order that costs about 5 bp and waits an hour when the forecast says depth will rise. One basis point (bp) is $1 per $10,000. Adding the words made that order 0.016 bp more expensive. That already ignores the risk of the price moving while you wait.

## How I kept it fair

- I wrote [the protocol](protocol.json) and committed it before opening the test, and ran the test once.
- Exchanges list two times for each notice and they often disagree. I used the later one, and kept only notices where they were within an hour. Then I added 60 seconds. Delays of 0 seconds, 5 minutes and 30 minutes gave the same answer.
- If both exchanges write about the same coin within three days, those notices stay together. They never sit on both sides of a training split, and only the first one counts.
- Coin names, dates and numbers are hidden from the word models, so they can't just remember a coin.
- When I shuffled the words between notices of the same kind, 13.5% of 200 shuffles did at least as well as the real words.

## Run it

The tests are offline and take under a minute.

~~~powershell
python -m pip install -r requirements.txt
python -m pytest -q
~~~

The full study downloads public data and needs no account. The market files take up to an hour.

~~~powershell
python -m pip install -r requirements-encoder.txt --extra-index-url https://download.pytorch.org/whl/cpu
python store.py
python market.py
python study.py dev
python study.py test
python figures.py
~~~

The last test run is saved, so `study.py test` stops if `reports/test.json` is there. Move that file and commit first if you want to repeat it. `python watch.py --minutes 60` logs when notices really appear, which nobody recorded for the past.

I don't publish the notices themselves because the text belongs to the exchanges. [reports/events.jsonl](reports/events.jsonl) has their links, times and hashes.

| File | What's inside |
|---|---|
| [note.md](note.md) | The full research note |
| [review.md](review.md) | Mistakes I found and fixed |
| [store.py](store.py), [watch.py](watch.py) | Collecting notices and every later edit |
| [events.py](events.py) | Finding coins, kinds and copies |
| [features.py](features.py), [models.py](models.py), [study.py](study.py) | Inputs, forecasts and the test |
| [check.py](check.py) | Recomputes depth from the raw files with SQL |

## Limits

- I only had titles and Bybit's short descriptions. The full articles might say more.
- The notices are on Bybit and OKX, but the depth is on Binance.
- I assumed when each notice could be seen. My live logger ran for six minutes and no new notice arrived, so I have no measured delay yet.
- An exchange may have edited a title after posting it. I only see the current version.
- Development had 262 usable groups, which is small for learning from words.

## Development history

The [original commits](https://github.com/Celine9700/exchange-announcements-nlp/commits/ad2f020f9bbb7ebee77b86a37c2a1aa498910089) record the December 2026 study. The [step-by-step history](https://github.com/Celine9700/exchange-announcements-nlp/commits/0306f018f13830e7754162588d407ba9634f9303) reconstructs the announcement parser, text models and depth calculations from that work. The dates in this sequence are illustrative.

<details>
<summary>Browse all 34 changes by date</summary>

| Illustrative date | Change |
| --- | --- |
| [2024-09-10](https://github.com/Celine9700/exchange-announcements-nlp/commit/89ca910ab232c9dca8634bd97a7ffcff66b2dfd8) | Strip contract multipliers from coin tickers |
| [2024-09-11](https://github.com/Celine9700/exchange-announcements-nlp/commit/b52b48337286bca898ab7e9fe34672b4f02b8c7f) | Teach the parser that WBTC isn't W paired with BTC |
| [2024-09-14](https://github.com/Celine9700/exchange-announcements-nlp/commit/4336f7e99019d416ec092489f07882e95376274e) | Sort notices into listings, delistings, risk changes and upgrades |
| [2024-09-19](https://github.com/Celine9700/exchange-announcements-nlp/commit/9104a75abcddc0aa92aabf14d421625b1e1906c3) | Group related notices across exchanges |
| [2024-09-21](https://github.com/Celine9700/exchange-announcements-nlp/commit/bdce2a1ca7f07dc24a207878d8987c4a1abd2719) | Parse the effective time written in the notice |
| [2024-09-24](https://github.com/Celine9700/exchange-announcements-nlp/commit/4b35faed1940cd20d281e3eb793f9e7bb916f638) | Pick up leverage caps and how long until a change takes effect |
| [2024-09-26](https://github.com/Celine9700/exchange-announcements-nlp/commit/7026700d63d667ddb7e3720d172c491d9169c71b) | Mask coin names, dates and numbers before fitting the text model |
| [2024-10-01](https://github.com/Celine9700/exchange-announcements-nlp/commit/8ae9a74f251065bbe2c0165a6c3b1e106ad28d73) | Measure the change in depth over the next hour |
| [2024-10-04](https://github.com/Celine9700/exchange-announcements-nlp/commit/e8e6729f0794838df7afe4b58fa89bc4bb28f789) | Compare the weighted ridge fit with scikit-learn |
| [2024-10-07](https://github.com/Celine9700/exchange-announcements-nlp/commit/4b6eca5ede80047f9cf775e8a4d4593d8d11a787) | Build the TF-IDF vocabulary from training notices only |
| [2024-10-10](https://github.com/Celine9700/exchange-announcements-nlp/commit/d74255390610c85666eda39f596bf616e1604e9e) | Fit the same forecast with and without the announcement text |
| [2024-10-12](https://github.com/Celine9700/exchange-announcements-nlp/commit/0b20350616a6c2d75f26d5e1a499e73288de7e97) | Try boosted trees on the same features |
| [2024-10-16](https://github.com/Celine9700/exchange-announcements-nlp/commit/ed09817f80c7e90b9af232acacb57cc265f69711) | Give each group of notices one vote |
| [2024-10-21](https://github.com/Celine9700/exchange-announcements-nlp/commit/7a9ffe52ccc8ac3c259e8d9cceda0c79e9ab38fb) | Refit on completed groups before forecasting each period |
| [2024-10-24](https://github.com/Celine9700/exchange-announcements-nlp/commit/c991e0defaea69458729f06635a0a97702744e0f) | Bootstrap forecast errors in seven-day blocks |
| [2024-10-25](https://github.com/Celine9700/exchange-announcements-nlp/commit/e15d2a25e468caf7120532958673b1cd4d697a36) | Test the Holm adjustment with three p-values |
| [2024-10-30](https://github.com/Celine9700/exchange-announcements-nlp/commit/dc7da94493c2c089e694b5041a9ba5bb04a20d21) | Compare each event with quiet hours for the same coin |
| [2024-11-02](https://github.com/Celine9700/exchange-announcements-nlp/commit/a4200cc42512893bfa2d7746dfbe940e9ef0ad83) | Run a placebo check one week before the news |
| [2024-11-05](https://github.com/Celine9700/exchange-announcements-nlp/commit/f15311232d5b561522ea8a45294ae9e92a2858fe) | Use the later of Bybit's two timestamps |
| [2024-11-07](https://github.com/Celine9700/exchange-announcements-nlp/commit/23e3d09936b66f5a96d7c3c371f948b60523e324) | Save each edit alongside the original announcement |
| [2024-11-11](https://github.com/Celine9700/exchange-announcements-nlp/commit/608670c1ba798cb7376c228b9efb60263a364798) | Index the Binance depth archive by symbol and day |
| [2024-11-14](https://github.com/Celine9700/exchange-announcements-nlp/commit/a00248bacb386e9bcbb330590329e8eae5d4ec89) | Skip coins with missing depth files around the event |
| [2024-11-16](https://github.com/Celine9700/exchange-announcements-nlp/commit/07d900d7cb41622e4d1ded6dc08e49b942741822) | Classify the earliest saved version of each notice |
| [2024-11-19](https://github.com/Celine9700/exchange-announcements-nlp/commit/6bf7a6abb514bd50f45e659df0eb8cc7938c0678) | Verify the SHA-256 digest before unzipping each CSV |
| [2024-11-22](https://github.com/Celine9700/exchange-announcements-nlp/commit/431a15c54e7fe20ec97745e33d63371efb5526d6) | Average two-sided depth within 1% of the midpoint by minute |
| [2024-11-26](https://github.com/Celine9700/exchange-announcements-nlp/commit/8463c4d4b54d417befdd760e1d42bd3b59aaee77) | Store candles and depth together in daily NumPy arrays |
| [2024-11-29](https://github.com/Celine9700/exchange-announcements-nlp/commit/39d23e8f6bbd4ceb0305e06231aadc9fb0fee3cd) | Match each event to the same hour one and two weeks earlier |
| [2024-12-03](https://github.com/Celine9700/exchange-announcements-nlp/commit/8f64a9d4d42f8553a339deb0b940e0151a1ac355) | Read 25 hours of market history across daily file boundaries |
| [2024-12-06](https://github.com/Celine9700/exchange-announcements-nlp/commit/50b2c392af217e1ad3362990433833ea4e54111a) | Test that changing future prices leaves the inputs alone |
| [2024-12-10](https://github.com/Celine9700/exchange-announcements-nlp/commit/b3f6091d35d53e06b5b9dd1d5ddfe2e8ff56619e) | Recalculate depth changes from the raw CSVs in DuckDB |
| [2024-12-11](https://github.com/Celine9700/exchange-announcements-nlp/commit/1b2c8e4ea154d39af5825f41a528190afbbcbd52) | Drop groups that straddle the test boundary |
| [2024-12-14](https://github.com/Celine9700/exchange-announcements-nlp/commit/f682c2043f4060f27aebe9ae9f32040e78678d9d) | Join masked text to market features and count incomplete rows |
| [2024-12-18](https://github.com/Celine9700/exchange-announcements-nlp/commit/82480ae4fae400566794c8467ce3c6f9e02da686) | Swap texts between notices of the same type and period |
| [2024-12-21](https://github.com/Celine9700/exchange-announcements-nlp/commit/0306f018f13830e7754162588d407ba9634f9303) | Track depth in ten-minute intervals around each announcement |

</details>

## License

Copyright 2026 Celine Sana. The [Apache License 2.0](LICENSE) covers the original source code, tests and build scripts, subject to the exclusions below. See [NOTICE](NOTICE) for attribution.

The Apache license excludes documentation, reports, figures, data and third-party material. Third-party materials remain subject to their own terms.

Celine Sana
