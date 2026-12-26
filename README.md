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

## License

Copyright 2026 Celine Sana. The [Apache License 2.0](LICENSE) covers the original source code, tests and build scripts, subject to the exclusions below. See [NOTICE](NOTICE) for attribution.

The Apache license excludes documentation, reports, figures, data and third-party material. Third-party materials remain subject to their own terms.

Celine Sana
