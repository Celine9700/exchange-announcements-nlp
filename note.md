# Research note: exchange announcements and next-hour depth

## Question

Does the text of an exchange announcement improve a forecast of the next hour's change in a coin's order book depth, beyond market data and the kind of announcement?

## Data

**Announcements.** I collected 9,354 Bybit and 3,381 OKX notices from their public endpoints on 25 December 2026. Bybit gives a title and a short description. OKX gives only a title. Every distinct text is a row in DuckDB with its hash and the time my collector first received it. A later edit adds a row and leaves the first one alone.

**Which time to trust.** Bybit lists `publishTime` and `dateTimestamp`. OKX lists `pTime` and `businessPTime`. Neither API says exactly what they mean, so I looked at how they behave.

- Since March 2024, Bybit's `publishTime` is the later one 84% of the time, by a median of 11 minutes. It looks like the moment the page went live, or went live again after an edit. `dateTimestamp` looks like the date shown to readers.
- About 120 Bybit notices have a `dateTimestamp` close to eight hours after `publishTime`, which looks like a time zone slip.
- Bybit notices before March 2024 mostly have no `publishTime`.
- About a thousand old OKX notices were loaded on 3 March 2023 with a `pTime` years after the original date.

I use the later time. The main sample needs both times and at most an hour between them, which removes the slips, the bulk load and most republished pages. On development data, trading volume did not jump at the earlier time when the two differed by 5 to 60 minutes, so I found no sign that the later time misses the news.

**Coins.** Rules look for a ticker next to a quote currency, in brackets, or in a list. To score them, I used 400 labelled notices. The labels were checked against the title by rule and reading, and nobody made a second independent set. The first 200 were used to fix the rules. On the second 200, the rules found 120 of 127 coins and named no wrong ones (precision 100%, recall 94.5%). The misses are mostly notices that use a project's name without its ticker, such as Optimism.

**Market data.** Binance `bookDepth` files give depth within 1% of the price about every 30 seconds. I checked every file against its published checksum. A coin must have traded on Binance for two days before the notice. I left out bitcoin, ether, USDC and tokenised shares.

**Groups.** Notices that share a coin within 72 hours are chained into one group. Only the first notice for a coin and family of events counts.

| | Development | Test |
|---|---:|---:|
| Dates | April 2023 to June 2025 | July 2025 to November 2026 |
| Groups | 262 | 510 |
| Coin events | 290 | 641 |
| Control hours available | 492 | 1,168 |

## Method

The decision is made at the first whole minute at least 60 seconds after the notice. The target is the average log depth in the next 60 minutes minus the average in the 60 minutes before, less the same change averaged over bitcoin and ether.

All models are ridge regressions fitted on events and control hours together. A control is the same coin at the same time of day, 7 or 14 days earlier, with no notice nearby. Controls teach the model how depth normally drifts back to its average.

1. **Market:** 20 inputs, such as depth against its daily average, volatility, volume, returns and time of day.
2. **Kind:** adds six kinds of notice, the exchange and the number of coins.
3. **Text:** adds one of three things. Keyword rules (23 inputs), TF-IDF reduced to 20 columns, or embeddings from `all-MiniLM-L6-v2` reduced to 8 columns.

The word models learn their vocabulary and reduced columns from training notices only. The encoder was published in 2021, before any of these notices, and was trained on general web text, so it can't know what happened but may not know the jargon either. I also tried small boosted trees with and without the words.

I chose the settings on four development quarters. In the test, models were refitted each month on groups that had already ended. Intervals resample seven-day blocks of groups.

## Results

**Development.** No text model beat the kind model. Every one of them did best with the strongest penalty I tried, which is the data asking for less text. TF-IDF came closest, so it became the main test.

**Test.** TF-IDF made the squared error 0.22% worse, with an interval from 1.69% worse to 1.27% better (p = 0.77).

| Side comparison | Improvement | 95% interval | p | Corrected p |
|---|---:|---:|---:|---:|
| Kind over market | 0.14% | −0.48 to 0.83 | 0.67 | 1.00 |
| Market over average | 5.67% | −0.01 to 11.35 | 0.050 | 0.32 |
| Keywords over kind | −2.23% | −4.76 to −0.04 | 0.045 | 0.32 |
| Embeddings over kind | −0.25% | −1.27 to 0.72 | 0.62 | 1.00 |
| Trees: words over kind | 1.82% | 0.27 to 3.39 | 0.021 | 0.17 |
| Volatility: words over kind | 0.06% | −2.56 to 2.49 | 0.94 | 1.00 |
| Volume: words over kind | 4.87% | 1.31 to 8.97 | 0.008 | 0.08 |
| Absolute return: words over kind | −0.12% | −1.89 to 0.79 | 0.77 | 1.00 |
| Return: words over kind | −0.48% | −3.40 to 0.87 | 0.55 | 1.00 |

![Improvement from adding text](figures/text-gain.png)

**Power.** From the development spread I expected to detect a gain of 1.9% four times out of five. The standard error came out at 0.75%, so the real figure is about 2.1%. A useful gain of 2% would probably have shown up. A gain of half a percent would not.

**Placebos.** With words shuffled between notices of the same kind, the average change was −1.0%, and 13.5% of shuffles did at least as well as the real words. With every notice moved a week early, the change was −1.3% (−3.5 to 0.5).

**Robustness.** The answer held with the model frozen in June 2025 (−0.1%), with unclear times included (−0.7%), without notices that say completed, resumed or updated (−0.3%), and with delays of 0 s, 5 min and 30 min (−0.2%, −0.0% and −0.4%). Of the 55 test events with a written start time, none had already started when the notice came out.

**Event study.** After a futures delisting, depth fell 7.6 log points more than in control hours (1.9 to 13.9, 55 groups). In development the same figure was 0.2 (4.8 up to 5.3 down, 24 groups). I looked at six kinds and didn't correct for that. Volatility was 37 log points higher across all notices (30 to 45).

**What the words did.** In a last fit on all the data, the words tied to more depth were lists of coins, OKX's dollar-settled contracts and funding intervals. Words tied to less depth were single perpetual contracts and open interest caps. The weights are tiny, about 0.01 to 0.03 in log depth. Some examples of where words changed the forecast most:

| Notice, in my words | Kind only | With words | What happened |
|---|---:|---:|---:|
| OKX adds dated futures on ether and solana, June 2026 | −7.2 | −2.6 | −8.4 |
| Bybit lists a HEMI perpetual, September 2025 | −5.7 | −10.4 | +13.5 |
| Bybit lists a Q perpetual, September 2025 | +1.3 | −3.1 | +6.6 |
| Bybit changes the open interest cap on Q, January 2026 | +1.5 | −3.4 | +2.7 |

Numbers are 100 × log depth. The words made all four worse. I picked these for the size of the change, so they aren't typical.

**Use.** An order of 10% of one side's depth costs about 5 bp on a flat book. Waiting an hour whenever depth is forecast to rise cost 4.975 bp with the kind model and 4.991 bp with the words. That is 0.016 bp worse (0.000 to 0.032), and I needed a 0.25 bp saving.

## What could be wrong

- Titles are short and formulaic. Once you know the kind, there may be little left to read. Full articles could differ.
- Depth on Binance may react less than depth on the exchange that posted the notice.
- The later of two times may still be wrong. If news was visible earlier, part of the reaction sits in the hour before.
- Titles may have been edited. I can only see the current text for past notices.
- Two exchanges can use one ticker for different coins. I didn't check every coin's identity.
- Coin names are hidden, but a project's name sometimes stays in the text.
- I knew the development result when I chose TF-IDF, so the development comparison is optimistic. The test isn't affected.

## Decision

I would not add the text to a liquidity forecast. I'd keep the kind of notice as a flag for people, mainly for futures delistings, and leave the watcher running to learn the real delays. The volume result is the one I would test again, on dates after November 2026.

Celine Sana
