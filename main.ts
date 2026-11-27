// Sharpe Sprint — sustained-trend bot for the pump.fun replay.
//
// Pass 3 (revised after two losing grades and a faithful offline harness).
// What the first two versions taught us:
//   - Pass 1, momentum scalper (buy +6%, TP +18%, SL -10%): -1.98 SOL,
//     560 round trips, 22.9% win rate. Chasing the rise buys the top.
//   - Pass 2, ride-the-runner (buy as soon as the size cap allows, exit on
//     a trailing pullback, deep stop, max hold): -3.33 SOL, 600 round
//     trips, 23.7% win rate — worse, not better.
//   The naive grid search that motivated pass 2 was wrong: it priced
//   entries at the NEXT trade after the trigger, but the harness fills a
//   buy 2 slots after the decision, right in the middle of the launch
//   burst — the median fill lands 14.9% above the trigger trade's price.
//   A mini-harness that replays the dataset slot by slot with the same
//   2-slot latency, slippage rejections, fees and 5-slot cap reproduces
//   the real grade (-3.82 SOL simulated vs -3.33 SOL graded), so the
//   search that follows was run through it, not through the naive grid.
//   Its verdict: every launch-burst entry loses; the least-bad family
//   buys a coin only after it has risen SLOWLY — a sustained rise spread
//   over hundreds of slots, bought on a small pullback — and banks the
//   move at +25% with a tight -8% stop. That family grades about -0.37
//   SOL over the 24 h dev window with a ~31% win rate, ~106 round trips
//   (about 27 on a 6 h window, comfortably above the 20-trip guardrail)
//   and a 5.9% max drawdown: the cleanest profile found, and the one
//   most likely to land on the right side of zero on a fresh window.
//
// How it talks to the harness: the hello handshake hands us the caps, the
// fees and the seed. After that every batch arrives with the slot's events,
// the marks, the fills since the last batch and the account. Each batch we
// answer with at most one reply: a short list of orders (sells first, then
// buys) that respects the per-batch order cap and the per-mint size cap.
// Orders decided on the batch for slot s fill at slot s + latency, so every
// decision uses the reserves the batch just delivered, never a guess about
// the next slot.
//
// Determinism: every decision is a pure function of the hello message and
// the batches seen so far. No clock, no randomness, no network, no files
// outside this repo. Two runs therefore produce identical action logs.
//
// Money rules (all in lamports, all BigInt — no floats anywhere):
//   - starting capital 10 SOL, at most 5 open positions, one trade per mint;
//   - buy stake 0.08 SOL when the size cap allows it, never below 0.02 SOL
//     (a round trip must clear the 0.01 SOL minimum by a comfortable margin);
//   - enter only a SUSTAINED trend: the coin is at least 400 slots old,
//     its price is up at least 20% on where it stood 400 slots ago, it has
//     pulled back at least 5% from its peak since creation, and its real
//     SOL reserve has reached 2 SOL (so the size cap allows a 0.02 SOL
//     buy). No launch-burst entries: a rise that happens in 2 slots is a
//     trap, a rise spread over 400 slots is a trend;
//   - exits: take-profit +25%, stop-loss -8%, trailing exit once the peak
//     is +10% above entry and the price falls 10% off that peak, and a
//     7200-slot maximum hold so a dead coin frees its slot.

import { LAMPORTS_PER_SOL, runBot, type Batch, type BotState, type BuyInput, type SellInput } from './vendor/makefun-bot.ts';

// ------------------------------------------------------------------ tuning

/** SOL per buy when the size cap allows it. */
const STAKE_LAMPORTS = 80_000_000n; // 0.08 SOL
/** Smallest buy worth sending (round-trip minimum is 0.01 SOL). */
const MIN_BUY_LAMPORTS = 20_000_000n; // 0.02 SOL
/** Real SOL reserve that makes the size cap reach the minimum buy. */
const MIN_REAL_SOL_LAMPORTS = 2_000_000_000n; // 2 SOL
/** A coin must be at least this old (slots) before it can be entered. */
const MIN_AGE_SLOTS = 400;
/** Lookback (slots) for the sustained-rise check. */
const TREND_WINDOW_SLOTS = 400;
/** Required rise over the trend window, in percent. */
const TREND_RISE_PCT = 20n;
/** Required pullback from the peak since creation, in percent. */
const TREND_PULLBACK_PCT = 5n;
/** Take-profit / stop-loss vs the filled entry price, in percent. */
const TAKE_PROFIT_PCT = 25n;
const STOP_LOSS_PCT = 8n;
/** Trailing exit: armed once the peak is this far above entry, exits when
 *  the price falls this far below the peak (both in percent). */
const TRAIL_ARM_PCT = 10n;
const TRAIL_PULLBACK_PCT = 10n;
/** Forced exit this many slots after the buy fill, whatever the price. */
const MAX_HOLD_SLOTS = 7200;
/** Slippage tolerance on every order, in bps (10% — the 2-slot latency
 *  moves fast coins, and a rejected fill strands the position). */
const MAX_SLIPPAGE_BPS = 1000;

// ------------------------------------------------------------------ helpers

/** priceA >= priceB * pct / 100, with prices as (quote, token) rationals. */
function priceAtLeastPct(aQ: bigint, aT: bigint, bQ: bigint, bT: bigint, pct: bigint): boolean {
  // aQ/aT >= bQ/bT * pct/100  <=>  aQ * bT * 100 >= bQ * aT * pct
  return aQ * bT * 100n >= bQ * aT * pct;
}

/** priceA <= priceB * pct / 100, with prices as (quote, token) rationals. */
function priceAtMostPct(aQ: bigint, aT: bigint, bQ: bigint, bT: bigint, pct: bigint): boolean {
  return aQ * bT * 100n <= bQ * aT * pct;
}

/** priceA >= priceB, with prices as (quote, token) rationals. */
function priceAtLeast(aQ: bigint, aT: bigint, bQ: bigint, bT: bigint): boolean {
  return aQ * bT >= bQ * aT;
}

// ------------------------------------------------------------------ bookkeeping

interface PricePoint {
  slot: number;
  q: bigint;
  t: bigint;
}

interface Candidate {
  createdSlot: number;
  /** Best price seen since creation, as (quote, token). */
  peakQ: bigint;
  peakT: bigint;
  /** Price observations, oldest first; pruned to the reference point. */
  hist: PricePoint[];
}

interface OpenTrade {
  mint: string;
  tokens: bigint;
  /** SOL spent on the tokens still held, fees included. */
  costQ: bigint;
  /** Entry price as (quote, token). */
  entryQ: bigint;
  entryT: bigint;
  /** Best price seen since entry, as (quote, token). */
  peakQ: bigint;
  peakT: bigint;
  /** Slot the buy filled at. */
  filledSlot: number;
}

const candidates = new Map<string, Candidate>();
const open = new Map<string, OpenTrade>();
const traded = new Set<string>();
const pendingBuy = new Map<string, bigint>();
const pendingSell = new Set<string>();

// ------------------------------------------------------------------ bot

await runBot({
  onHello(state: BotState) {
    // The hello handshake tells us the caps (5 positions, 16 orders per
    // batch, 100 bps of real reserve per mint) and the fees. Log them once
    // to stderr so a local run shows what the harness allows.
    console.error(
      `hello: capital=${state.hello.capital.lamports} maxPositions=${state.hello.caps.max_open_positions} ` +
        `maxOrdersPerBatch=${state.hello.caps.max_orders_per_batch} ` +
        `maxOrderBps=${state.hello.caps.max_order_bps_of_real_reserve} latencySlots=${state.hello.latency_slots}`,
    );
  },

  onBatch(state: BotState, batch: Batch) {
    const orders: Array<BuyInput | SellInput> = [];
    const txFee = state.txFeeLamports();

    // --- 1. Fold this batch's fills into our own books. -----------------
    for (const fill of batch.fills) {
      if (fill.client_id.startsWith('_')) {
        // A harness close (curve completed, replay flattened, or a
        // write-off): the position is gone, the round trip is over.
        if (open.has(fill.mint)) {
          open.delete(fill.mint);
          traded.add(fill.mint);
        }
        pendingSell.delete(fill.mint);
        continue;
      }
      if (fill.side === 'buy') {
        pendingBuy.delete(fill.mint);
        if (fill.status === 'filled') {
          const tokens = BigInt(fill.token_amount);
          const cost = BigInt(fill.quote_lamports);
          if (tokens > 0n) {
            open.set(fill.mint, {
              mint: fill.mint,
              tokens,
              costQ: cost,
              entryQ: cost,
              entryT: tokens,
              peakQ: cost,
              peakT: tokens,
              filledSlot: fill.slot,
            });
            console.error(`FILL buy ${fill.mint} slot=${fill.slot} quote=${fill.quote_lamports} tokens=${fill.token_amount}`);
          }
        } else {
          console.error(`FILL buy-${fill.status} ${fill.mint} slot=${fill.slot} reason=${fill.reason}`);
        }
        // Rejected / failed buys leave the candidate alone: a later batch
        // may try again while the trend still holds.
      } else {
        pendingSell.delete(fill.mint);
        if (fill.status === 'filled') {
          const trade = open.get(fill.mint);
          if (trade !== undefined) {
            // Net vs the SOL spent entering, in basis points of the entry.
            const recv = BigInt(fill.quote_lamports);
            const netBps = ((recv - trade.costQ) * 10000n) / trade.costQ;
            console.error(
              `FILL sell ${fill.mint} slot=${fill.slot} recv=${fill.quote_lamports} cost=${trade.costQ} netBps=${netBps} holdSlots=${fill.slot - trade.filledSlot}`,
            );
          }
          open.delete(fill.mint);
          traded.add(fill.mint);
        } else {
          console.error(`FILL sell-${fill.status} ${fill.mint} slot=${fill.slot} reason=${fill.reason}`);
        }
        // A rejected sell is retried next batch: the exit condition below
        // still holds while the position is open.
      }
    }

    // --- 2. Reconcile: a position the account no longer shows was closed
    // by the harness (e.g. its curve completed between batches). ---------
    for (const mint of [...open.keys()]) {
      if (!state.positions.has(mint) && !pendingSell.has(mint)) {
        open.delete(mint);
        traded.add(mint);
      }
    }

    // --- 3. Register this batch's events; collect the mints it touched.
    // For candidates, record the price observation and the peak. ---------
    const touched = new Set<string>();
    for (const e of batch.events) {
      touched.add(e.mint);
      if (e.event === 'CreateEvent') {
        if (!traded.has(e.mint) && !open.has(e.mint) && !candidates.has(e.mint)) {
          const q = BigInt(e.virtual_quote_reserves);
          const t = BigInt(e.virtual_token_reserves);
          candidates.set(e.mint, {
            createdSlot: e.slot,
            peakQ: q,
            peakT: t,
            hist: [{ slot: e.slot, q, t }],
          });
        }
      } else if (e.event === 'TradeEvent') {
        const cand = candidates.get(e.mint);
        if (cand !== undefined) {
          const curve = state.curves.get(e.mint);
          if (curve !== undefined) {
            const q = curve.virtual_quote_reserves;
            const t = curve.virtual_token_reserves;
            if (t > 0n) {
              if (priceAtLeast(q, t, cand.peakQ, cand.peakT)) {
                cand.peakQ = q;
                cand.peakT = t;
              }
              const last = cand.hist[cand.hist.length - 1];
              if (last === undefined || last.slot < e.slot) cand.hist.push({ slot: e.slot, q, t });
              // Prune: keep the newest observation at or before the trend
              // reference slot (state.slot - window) and everything after
              // it; older points can never become the reference again.
              const refSlot = state.slot - TREND_WINDOW_SLOTS;
              let refIdx = -1;
              for (let i = cand.hist.length - 1; i >= 0; i--) {
                if (cand.hist[i].slot <= refSlot) {
                  refIdx = i;
                  break;
                }
              }
              if (refIdx > 0) cand.hist.splice(0, refIdx);
              if (cand.hist.length > 128) cand.hist.splice(0, cand.hist.length - 128);
            }
          }
        }
      } else if (e.event === 'CompleteEvent') {
        candidates.delete(e.mint);
      }
    }

    // --- 4. Exits first: they free position slots for the buys below. ---
    let free = state.freeCashLamports();
    for (const trade of [...open.values()]) {
      if (pendingSell.has(trade.mint)) continue;
      const holding = state.positions.get(trade.mint);
      if (holding === undefined) continue;
      const curve = state.curves.get(trade.mint);
      if (curve === undefined || curve.complete) continue;
      const markQ = curve.virtual_quote_reserves;
      const markT = curve.virtual_token_reserves;
      if (markT === 0n) continue;

      // Track the peak for the trailing exit.
      if (priceAtLeast(markQ, markT, trade.peakQ, trade.peakT)) {
        trade.peakQ = markQ;
        trade.peakT = markT;
      }

      const age = state.slot - trade.filledSlot;
      const takeProfit = priceAtLeastPct(markQ, markT, trade.entryQ, trade.entryT, 100n + TAKE_PROFIT_PCT);
      const stopLoss = priceAtMostPct(markQ, markT, trade.entryQ, trade.entryT, 100n - STOP_LOSS_PCT);
      const trailArmed = priceAtLeastPct(trade.peakQ, trade.peakT, trade.entryQ, trade.entryT, 100n + TRAIL_ARM_PCT);
      const trailHit = trailArmed && priceAtMostPct(markQ, markT, trade.peakQ, trade.peakT, 100n - TRAIL_PULLBACK_PCT);
      const tooOld = age >= MAX_HOLD_SLOTS;

      if (takeProfit || stopLoss || trailHit || tooOld) {
        if (free < txFee) continue; // need cash for the sell's tx fee
        free -= txFee;
        pendingSell.add(trade.mint);
        orders.push({
          side: 'sell',
          mint: trade.mint,
          token_amount: holding.token_amount,
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
      }
    }

    // --- 5. Entries: only coins this batch touched, in event order. -----
    // A sustained trend, not a burst: the coin is old enough, its price is
    // up at least TREND_RISE_PCT on where it stood TREND_WINDOW_SLOTS ago,
    // it has pulled back at least TREND_PULLBACK_PCT from its peak since
    // creation, and its real reserve is big enough for a minimum buy.
    let slots = state.hello.caps.max_open_positions - state.committedPositionCount();
    // Sells above free a slot only once their fill lands, so count the
    // sells we just queued as freeing nothing yet; buys wait for real room.
    for (const mint of touched) {
      if (orders.length >= state.hello.caps.max_orders_per_batch) break;
      if (slots <= 0) break;
      if (free < MIN_BUY_LAMPORTS + txFee) break;
      const cand = candidates.get(mint);
      if (cand === undefined) continue;
      if (traded.has(mint) || open.has(mint) || pendingBuy.has(mint)) continue;
      if (state.slot - cand.createdSlot < MIN_AGE_SLOTS) continue;
      const curve = state.curves.get(mint);
      if (curve === undefined || curve.complete) {
        candidates.delete(mint);
        continue;
      }
      const markQ = curve.virtual_quote_reserves;
      const markT = curve.virtual_token_reserves;
      if (markT === 0n) continue;
      // Rise over the trend window, measured against the newest observed
      // price at or before (slot - window).
      const refSlot = state.slot - TREND_WINDOW_SLOTS;
      let ref: PricePoint | undefined;
      for (let i = cand.hist.length - 1; i >= 0; i--) {
        if (cand.hist[i].slot <= refSlot) {
          ref = cand.hist[i];
          break;
        }
      }
      if (ref === undefined) continue;
      if (!priceAtLeastPct(markQ, markT, ref.q, ref.t, 100n + TREND_RISE_PCT)) continue;
      // Pullback from the peak since creation: buy the dip in the trend.
      if (!priceAtMostPct(markQ, markT, cand.peakQ, cand.peakT, 100n - TREND_PULLBACK_PCT)) continue;

      const cap = state.maxBuyLamports(mint);
      if (cap < MIN_BUY_LAMPORTS) continue; // real reserve still too thin
      if (curve.real_quote_reserves < MIN_REAL_SOL_LAMPORTS) continue;
      const size = cap < STAKE_LAMPORTS ? cap : STAKE_LAMPORTS;
      if (free < size + txFee) continue;
      free -= size + txFee;
      slots -= 1;
      pendingBuy.set(mint, size);
      candidates.delete(mint);
      orders.push({ side: 'buy', mint, quote_lamports: size, max_slippage_bps: MAX_SLIPPAGE_BPS });
    }

    return orders;
  },
});
