//! Local-side accounting of partial fills.
//!
//! Every execution the exchange makes must reach the local state (`position`, `fee`,
//! `num_trades`, `trading_volume`, `trading_value`) exactly once: each level an aggressive order
//! takes, each queue fill of a resting order, and the executions of an IOC whose remainder
//! expires. Acknowledgements that repeat an earlier execution (cancel, modify, a rejected
//! request) must not be applied again.
//!
//! The book in every test: bids 4 @ 100 and 4 @ 99, asks 4 @ 101 and 4 @ 102, tick and lot 1.

use hftbacktest::{
    backtest::{
        Backtest,
        BacktestError,
        DataSource,
        ExchangeKind,
        L2AssetBuilder,
        assettype::LinearAsset,
        data::Data,
        models::{CommonFees, ConstantLatency, RiskAdverseQueueModel, TradingValueFeeModel},
    },
    depth::HashMapMarketDepth,
    prelude::*,
};

const MAKER_FEE: f64 = 0.0005;
const TAKER_FEE: f64 = 0.001;
const END_TS: i64 = 1_000_000;

fn event(kind: u64, side: u64, ts: i64, px: f64, qty: f64) -> Event {
    Event {
        ev: EXCH_EVENT | LOCAL_EVENT | kind | side,
        exch_ts: ts,
        local_ts: ts,
        px,
        qty,
        order_id: 0,
        ival: 0,
        fval: 0.0,
    }
}

/// A sell-initiated trade, which fills resting buy orders.
fn sell_trade(ts: i64, px: f64, qty: f64) -> Event {
    event(TRADE_EVENT, SELL_EVENT, ts, px, qty)
}

/// The book, then `extra`, then an event at `END_TS` so the data outlasts every test.
fn events(extra: &[Event]) -> Vec<Event> {
    let mut ev = vec![
        event(DEPTH_EVENT, BUY_EVENT, 1, 100.0, 4.0),
        event(DEPTH_EVENT, BUY_EVENT, 2, 99.0, 4.0),
        event(DEPTH_EVENT, SELL_EVENT, 3, 101.0, 4.0),
        event(DEPTH_EVENT, SELL_EVENT, 4, 102.0, 4.0),
    ];
    ev.extend_from_slice(extra);
    ev.push(event(DEPTH_EVENT, BUY_EVENT, END_TS, 100.0, 4.0));
    ev
}

fn backtest(
    extra: &[Event],
    exchange: ExchangeKind,
    entry_latency: i64,
    response_latency: i64,
) -> Backtest<HashMapMarketDepth> {
    let mut hbt = Backtest::builder()
        .add_asset(
            L2AssetBuilder::default()
                .data(vec![DataSource::Data(Data::from_data(&events(extra)))])
                .latency_model(ConstantLatency::new(entry_latency, response_latency))
                .asset_type(LinearAsset::new(1.0))
                .fee_model(TradingValueFeeModel::new(CommonFees::new(
                    MAKER_FEE, TAKER_FEE,
                )))
                .queue_model(RiskAdverseQueueModel::new())
                .exchange(exchange)
                .depth(|| HashMapMarketDepth::new(1.0, 1.0))
                .build()
                .unwrap(),
        )
        .build()
        .unwrap();
    elapse_to(&mut hbt, 10).unwrap();
    hbt
}

fn partial(extra: &[Event]) -> Backtest<HashMapMarketDepth> {
    backtest(extra, ExchangeKind::PartialFillExchange, 0, 0)
}

fn elapse_to(hbt: &mut Backtest<HashMapMarketDepth>, ts: i64) -> Result<(), BacktestError> {
    // The clock reads `i64::MAX` until the first `elapse` sets it from the first event.
    if hbt.current_timestamp() == i64::MAX {
        hbt.elapse(0)?;
    }
    let now = hbt.current_timestamp();
    hbt.elapse(ts - now)?;
    Ok(())
}

/// Asserts the local state: position, executions, traded volume and value, and the fee on it.
fn assert_state(
    hbt: &Backtest<HashMapMarketDepth>,
    position: f64,
    num_trades: i64,
    volume: f64,
    taker_value: f64,
    maker_value: f64,
) {
    let sv = hbt.state_values(0);
    assert_eq!(hbt.position(0), position, "position");
    assert_eq!(sv.num_trades, num_trades, "num_trades");
    assert_eq!(sv.trading_volume, volume, "trading_volume");
    assert_eq!(sv.trading_value, taker_value + maker_value, "trading_value");
    let fee = taker_value * TAKER_FEE + maker_value * MAKER_FEE;
    assert!((sv.fee - fee).abs() < 1e-9, "fee {} != {fee}", sv.fee);
}

/// Asserts the final order fields: status, last execution, and remaining quantity.
fn assert_order(
    hbt: &Backtest<HashMapMarketDepth>,
    order_id: OrderId,
    status: Status,
    exec_qty: f64,
    exec_price: f64,
    leaves_qty: f64,
) {
    let order = hbt.orders(0).get(&order_id).expect("order");
    assert_eq!(order.status, status, "status");
    assert_eq!(order.exec_qty, exec_qty, "exec_qty");
    assert_eq!(order.exec_price(), exec_price, "exec_price");
    assert_eq!(order.leaves_qty, leaves_qty, "leaves_qty");
}

// --- aggressive orders: one response per execution -------------------------------------------

#[test]
fn ioc_across_two_levels_with_remainder_expiring_applies_both_levels() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 102.0, 10.0, TimeInForce::IOC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 8.0, 2, 8.0, 404.0 + 408.0, 0.0);
    assert_order(&hbt, 1, Status::Expired, 4.0, 102.0, 2.0);
}

#[test]
fn ioc_filled_across_two_levels_applies_both_levels() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 102.0, 8.0, TimeInForce::IOC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 8.0, 2, 8.0, 812.0, 0.0);
    assert_order(&hbt, 1, Status::Filled, 4.0, 102.0, 0.0);
}

#[test]
fn ioc_at_one_level_with_remainder_expiring_applies_the_execution() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 101.0, 6.0, TimeInForce::IOC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 4.0, 1, 4.0, 404.0, 0.0);
    assert_order(&hbt, 1, Status::Expired, 4.0, 101.0, 2.0);
}

#[test]
fn ioc_filled_at_one_level_applies_the_execution() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 102.0, 3.0, TimeInForce::IOC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 3.0, 1, 3.0, 303.0, 0.0);
    assert_order(&hbt, 1, Status::Filled, 3.0, 101.0, 0.0);
}

#[test]
fn sell_ioc_across_two_levels_with_remainder_expiring_applies_both_levels() {
    let mut hbt = partial(&[]);
    hbt.submit_sell_order(0, 1, 99.0, 10.0, TimeInForce::IOC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, -8.0, 2, 8.0, 400.0 + 396.0, 0.0);
    assert_order(&hbt, 1, Status::Expired, 4.0, 99.0, 2.0);
}

#[test]
fn ioc_that_does_not_execute_applies_nothing() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 100.0, 5.0, TimeInForce::IOC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 0.0, 0, 0.0, 0.0, 0.0);
    assert_order(&hbt, 1, Status::Expired, 0.0, 0.0, 5.0);
}

#[test]
fn fok_across_two_levels_applies_both_levels() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 102.0, 8.0, TimeInForce::FOK, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 8.0, 2, 8.0, 812.0, 0.0);
    assert_order(&hbt, 1, Status::Filled, 4.0, 102.0, 0.0);
}

/// A crossing GTC takes the levels below its price and fills the rest at its own price
/// (upstream's model: it cannot rest on the far side of a replayed book).
#[test]
fn crossing_gtc_applies_each_level_and_the_remainder() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 102.0, 6.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 6.0, 2, 6.0, 404.0 + 204.0, 0.0);
    assert_order(&hbt, 1, Status::Filled, 2.0, 102.0, 0.0);
}

#[test]
fn market_order_across_two_levels_applies_both_levels() {
    let mut hbt = partial(&[]);
    hbt.submit_buy_order(0, 1, 0.0, 6.0, TimeInForce::GTC, OrdType::Market, true)
        .unwrap();
    assert_state(&hbt, 6.0, 2, 6.0, 404.0 + 204.0, 0.0);
    assert_order(&hbt, 1, Status::Filled, 2.0, 102.0, 0.0);
}

// --- resting orders: queue fills ---------------------------------------------------------------
//
// A GTC buy of 20 @ 100 rests behind the 4 already at 100. Under `RiskAdverseQueueModel` a sell
// trade of q at 100 fills max(q - ahead, 0), and nothing is ahead after the first fill.

#[test]
fn resting_order_partial_fill_is_applied() {
    let mut hbt = partial(&[sell_trade(1_000, 100.0, 9.0)]);
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    elapse_to(&mut hbt, 2_000).unwrap();
    assert_state(&hbt, 5.0, 1, 5.0, 0.0, 500.0);
    assert_order(&hbt, 1, Status::PartiallyFilled, 5.0, 100.0, 15.0);
}

#[test]
fn resting_order_partial_fills_accumulate() {
    let mut hbt = partial(&[
        sell_trade(1_000, 100.0, 6.0),
        sell_trade(2_000, 100.0, 7.0),
        sell_trade(3_000, 100.0, 4.0),
    ]);
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    elapse_to(&mut hbt, 4_000).unwrap();
    assert_state(&hbt, 13.0, 3, 13.0, 0.0, 1_300.0);
    assert_order(&hbt, 1, Status::PartiallyFilled, 4.0, 100.0, 7.0);
}

/// The second trade executes exactly the remaining quantity; the order must complete and leave
/// the book, so the third trade at its price finds nothing (it used to fail with
/// `InvalidOrderStatus`).
#[test]
fn resting_order_completed_by_an_exact_size_fill_leaves_the_book() {
    let mut hbt = partial(&[
        sell_trade(1_000, 100.0, 9.0),
        sell_trade(2_000, 100.0, 15.0),
        sell_trade(3_000, 100.0, 5.0),
    ]);
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    elapse_to(&mut hbt, 4_000).unwrap();
    assert_state(&hbt, 20.0, 2, 20.0, 0.0, 2_000.0);
    assert_order(&hbt, 1, Status::Filled, 15.0, 100.0, 0.0);
}

// --- acknowledgements that repeat an execution ---------------------------------------------

/// The cancel acknowledgement is the exchange's copy of the order, which keeps the last
/// execution's `exec_qty`.
#[test]
fn cancel_after_a_partial_fill_applies_nothing_more() {
    let mut hbt = partial(&[sell_trade(1_000, 100.0, 9.0)]);
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    elapse_to(&mut hbt, 2_000).unwrap();
    hbt.cancel(0, 1, true).unwrap();
    assert_state(&hbt, 5.0, 1, 5.0, 0.0, 500.0);
    assert_order(&hbt, 1, Status::Canceled, 5.0, 100.0, 15.0);
}

/// With a 1000 response latency the local side cancels after it has seen the partial fill but
/// before it sees the final one. The exchange has already removed the order, so it rejects the
/// cancel, and the rejection echoes the local copy: `PartiallyFilled` with `exec_qty` 5.
#[test]
fn rejected_cancel_after_a_partial_fill_applies_nothing_more() {
    let mut hbt = backtest(
        &[
            sell_trade(2_000, 100.0, 9.0),
            sell_trade(2_500, 100.0, 15.0),
        ],
        ExchangeKind::PartialFillExchange,
        0,
        1_000,
    );
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, false)
        .unwrap();
    elapse_to(&mut hbt, 3_200).unwrap();
    assert_state(&hbt, 5.0, 1, 5.0, 0.0, 500.0);
    hbt.cancel(0, 1, false).unwrap();
    elapse_to(&mut hbt, 5_000).unwrap();
    assert_state(&hbt, 20.0, 2, 20.0, 0.0, 2_000.0);
    assert_order(&hbt, 1, Status::Filled, 15.0, 100.0, 0.0);
}

/// A modify is the local copy of the order, carrying the partial fill's `exec_qty` 5. Moved to
/// 101 it crosses the ask and fills its 15 remaining there; the old 5 must not be reported again.
#[test]
fn modify_that_crosses_after_a_partial_fill_applies_only_the_new_execution() {
    let mut hbt = partial(&[sell_trade(1_000, 100.0, 9.0)]);
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    elapse_to(&mut hbt, 2_000).unwrap();
    hbt.modify(0, 1, 101.0, 20.0, true).unwrap();
    assert_state(&hbt, 20.0, 2, 20.0, 1_515.0, 500.0);
    assert_order(&hbt, 1, Status::Filled, 15.0, 101.0, 0.0);
}

/// A modify that rests is acknowledged as `New` and applies nothing.
#[test]
fn modify_that_rests_after_a_partial_fill_applies_nothing_more() {
    let mut hbt = partial(&[sell_trade(1_000, 100.0, 9.0)]);
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    elapse_to(&mut hbt, 2_000).unwrap();
    hbt.modify(0, 1, 100.0, 10.0, true).unwrap();
    assert_state(&hbt, 5.0, 1, 5.0, 0.0, 500.0);
}

// --- NoPartialFillExchange: unchanged ------------------------------------------------------

#[test]
fn no_partial_fill_ioc_fills_in_full_at_the_best_ask() {
    let mut hbt = backtest(&[], ExchangeKind::NoPartialFillExchange, 0, 0);
    hbt.submit_buy_order(0, 1, 102.0, 10.0, TimeInForce::IOC, OrdType::Limit, true)
        .unwrap();
    assert_state(&hbt, 10.0, 1, 10.0, 1_010.0, 0.0);
    assert_order(&hbt, 1, Status::Filled, 10.0, 101.0, 0.0);
}

#[test]
fn no_partial_fill_resting_order_fills_in_full_on_a_trade_through() {
    let mut hbt = backtest(
        &[sell_trade(1_000, 99.0, 1.0)],
        ExchangeKind::NoPartialFillExchange,
        0,
        0,
    );
    hbt.submit_buy_order(0, 1, 100.0, 20.0, TimeInForce::GTC, OrdType::Limit, true)
        .unwrap();
    elapse_to(&mut hbt, 2_000).unwrap();
    assert_state(&hbt, 20.0, 1, 20.0, 0.0, 2_000.0);
    assert_order(&hbt, 1, Status::Filled, 20.0, 100.0, 0.0);
}
