"""Every sentence the what-if and best-price pages show reads like plain English.

Money carries its unit ("₾1,450.00" or "0.80 of the list price", never a bare "1,450.00"),
dates read "8 Oct 2025" (never "2025-10-08"), and counts have real plurals (never "week(s)").
The scenarios below trigger most notices and errors of `pricelab.optimize`.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterator
from datetime import date

import pytest

from pricelab.errors import PriceLabError
from pricelab.optimize import best_price, best_price_table, what_if
from pricelab.schema import (
    BestPriceRequest,
    BestPriceTableRequest,
    Dataset,
    Guardrails,
    WhatIfRequest,
)
from tests.optimize.opt_stand_in import make_dataset, make_fit, model_for

PID = "P001"

TWO_DECIMALS = re.compile(r"(?<![\d.,])(-?)(₾?)(\d{1,3}(?:,\d{3})*\.\d\d)(?![\d%])")
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def sold_out_last_day(data: Dataset) -> Dataset:
    sales = data.own_sales.copy()
    last = sales.loc[sales["product_id"] == PID, "date"].idxmax()
    sales.loc[last, ["stock_on_hand", "units_sold"]] = [3.0, 3.0]
    return dataclasses.replace(data, own_sales=sales)


def last_price(data: Dataset) -> float:
    sales = data.own_sales.loc[data.own_sales["product_id"] == PID]
    return float(sales.sort_values("date")["price"].iloc[-1])


def messages(data: Dataset) -> Iterator[str]:
    """Notices and error messages from many what-if, best-price and table calls."""
    fit = make_fit(model_for(data))
    p0 = last_price(data)
    no_cost = dataclasses.replace(data, products=data.products.drop(columns="unit_cost"))
    calls: list[Callable[[], object]] = [
        lambda: what_if(no_cost, fit, WhatIfRequest(product_id=PID, unit_cost=0.5 * p0)),
        lambda: best_price(no_cost, fit, BestPriceRequest(product_id=PID, unit_cost=0.5 * p0)),
        lambda: what_if(data, fit, WhatIfRequest(product_id=PID, price=3 * p0)),
        lambda: what_if(data, fit, WhatIfRequest(product_id=PID, price=0.5 * p0, unit_cost=p0)),
        lambda: what_if(
            data,
            fit,
            WhatIfRequest(
                product_id=PID, start_date=date(2025, 12, 12), events=["easter", "black_friday"]
            ),
        ),
        lambda: what_if(sold_out_last_day(data), fit, WhatIfRequest(product_id=PID)),
        lambda: what_if(
            sold_out_last_day(data), fit, WhatIfRequest(product_id=PID, stock_on_hand=4)
        ),
        lambda: what_if(data, fit, WhatIfRequest(product_id=PID, start_date=date(2024, 1, 1))),
        lambda: what_if(data, fit, WhatIfRequest(product_id=PID, price=2.0, original_price=1.5)),
        lambda: what_if(data, fit, WhatIfRequest(product_id=PID, events=["no_such_day"])),
        lambda: what_if(data, fit, WhatIfRequest(product_id=PID, model_id="M4")),
    ]
    for eps, cost, guard, stock in [
        (-1.5, 0.45, Guardrails(), 3.0),
        (-1.5, 1 / 3, Guardrails(max_change_pct=50), 1e6),
        (-0.8, 0.5, Guardrails(), 1e6),
        (-6.0, 0.5, Guardrails(), 1e6),
        (-3.0, 1 / 1.6, Guardrails(min_margin_pct=60), 1e6),
        (-2.0, 0.7, Guardrails(max_change_pct=50), 1e6),
        (-2.0, 1.1, Guardrails(max_change_pct=30), 1e6),
        (-2.0, 1.0, Guardrails(), 1e6),
        (-2.0, 2.0, Guardrails(), 1e6),
    ]:
        model_fit = make_fit(model_for(data, elasticity=eps))
        request = BestPriceRequest(
            product_id=PID, unit_cost=cost * p0, stock_on_hand=stock, guardrails=guard
        )
        calls.append(lambda f=model_fit, r=request: best_price(data, f, r))
    for eps in (-1.4, -0.8, -2.0):
        calls.append(
            lambda e=eps: best_price_table(
                data, make_fit(model_for(data, elasticity=e)), BestPriceTableRequest()
            )
        )
    for call in calls:
        try:
            result = call()
        except PriceLabError as error:
            yield str(error)
            continue
        yield from (notice.message for notice in result.notices)  # type: ignore[attr-defined]


@pytest.fixture(scope="module")
def gel() -> list[str]:
    data = dataclasses.replace(make_dataset(), currency="GEL")
    return list(messages(data))


@pytest.fixture(scope="module")
def shares() -> list[str]:
    """List-price data: prices are shares of a list price of 1 (the real sample's form)."""
    data = make_dataset()
    sales = data.own_sales.copy()
    sales["price"] = (sales["price"] / sales["original_price"]).round(3)
    sales["original_price"] = 1.0
    data = dataclasses.replace(data, own_sales=sales, price_unit="share_of_list_price")
    products = data.products.assign(unit_cost=0.6)
    return list(messages(dataclasses.replace(data, products=products)))


def test_the_scenarios_cover_the_notices(gel: list[str]) -> None:
    joined = "\n".join(gel)
    for phrase in (
        "cost floor",
        "upper guardrail",
        "lower guardrail",
        "textbook best price",
        "Profit is almost flat",
        "close to -1",
        "above every price seen",
        "entered cost",
        "entered stock",
        "no stock left",
        "has no data before",
        "Unknown event",
        "no price to choose from",
        "of 6 products",
    ):
        assert phrase in joined, phrase


def test_money_carries_the_currency(gel: list[str]) -> None:
    for message in gel:
        for sign, currency, digits in TWO_DECIMALS.findall(message):
            # A bare two-decimal number is only allowed as an elasticity, which is negative.
            assert currency == "₾" or sign == "-", f"{digits!r} without a unit in: {message}"


def test_money_as_a_share_of_the_list_price(shares: list[str]) -> None:
    for message in shares:
        assert "₾" not in message
        for match in TWO_DECIMALS.finditer(message):
            if match.group(1) == "-":
                continue  # an elasticity
            tail = message[match.end() :]
            assert re.match(r" (to -?\d[\d,]*\.\d\d )?of the list price", tail), message


def test_dates_and_plurals(gel: list[str], shares: list[str]) -> None:
    for message in gel + shares:
        assert not ISO_DATE.search(message), message
        assert "(s)" not in message, message
        assert not re.search(r"\b1 (units|products|days|weeks)\b", message), message
