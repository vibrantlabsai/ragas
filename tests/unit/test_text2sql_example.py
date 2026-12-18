"""Regression tests for the Text-to-SQL example evaluator."""

import asyncio
import sqlite3
from contextlib import closing
from importlib import import_module

import pandas as pd
import pytest


@pytest.mark.parametrize(
    ("projection", "verdict"),
    [
        ("views, amount", "incorrect"),
        ("clicks", "incorrect"),
        ("clicks, clicks", "incorrect"),
        ("amount, clicks", "correct"),
        ("clicks AS CLICKS, amount", "correct"),
    ],
)
def test_empty_results_check_projected_columns(monkeypatch, projection, verdict):
    evals = import_module("ragas_examples.text2sql.evals")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE traffic (clicks INTEGER, views INTEGER, amount INTEGER)"
        )

        def execute_sql(sql):
            return True, pd.read_sql_query(sql, db)

        monkeypatch.setattr(evals, "execute_sql", execute_sql)
        success, predicted = execute_sql(f"SELECT {projection} FROM traffic")
        result = asyncio.run(
            evals.execution_accuracy.ascore(
                expected_sql="SELECT clicks, amount FROM traffic",
                predicted_success=success,
                predicted_result=predicted,
            )
        )
    assert result.value == verdict
