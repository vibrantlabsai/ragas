"""Row alignment for DataCompyScore."""

import typing as t

if t.TYPE_CHECKING:
    import pandas as pd


def align_rows(
    reference_df: "pd.DataFrame", response_df: "pd.DataFrame"
) -> t.Tuple["pd.DataFrame", "pd.DataFrame"]:
    """Reorder both frames so an index-based compare ignores row order.

    SQL returns rows in no particular order unless the query says ORDER BY, so a
    correct response can list the reference rows in any order. Comparing on the
    index pairs rows by position, which scores such a response 0. Rows with the
    same values in every shared column are paired first, in reference order; the
    rows left on each side follow, sorted by the shared columns, so a partly
    wrong row still meets its closest counterpart in columns mode.
    """
    import pandas as pd

    shared = [col for col in reference_df.columns if col in response_df.columns]
    if not shared:
        return reference_df, response_df

    def keys(df: "pd.DataFrame") -> t.List[tuple]:
        values = df[shared].astype(object).where(df[shared].notna(), None)
        return list(values.itertuples(index=False, name=None))

    unmatched: t.Dict[tuple, t.List[int]] = {}
    for position, key in enumerate(keys(response_df)):
        unmatched.setdefault(key, []).append(position)

    ref_matched, resp_matched, ref_rest = [], [], []
    for position, key in enumerate(keys(reference_df)):
        if unmatched.get(key):
            ref_matched.append(position)
            resp_matched.append(unmatched[key].pop(0))
        else:
            ref_rest.append(position)
    resp_rest = sorted(p for positions in unmatched.values() for p in positions)

    def ordered(
        df: "pd.DataFrame", matched: t.List[int], rest: t.List[int]
    ) -> "pd.DataFrame":
        rest_df = df.iloc[rest]
        try:
            rest_df = rest_df.sort_values(by=shared, kind="mergesort")
        except TypeError:
            # Mixed types in a column cannot be sorted; keep the given order.
            pass
        return pd.concat([df.iloc[matched], rest_df], ignore_index=True)

    return (
        ordered(reference_df, ref_matched, ref_rest),
        ordered(response_df, resp_matched, resp_rest),
    )
