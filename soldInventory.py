import io
import unicodedata
import pandas as pd
import streamlit as st

APP_TITLE = "soldInventory"

# Columns we rely on; 'barcode' is OPTIONAL.
CORE_COLUMNS = ["id", "name", "parent_id", "unit", "inventory", "image"]
OPTIONAL_COLUMNS = ["barcode", "unit_of_measurement"]


def read_csv_safely(file):
    return pd.read_csv(file, sep=None, engine="python", dtype=str)


def _norm_txt(s: str) -> str:
    """Lowercase + remove accents + trim for robust searching."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # Ensure core + optional columns exist
    for col in CORE_COLUMNS + OPTIONAL_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    # Strip whitespace from all object columns
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()

    # Inventory as numeric
    df["inventory"] = pd.to_numeric(df["inventory"], errors="coerce").fillna(0)

    # Fill unit from unit_of_measurement if needed
    df["unit"] = df["unit"].where(
        df["unit"].notna() & (df["unit"].str.lower() != "nan"),
        df["unit_of_measurement"],
    )

    return df


def filter_mother_products(df: pd.DataFrame) -> pd.DataFrame:
    pid = df["parent_id"].astype(str).str.strip()
    iid = df["id"].astype(str).str.strip()
    return df.loc[pid == iid].copy()


def compute_store_value_breakdown(raw_df: pd.DataFrame, df_mothers: pd.DataFrame) -> pd.DataFrame:
    """
    Breakdown for store value (mother products only).

    Returns a DataFrame with:
      - Mother name
      - Inventory
      - Cost
      - Inventory*Cost

    Store value per product = Column I * Column J (index 8 * 9 in the original CSV).
    """
    if raw_df.shape[1] <= 9 or df_mothers.empty:
        return pd.DataFrame(columns=["Mother name", "Inventory", "Cost", "Inventory*Cost"])

    idx = df_mothers.index
    raw_mothers = raw_df.loc[idx]

    # Column I (index 8) = cost
    # Column J (index 9) = inventory
    cost = pd.to_numeric(raw_mothers.iloc[:, 8], errors="coerce").fillna(0)
    inv = pd.to_numeric(raw_mothers.iloc[:, 9], errors="coerce").fillna(0)
    name = df_mothers["name"].fillna("").astype(str).str.strip()

    value = cost * inv

    breakdown = pd.DataFrame(
        {
            "Mother name": name,
            "Inventory": inv,
            "Cost": cost,
            "Inventory*Cost": value,
        },
        index=idx,
    )

    breakdown = breakdown.sort_values(by="Inventory*Cost", ascending=False)
    return breakdown


def compute_differences(df_yesterday: pd.DataFrame, df_today: pd.DataFrame) -> pd.DataFrame:
    left = df_yesterday.rename(
        columns={
            "inventory": "inventory_yesterday",
            "name": "name_y",
            "unit": "unit_y",
            "image": "image_y",
        }
    )
    right = df_today.rename(
        columns={
            "inventory": "inventory_today",
            "name": "name_t",
            "unit": "unit_t",
            "image": "image_t",
        }
    )

    right_cols = ["id", "inventory_today", "name_t", "unit_t", "image_t"]
    if "barcode" in right.columns:
        right_cols.append("barcode")

    merged = pd.merge(left, right[right_cols], on="id", how="outer")

    merged["inventory_yesterday"] = pd.to_numeric(
        merged["inventory_yesterday"], errors="coerce"
    ).fillna(0)
    merged["inventory_today"] = pd.to_numeric(
        merged["inventory_today"], errors="coerce"
    ).fillna(0)

    merged["name"] = merged["name_t"].where(
        merged["name_t"].notna() & (merged["name_t"].str.lower() != "nan"),
        merged["name_y"],
    )
    merged["unit"] = merged["unit_t"].where(
        merged["unit_t"].notna() & (merged["unit_t"].str.lower() != "nan"),
        merged["unit_y"],
    )
    merged["image"] = merged["image_t"].where(
        merged["image_t"].notna() & (merged["image_t"].str.lower() != "nan"),
        merged["image_y"],
    )

    merged["sold_amount"] = merged["inventory_yesterday"] - merged["inventory_today"]

    diffs = merged.loc[merged["sold_amount"] != 0].copy()

    diffs["full_name"] = diffs.apply(
        lambda r: f"{str(r.get('name') or '').strip()} {str(r.get('unit') or '').strip()}".strip(),
        axis=1,
    )

    # Build a search blob for quick filtering (name, unit, id, barcode) – row by row
    search_cols = ["full_name", "id", "barcode"]
    for c in search_cols:
        if c not in diffs.columns:
            diffs[c] = pd.NA

    diffs["_search_blob"] = (
        diffs["full_name"].map(_norm_txt)
        + " "
        + diffs["id"].map(_norm_txt)
        + " "
        + diffs["barcode"].map(_norm_txt)
    )

    out_cols = [
        "id",
        "image",
        "full_name",
        "inventory_yesterday",
        "inventory_today",
        "sold_amount",
        "_search_blob",
    ]
    if "barcode" in diffs.columns:
        out_cols.insert(1, "barcode")

    out = diffs[out_cols].sort_values(
        by="sold_amount", ascending=False, key=lambda s: s.abs()
    )
    return out


def filter_by_query(df: pd.DataFrame, query: str) -> pd.DataFrame:
    q = _norm_txt(query)
    if not q:
        return df
    tokens = [t for t in q.split() if t]
    mask = pd.Series(True, index=df.index)
    for t in tokens:
        mask &= df["_search_blob"].str.contains(t, na=False, regex=False)
    return df[mask]


def compute_sales_by_mother(raw_sales: pd.DataFrame,
                            df_today: pd.DataFrame,
                            df_today_mothers: pd.DataFrame) -> pd.DataFrame:
    """
    From the 3rd CSV (sales file), compute sold quantity per mother product.

    Assumptions:
      - Item ID  column = F  (index 5)
      - Stock Qty column = I (index 8)
    """
    if raw_sales is None or raw_sales.empty:
        return pd.DataFrame(columns=["mother_id", "mother_name", "sold_qty"])

    if raw_sales.shape[1] <= 8:
        return pd.DataFrame(columns=["mother_id", "mother_name", "sold_qty"])

    item_ids = raw_sales.iloc[:, 5].astype(str).str.strip()
    qty = pd.to_numeric(raw_sales.iloc[:, 8], errors="coerce").fillna(0)

    sales_df = pd.DataFrame({"item_id": item_ids, "sold_qty": qty})

    # Mapping id -> parent_id from today's df
    map_ids = df_today[["id", "parent_id"]].copy()
    map_ids["id"] = map_ids["id"].astype(str).str.strip()
    map_ids["parent_id"] = map_ids["parent_id"].astype(str).str.strip()

    merged = sales_df.merge(map_ids, left_on="item_id", right_on="id", how="left")

    merged["mother_id"] = merged["parent_id"].where(
        merged["parent_id"].notna() & (merged["parent_id"].str.strip() != ""),
        merged["item_id"],
    )

    grouped = (
        merged.groupby("mother_id", dropna=True)["sold_qty"]
        .sum()
        .reset_index()
    )

    mothers_info = df_today_mothers[["id", "name"]].copy()
    mothers_info["id"] = mothers_info["id"].astype(str).str.strip()
    mothers_info = mothers_info.rename(columns={"id": "mother_id", "name": "mother_name"})

    grouped = grouped.merge(mothers_info, on="mother_id", how="left")
    grouped = grouped.sort_values(by="sold_qty", ascending=False)

    return grouped[["mother_id", "mother_name", "sold_qty"]]


# ---------------- Streamlit UI ----------------
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)
st.caption(
    "Upload yesterday's and today's CSV inventory exports and today's sales CSV "
    "to reconcile sold amounts per mother product."
)

# State for "modal-like" breakdowns
if "show_yesterday_breakdown" not in st.session_state:
    st.session_state["show_yesterday_breakdown"] = False
if "show_today_breakdown" not in st.session_state:
    st.session_state["show_today_breakdown"] = False

# File uploaders
col1, col2 = st.columns(2)
with col1:
    file_y = st.file_uploader("Upload **yesterday's** inventory CSV", type=["csv"], key="yesterday")
with col2:
    file_t = st.file_uploader("Upload **today's** inventory CSV", type=["csv"], key="today")

file_sales = st.file_uploader(
    "Upload **today's sales CSV** (for reconciliation)",
    type=["csv"],
    key="sales",
)

if file_y and file_t:
    try:
        raw_y = read_csv_safely(file_y)
        raw_t = read_csv_safely(file_t)

        df_y = normalize_columns(raw_y)
        df_t = normalize_columns(raw_t)

        df_y_mothers = filter_mother_products(df_y)
        df_t_mothers = filter_mother_products(df_t)

        # ---------- Store value dashboard ----------
        breakdown_y = compute_store_value_breakdown(raw_y, df_y_mothers)
        breakdown_t = compute_store_value_breakdown(raw_t, df_t_mothers)

        store_value_y = float(breakdown_y["Inventory*Cost"].sum()) if not breakdown_y.empty else 0.0
        store_value_t = float(breakdown_t["Inventory*Cost"].sum()) if not breakdown_t.empty else 0.0
        store_value_delta = store_value_t - store_value_y

        st.subheader("Store value per day (mother products only)")
        mv1, mv2 = st.columns(2)
        with mv1:
            st.metric("Yesterday store value", f"{store_value_y:,.2f}")
            if st.button("View breakdown (yesterday)", key="btn_y_breakdown"):
                st.session_state.show_yesterday_breakdown = True
        with mv2:
            st.metric(
                "Today store value",
                f"{store_value_t:,.2f}",
                delta=f"{store_value_delta:,.2f}",
            )
            if st.button("View breakdown (today)", key="btn_t_breakdown"):
                st.session_state.show_today_breakdown = True

        st.caption("Store value is calculated as cost × inventory (Column I × Column J).")

        if st.session_state.show_yesterday_breakdown and not breakdown_y.empty:
            with st.expander("Yesterday store value breakdown", expanded=True):
                st.dataframe(breakdown_y, use_container_width=True)
                if st.button("Close yesterday breakdown"):
                    st.session_state.show_yesterday_breakdown = False

        if st.session_state.show_today_breakdown and not breakdown_t.empty:
            with st.expander("Today store value breakdown", expanded=True):
                st.dataframe(breakdown_t, use_container_width=True)
                if st.button("Close today breakdown"):
                    st.session_state.show_today_breakdown = False

        # ---------- Sold / restocked amounts from inventory ----------
        result = compute_differences(df_y_mothers, df_t_mothers)

        # ---------- Sales file reconciliation (3rd CSV) – MAIN VIEW ----------
        if file_sales is not None:
            st.subheader("Reconciliation: inventory vs sales file (per mother product)")

            raw_sales = read_csv_safely(file_sales)
            sales_by_mother = compute_sales_by_mother(raw_sales, df_t, df_t_mothers)

            if sales_by_mother.empty:
                st.info("Sales file is empty or could not be interpreted (check columns F and I).")
            else:
                display_sales = sales_by_mother.rename(
                    columns={
                        "mother_id": "Mother ID",
                        "mother_name": "Mother Name",
                        "sold_qty": "Sold (sales file)",
                    }
                )

                inv_sold = result[
                    ["id", "full_name", "sold_amount", "image", "inventory_yesterday", "inventory_today"]
                ].rename(
                    columns={
                        "id": "Mother ID",
                        "full_name": "Mother Name (inventory)",
                        "sold_amount": "Sold (inventory diff)",
                    }
                )

                sales_short = display_sales[["Mother ID", "Sold (sales file)"]]

                recon = inv_sold.merge(
                    sales_short,
                    on="Mother ID",
                    how="outer",
                )

                # Numeric + fill
                for col in ["Sold (inventory diff)", "Sold (sales file)"]:
                    recon[col] = pd.to_numeric(recon[col], errors="coerce").fillna(0.0)

                # Raw difference
                recon["Difference"] = recon["Sold (inventory diff)"] - recon["Sold (sales file)"]

                # Rounding rules
                def round_diff(x: float) -> float:
                    x = float(x)
                    if abs(x) < 0.001:
                        return 0.0
                    return round(x, 3)

                recon["Sold (inventory diff)"] = recon["Sold (inventory diff)"].map(lambda x: round(x, 3))
                recon["Sold (sales file)"] = recon["Sold (sales file)"].map(lambda x: round(x, 3))
                recon["Difference"] = recon["Difference"].map(round_diff)

                # Sorting rules:
                # 1) |Difference| >= 1 first, sorted by |Difference| desc
                # 2) |Difference| < 1 later, sorted by Sold (inventory diff) desc
                recon["diff_abs"] = recon["Difference"].abs()
                recon["big_mismatch"] = recon["diff_abs"] >= 1

                recon = recon.sort_values(
                    by=["big_mismatch", "diff_abs", "Sold (inventory diff)"],
                    ascending=[False, False, False],
                )

                recon = recon.drop(columns=["diff_abs", "big_mismatch"])

                # Build display name & search blob (for card-style view)
                recon["Display Name"] = recon["Mother Name (inventory)"].fillna(
                    ""
                ).astype(str).str.strip()

                recon["_search_blob"] = (
                    recon["Display Name"].map(_norm_txt)
                    + " "
                    + recon["Mother ID"].astype(str).map(_norm_txt)
                )

                # --- LIVE Search + download (no form, updates on each keystroke) ---
                search_query = st.text_input(
                    "Search mothers (name / ID):",
                    placeholder="e.g. massa 25kg or product ID",
                    key="recon_search",
                )
                filtered = filter_by_query(recon, search_query)

                st.write(f"Showing **{len(filtered)}** of {len(recon)} mothers")

                csv_recon = filtered.drop(columns=["_search_blob"]).to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download reconciliation as CSV",
                    data=csv_recon,
                    file_name="reconciliation_inventory_vs_sales.csv",
                    mime="text/csv",
                )

                # --- Card-style list ---
                for _, row in filtered.iterrows():
                    with st.container(border=True):
                        cimg, cinfo, cstats = st.columns([1, 3, 1])

                        with cimg:
                            img = (row.get("image") or "").strip() if "image" in row else ""
                            if img and img.lower() != "nan":
                                try:
                                    st.image(img, width=80)
                                except Exception:
                                    st.write("No image")
                            else:
                                st.write("No image")

                        with cinfo:
                            st.markdown(f"**{row.get('Display Name', '')}**")
                            meta_bits = []
                            if pd.notna(row.get("Mother ID")):
                                meta_bits.append(f"ID: `{row.get('Mother ID')}`")
                            if meta_bits:
                                st.caption(" · ".join(meta_bits))

                            inv_y = row.get("inventory_yesterday", None)
                            inv_t = row.get("inventory_today", None)
                            if pd.notna(inv_y) and pd.notna(inv_t):
                                st.caption(
                                    f"Yesterday: **{inv_y}**  |  Today: **{inv_t}**"
                                )

                            st.caption(
                                f"Inventory diff sold: **{row.get('Sold (inventory diff)', 0)}**  |  "
                                f"Sales file sold: **{row.get('Sold (sales file)', 0)}**"
                            )

                        with cstats:
                            diff = row.get("Difference", 0.0)
                            status = "OK" if diff == 0 else "Mismatch"
                            st.markdown(f"**{status}**")
                            st.markdown(f"Diff: **{diff}**")

        else:
            st.info("Please upload today's sales CSV to see the reconciliation view.")

    except Exception as e:
        st.error(f"Something went wrong while processing your files: {e}")

else:
    st.info("Please upload at least yesterday's and today's inventory CSV files to begin.")
