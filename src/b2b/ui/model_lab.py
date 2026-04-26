from __future__ import annotations

import html as _html

import pandas as pd
import streamlit as st

from b2b.config import CFG
from b2b.formatting import format_quality_tier
from b2b.optimizer import ProcurementOptimizer
from b2b.ui.shared import load_model_lab_stack, model_lab_signature
from b2b.ui_components import (
    glass_card,
    safe_multiline_html,
    section_header,
    stat_pills,
    strategy_card,
    supplier_card,
)


def render_model_lab() -> None:
    section_header("", "Model Lab", "All models, the optimizer, and performance metrics in one place.")
    (
        purchases,
        interactions,
        suppliers,
        tfidf_model,
        bm25_model,
        nmf_model,
        knn_model,
        hybrid_model,
    ) = load_model_lab_stack(model_lab_signature())
    metrics_df = (
        pd.read_csv(CFG.reports_dir / "marker_metrics.csv")
        if (CFG.reports_dir / "marker_metrics.csv").exists()
        else pd.DataFrame()
    )
    if purchases.empty or bm25_model is None:
        st.info("Marker models are not ready yet.")
        return

    supplier_names: dict[str, str] = {}
    if not suppliers.empty and "supplier_id" in suppliers.columns and "supplier_name" in suppliers.columns:
        supplier_names = {
            str(row["supplier_id"]): str(row["supplier_name"])
            for _, row in suppliers.drop_duplicates(subset=["supplier_id"]).iterrows()
        }
    buyers = sorted(purchases["customer_inn"].astype(str).unique().tolist())

    tab_metrics, tab_text, tab_buyer, tab_optimizer, tab_analytics = st.tabs(
        ["Metrics", "Text Search", "Buyer Models", "Optimizer", "Dataset Analytics"]
    )

    with tab_metrics:
        if metrics_df.empty:
            st.info("Metrics file not found yet.")
        else:
            st.dataframe(metrics_df.sort_values("Recall@10", ascending=False), use_container_width=True)

    with tab_text:
        _render_text_search(bm25_model, tfidf_model, supplier_names)

    with tab_buyer:
        if interactions.empty:
            st.info("No interactions available for buyer models.")
        else:
            _render_buyer_models(buyers, purchases, nmf_model, knn_model, hybrid_model, supplier_names)

    with tab_optimizer:
        _render_optimizer(purchases, buyers, hybrid_model)

    with tab_analytics:
        _render_dataset_analytics(purchases)


def _render_text_search(bm25_model, tfidf_model, supplier_names: dict[str, str]) -> None:
    mode = st.selectbox("Search model", ["BM25", "TF-IDF"])
    query = st.text_area(
        "Procurement text",
        placeholder="For example: 1C support, consulting services, information security",
    )
    if st.button("Find similar suppliers", use_container_width=True):
        model = bm25_model if mode == "BM25" else tfidf_model
        recs, neighbors = model.recommend_from_text(query, top_k=10, top_k_neighbors=50)
        st.markdown("### Recommended suppliers")
        if not recs.empty:
            max_score = float(recs["score"].max()) if "score" in recs.columns else 0.0
            for i, row in recs.iterrows():
                sid = str(row.get("supplier_id", ""))
                sname = supplier_names.get(sid, "")
                score = float(row["score"] / max_score) if max_score > 0 else 0.0
                st.markdown(supplier_card(i, sid, score, f"{mode} score", sname), unsafe_allow_html=True)
        with st.expander("Similar procurements"):
            st.dataframe(neighbors.head(20), use_container_width=True)


def _render_buyer_models(
    buyers: list[str],
    purchases: pd.DataFrame,
    nmf_model,
    knn_model,
    hybrid_model,
    supplier_names: dict[str, str],
) -> None:
    buyer = st.selectbox("Buyer", buyers)
    purchase_row = purchases[purchases["customer_inn"].astype(str) == str(buyer)].head(1)
    if purchase_row.empty and not purchases.empty:
        purchase_row = purchases.head(1)
    text_query = ""
    if not purchase_row.empty:
        text_query = str(purchase_row.iloc[0].get("item_text", ""))
    subtab_nmf, subtab_knn, subtab_hybrid = st.tabs(["NMF", "KNN", "Hybrid"])

    with subtab_nmf:
        if nmf_model is None:
            st.info("NMF model is unavailable.")
        elif st.button("Build NMF recommendations", key="model_lab_nmf", use_container_width=True):
            recs = nmf_model.recommend_for_buyer(buyer, top_k=10, filter_seen=True)
            if not recs.empty:
                max_score = float(recs["score"].max())
                for i, row in recs.iterrows():
                    sid = str(row["supplier_inn"])
                    sname = supplier_names.get(sid, "")
                    score = float(row["score"] / max_score) if max_score > 0 else 0.0
                    st.markdown(supplier_card(i, sid, score, "NMF score", sname), unsafe_allow_html=True)
                expl = nmf_model.explain_buyer(buyer, top_factors=3, top_suppliers_per_factor=4)
                if "factors" in expl:
                    st.markdown("### Factors")
                    for factor in expl["factors"]:
                        leaders = [
                            _html.escape(supplier_names.get(str(s["supplier_inn"]), str(s["supplier_inn"])))
                            for s in factor["top_suppliers"][:4]
                        ]
                        glass_card(
                            f"<b>Factor #{int(factor['factor'])}</b> &nbsp; weight <code>{float(factor['buyer_weight']):.2f}</code><br/>"
                            f"<span style='color:#94A3B8'>Leaders: {', '.join(leaders)}</span>",
                            trusted_html=True,
                        )

    with subtab_knn:
        if knn_model is None:
            st.info("KNN model is unavailable.")
        elif st.button("Build KNN recommendations", key="model_lab_knn", use_container_width=True):
            recs = knn_model.recommend_for_buyer(buyer, top_k=10, filter_seen=True)
            expl = knn_model.explain_buyer(buyer, top_neighbors=3)
            col_n, col_r = st.columns(2)
            with col_n:
                st.markdown("### Nearest neighbors")
                from b2b.ui_components import neighbor_card
                for nb in expl.get("neighbors", []):
                    st.markdown(
                        neighbor_card(nb["neighbor_buyer_inn"], nb["similarity"], nb["shared_suppliers"]),
                        unsafe_allow_html=True,
                    )
            with col_r:
                st.markdown("### Top suppliers")
                if not recs.empty:
                    max_score = float(recs["score"].max())
                    for i, row in recs.iterrows():
                        sid = str(row["supplier_inn"])
                        score = float(row["score"] / max_score) if max_score > 0 else 0.0
                        st.markdown(supplier_card(i, sid, score, "KNN score"), unsafe_allow_html=True)

    with subtab_hybrid:
        if hybrid_model is None:
            st.info("Hybrid model is unavailable.")
        elif st.button("Build Hybrid recommendations", key="model_lab_hybrid", use_container_width=True):
            base_row = purchase_row.iloc[0] if not purchase_row.empty else purchases.iloc[0]
            recs = hybrid_model.recommend(base_row.to_dict(), text_query, buyer, top_k=10)
            if not recs.empty:
                max_score = float(recs["score"].max())
                for i, row in recs.iterrows():
                    sid = str(row.get("supplier_id", ""))
                    sname = supplier_names.get(sid, "")
                    score = float(row["score"] / max_score) if max_score > 0 else 0.0
                    meta = (
                        f"text={row.get('text_score', 0):.2f} · "
                        f"collab={row.get('collaborative_score', 0):.2f} · "
                        f"pop={row.get('popularity_score', 0):.2f}"
                    )
                    st.markdown(
                        supplier_card(i, sid, score, "Hybrid score", f"{sname} · {meta}"),
                        unsafe_allow_html=True,
                    )
                stat_pills(
                    f"text={hybrid_model.alpha:.2f}",
                    f"collab={hybrid_model.beta:.2f}",
                    f"pop={hybrid_model.gamma:.2f}",
                )
            st.dataframe(recs, use_container_width=True)


def _render_optimizer(purchases: pd.DataFrame, buyers: list[str], hybrid_model) -> None:
    st.markdown("### Procurement Optimizer")
    st.caption("Pick a procurement from Marker history -> hybrid ranking -> LP optimization -> split strategy.")
    query_opt = st.text_input(
        "Search by procurement title",
        placeholder="For example: программ, лиценз, криптопро, системных блоков...",
        key="model_lab_opt_query",
    )
    pool = purchases
    if query_opt.strip():
        mask = (
            pool["purchase_title"].fillna("").astype(str).str.contains(query_opt, case=False)
            | pool["item_text"].fillna("").astype(str).str.contains(query_opt, case=False)
        )
        pool = pool[mask]
    if pool.empty:
        st.warning("Nothing found. This filter searches exact text inside historical procurement titles and descriptions.")
        st.caption(
            "Try Russian keywords from the dataset, for example: "
            "`программ`, `лиценз`, `криптопро`, `системных блоков`, `бумаги`, `картриджей`."
        )
        return
    options = pool[["purchase_id", "purchase_title"]].drop_duplicates().head(300)
    labels = {str(row["purchase_id"]): str(row["purchase_title"])[:120] for _, row in options.iterrows()}
    selected = st.selectbox(
        "Choose a procurement",
        list(labels.keys()),
        format_func=lambda x: labels.get(x, x),
        key="opt_purchase",
    )
    row = pool[pool["purchase_id"].astype(str) == str(selected)].iloc[0]

    opt_buyer = st.selectbox(
        "Buyer",
        buyers,
        index=max(0, buyers.index(str(row["customer_inn"]))) if str(row["customer_inn"]) in buyers else 0,
        key="opt_buyer",
    )
    c1, c2 = st.columns(2)
    with c1:
        demand = st.number_input("Demand quantity", min_value=1.0, value=100.0, step=10.0, key="opt_demand")
    with c2:
        quality = st.selectbox("Quality", ["low", "medium", "high"], index=1, key="opt_quality")

    if st.button("Optimize", type="primary", use_container_width=True, key="opt_run"):
        optimizer = ProcurementOptimizer(logistics_weight=0.30)
        optimizer.build_profiles_from_marker(purchases)
        hybrid_recs = hybrid_model.recommend(row.to_dict(), str(row["item_text"]), str(opt_buyer), top_k=8)
        category_leaders = (
            purchases[purchases["okpd2_code"].astype(str) == str(row["okpd2_code"])]["supplier_inn"]
            .astype(str)
            .value_counts()
            .head(8)
            .index.tolist()
        )
        candidate_inns = list(dict.fromkeys(hybrid_recs["supplier_id"].astype(str).tolist() + category_leaders))
        if not candidate_inns:
            st.warning("Could not assemble candidates for optimization.")
            return
        comparison = optimizer.compare_suppliers(
            candidate_inns, str(opt_buyer), demand=demand, item_text=str(row["item_text"])
        )
        result = optimizer.optimize(
            candidate_inns,
            str(opt_buyer),
            demand=demand,
            quality_threshold=quality,
            item_text=str(row["item_text"]),
        )
        if "error" in result:
            st.error(result["error"])
            return
        st.markdown("### Candidate comparison")
        st.dataframe(comparison, use_container_width=True)
        st.markdown("### Optimal allocation")
        strategy = result["strategy"]
        cards = st.columns(min(len(strategy), 4) or 1)
        for idx, sup in enumerate(strategy):
            with cards[idx % len(cards)]:
                st.markdown(
                    strategy_card(
                        sup["rank"],
                        sup["supplier_inn"],
                        sup["share_pct"],
                        format_quality_tier(sup["quality_tier"]),
                        sup["logistics_cost"],
                        sup["region_code"],
                    ),
                    unsafe_allow_html=True,
                )
        st.markdown("### Explanation")
        glass_card(safe_multiline_html(result["explanation"]), trusted_html=True)


def _render_dataset_analytics(purchases: pd.DataFrame) -> None:
    st.markdown("### Dataset Analytics")
    purchases["purchase_date"] = pd.to_datetime(purchases["purchase_date"], errors="coerce")
    avg_price = purchases["final_price"].fillna(0).mean()
    median_price = purchases["final_price"].fillna(0).median()
    min_date = purchases["purchase_date"].min()
    max_date = purchases["purchase_date"].max()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Contracts", f"{len(purchases):,}")
    c2.metric("Unique texts", f"{purchases['item_text'].nunique():,}")
    c3.metric("Average contract value", f"{avg_price:,.0f} ₽")
    c4.metric("Median contract value", f"{median_price:,.0f} ₽")

    if pd.notna(min_date) and pd.notna(max_date):
        stat_pills(
            f"Period: {pd.Timestamp(min_date).strftime('%d.%m.%Y')} - {pd.Timestamp(max_date).strftime('%d.%m.%Y')}"
        )

    top_categories = purchases["okpd2_name"].fillna("").astype(str).value_counts().head(15).reset_index()
    top_categories.columns = ["okpd2_name", "n_purchases"]

    top_suppliers_df = (
        purchases.groupby(["supplier_inn", "supplier_name"], dropna=False)
        .size()
        .reset_index(name="n_purchases")
        .sort_values("n_purchases", ascending=False)
        .head(15)
    )

    top_buyers_df = (
        purchases.groupby(["customer_inn", "customer_name"], dropna=False)
        .size()
        .reset_index(name="n_purchases")
        .sort_values("n_purchases", ascending=False)
        .head(15)
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Top categories (OKPD2)")
        st.dataframe(top_categories, use_container_width=True)
    with col_b:
        st.markdown("### Top suppliers")
        st.dataframe(top_suppliers_df, use_container_width=True)

    st.markdown("### Top buyers")
    st.dataframe(top_buyers_df, use_container_width=True)
