"""
Plastic Pollution Mission Control (Streamlit).      Run:  streamlit run dashboard/app.py

Tabs follow the architecture diagram:
  Mission Control -> Detect & Segment -> Hotspots & Routes -> Analytics -> Model Arena -> Alerts

Everything shown comes from real model output on images you analyse. Anything
simulated / synthetic / approximate is badged where it appears.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import ui
from logic import (LEVEL_COLOR, alerts_from, attach_risk, file_key, hotspot_frame, hotspots_geojson,
                   record_from_analysis, view_at_conf)
from src.detection import model_zoo
from src.detection.visualize import draw_detections, density_heatmap, to_rgb
from src.hotspot.dbscan_hotspot import suggest_eps_km
from src.route.route_optimizer import genetic_route
from src.utils.config import (DEFAULT_BASE_STATION, DRONE_MAX_RANGE_KM, DRONE_SPEED_KMH, MODEL_COMPARISON_REPORT,
                              REPORTS_DIR, CLASSIFIER_EVAL_REPORT, CLASSIFIER_MODEL_DIR, RISK_MODEL_META_PATH,
                              WATER_DETECTION_RAW_DIR, DETECTION_CONF_THRESHOLD, OUTPUTS_DIR)

st.set_page_config(page_title="Plastic Mission Control", page_icon="🌊", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

S = st.session_state
S.setdefault("store", {})          # key -> {"analysis", "name", "gps_manual"}


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading model…")
def get_model(key):
    return model_zoo.load(key)


# ───────────────────────────── sidebar ─────────────────────────────
zoo = model_zoo.status()
detectors = [m for m in model_zoo.available() if m.family == "yolo"]
segmenters = [m for m in model_zoo.available() if m.role in ("segmenter", "both")]

with st.sidebar:
    st.markdown("## 🌊 Mission Control")
    det_lbl = {m.label: m.key for m in detectors}
    det_key = det_lbl.get(st.selectbox("Detector", list(det_lbl) or ["(none)"]), "(none)")
    NONE_LBL = "— none (bbox coverage) —"
    seg_lbl = {NONE_LBL: "none", **{m.label: m.key for m in segmenters}}
    seg_key = seg_lbl[st.selectbox("Segmenter (true pixel coverage)", list(seg_lbl))]
    conf = st.slider("Confidence threshold", 0.05, 0.95, float(DETECTION_CONF_THRESHOLD), 0.05,
                     help="Applied LIVE to already-analysed images — no re-inference.")
    tiling = st.radio("Tiled inference (tiny objects in big frames)", ["auto", "on", "off"], horizontal=True)
    env = st.radio("Environment tag", ["WATER", "LAND"], horizontal=True,
                   help="LAND reuses the water-trained detector: unverified on land scenes.")
    with st.expander("📍 Manual GPS for next upload"):
        use_manual = st.checkbox("Override location")
        m_lat = st.number_input("Latitude", value=float(DEFAULT_BASE_STATION[0]), format="%.6f")
        m_lon = st.number_input("Longitude", value=float(DEFAULT_BASE_STATION[1]), format="%.6f")
    c1, c2 = st.columns(2)
    if c1.button("Load samples", width="stretch", help="Analyse real drone images shipped with the project"):
        S["load_samples"] = True
    if c2.button("Clear", width="stretch"):
        S["store"].clear()
    st.markdown("---")
    st.markdown(ui.chip("coords simulated unless EXIF/manual GPS") + ui.chip("risk = synthetic labels") +
                ui.chip("LAND unverified"), unsafe_allow_html=True)

# ───────────────────────────── analysis ─────────────────────────────
def analyse_path(path, name, data_bytes, gps_manual):
    from src.pipeline.analyze_image import analyze_image
    key = file_key(data_bytes, (det_key, seg_key, tiling, env, gps_manual))
    if key not in S["store"]:
        with st.spinner(f"Analysing {name}…"):
            a = analyze_image(path, environment=env, detector=get_model(det_key),
                              segmenter=get_model(seg_key) if seg_key != "none" else None,
                              conf=0.10, tiling=tiling, annotate=False)     # low floor: slider filters live
        S["store"][key] = {"analysis": a, "name": name, "gps_manual": gps_manual, "path": path}
    return key


def sample_paths():
    ps = sorted(glob.glob(os.path.join(WATER_DETECTION_RAW_DIR, "valid", "images", "*.jpg")))
    scenes, out = set(), []
    for p in ps:                                            # one per source photo
        sc = os.path.basename(p).split("_jpg")[0]
        if sc not in scenes:
            scenes.add(sc); out.append(p)
    out += [os.path.join(WATER_DETECTION_RAW_DIR, "sample_DJI_0268.jpg"), os.path.join(OUTPUTS_DIR, "uploads", "DJI_0023.jpg")]
    return [p for p in out if os.path.exists(p)]


if S.pop("load_samples", False):
    if not detectors:
        st.error("No detector weights found in models/yolo/.")
    else:
        try:
            for p in sample_paths():
                analyse_path(p, os.path.basename(p), open(p, "rb").read(), None)
        except Exception as e:
            st.error(f"Analysis failed: {e}")

history = [record_from_analysis(v["analysis"], conf, v["name"], v["gps_manual"]) for v in S["store"].values()]
located, summary = None, pd.DataFrame()
if len(history) >= 2:
    located, summary = hotspot_frame(history, S.get("eps", 0.6), S.get("min_samples", 2), S.get("weighted", False))
history = attach_risk(history, located)

# ───────────────────────────── header ─────────────────────────────
st.markdown(ui.hero("🛰️ Plastic Pollution Mission Control",
                    "Detect · Segment · Cluster · Predict · Route — drone imagery to cleanup plan"), unsafe_allow_html=True)
t_mc, t_det, t_map, t_an, t_arena, t_al = st.tabs(
    ["🛰️ Mission Control", "🔍 Detect & Segment", "🗺️ Hotspots & Routes", "📊 Analytics", "🏆 Model Arena", "🚨 Alerts"])

# ═════════════ MISSION CONTROL ═════════════
with t_mc:
    total = sum(r["object_count"] for r in history)
    crit = sum(1 for r in history if r["pollution_level"] == "CRITICAL")
    avg_cov = np.mean([r["plastic_coverage_percent"] for r in history]) if history else 0
    cols = st.columns(5)
    for c, (l, v, col) in zip(cols, [("Images analysed", len(history), "#e6edf7"), ("Plastic objects", total, ui.ACCENT),
                                     ("Avg coverage", f"{avg_cov:.2f}%", "#e6edf7"),
                                     ("Critical images", crit, LEVEL_COLOR["CRITICAL"] if crit else "#e6edf7"),
                                     ("Hotspots", len(summary), "#f97316" if len(summary) else "#e6edf7")]):
        c.markdown(ui.kpi(l, v, col), unsafe_allow_html=True)

    st.markdown("#### Live pipeline")
    have = {m["key"]: m["available"] for m in zoo}
    st.markdown(ui.flow_html([
        ("Drone image", "EXIF GPS · tiling", True),
        ("Detector", model_zoo.BY_KEY[det_key].label if det_key in model_zoo.BY_KEY else "—", bool(detectors)),
        ("Segmenter", model_zoo.BY_KEY[seg_key].label if seg_key != "none" else "not selected", seg_key != "none"),
        ("Features", "count · area · density · material", True),
        ("K-Means · DBSCAN · RF/XGB", "groups · hotspots · risk", len(history) >= 2),
        ("A* + GA", "route planning", len(summary) > 0)]), unsafe_allow_html=True)
    st.write("")
    if history:
        st.plotly_chart(ui.coverage_bar(history), width="stretch")
        st.dataframe(pd.DataFrame(history)[["timestamp", "image_name", "environment", "object_count", "plastic_coverage_percent",
                                            "coverage_source", "pollution_level", "risk_level", "gps_source"]],
                     width="stretch", hide_index=True)
    else:
        st.info("Upload drone images in **Detect & Segment**, or press **Load samples** in the sidebar.")

# ═════════════ DETECT ═════════════
with t_det:
    if not detectors:
        st.error("No detector weights found (models/yolo/YOLO_Custom_v8m.pt).")
    up = st.file_uploader("Upload drone images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if up and detectors:
        os.makedirs(os.path.join(OUTPUTS_DIR, "uploads"), exist_ok=True)
        prog = st.progress(0.0)
        try:
            for i, f in enumerate(up):
                data = f.getvalue()
                p = os.path.join(OUTPUTS_DIR, "uploads", f.name)
                with open(p, "wb") as fh:
                    fh.write(data)
                analyse_path(p, f.name, data, (m_lat, m_lon) if use_manual else None)
                prog.progress((i + 1) / len(up))
        except Exception as e:
            st.error(f"Analysis failed: {e}")
        prog.empty()
        history = [record_from_analysis(v["analysis"], conf, v["name"], v["gps_manual"]) for v in S["store"].values()]
        history = attach_risk(history, located)

    if S["store"]:
        opts = {f"{i + 1}. {v['name']}": k for i, (k, v) in enumerate(S["store"].items())}
        pick = opts[st.selectbox("Image", list(opts))]
        item = S["store"][pick]; a = item["analysis"]
        det, seg, objs = view_at_conf(a, conf)
        rec = history[list(S["store"]).index(pick)]
        img = cv2.imread(item["path"])

        lc = st.columns([1, 1, 1, 1, 2])
        show_boxes = lc[0].toggle("Boxes", True); show_masks = lc[1].toggle("Masks", bool(seg or det.has_masks))
        show_lbl = lc[2].toggle("Labels", False); show_heat = lc[3].toggle("Heatmap", False)
        reveal = lc[4].slider("Original ◀▶ AI view", 0, 100, 60, help="Drag to sweep between the raw frame and the AI overlay")

        mats = [o.material_class for o in objs]
        ai = draw_detections(img, det.detections, show_boxes, False, show_lbl, material_labels=mats)
        if show_masks:
            m_src = seg.detections if seg else [d for d in det.detections if d.polygon]
            ai = draw_detections(ai, m_src, show_boxes=False, show_masks=True)
        if show_heat:
            ai = density_heatmap(ai, det.detections)
        x = int(img.shape[1] * reveal / 100)
        comp = img.copy(); comp[:, :x] = ai[:, :x]
        cv2.line(comp, (x, 0), (x, img.shape[0]), (0, 229, 192), max(2, img.shape[1] // 400))
        st.image(to_rgb(comp), width="stretch", caption=f"{a.image_size[0]}×{a.image_size[1]} px · {a.n_tiles} tile(s) · "
                 f"{a.inference_ms:.0f} ms · detector {a.model_name}" + (f" · segmenter {a.segmenter_name}" if a.segmenter_name else ""))

        k = st.columns(5)
        for c, (l, v, col) in zip(k, [("Plastic detected", "YES" if det.count else "NO", ui.ACCENT if det.count else "#22c55e"),
                                      ("Objects", det.count, "#e6edf7"), ("Avg confidence", f"{rec['average_confidence']}%", "#e6edf7"),
                                      ("Coverage", f"{rec['plastic_coverage_percent']}%", "#e6edf7"),
                                      ("Pollution", rec["pollution_level"], LEVEL_COLOR[rec["pollution_level"]])]):
            c.markdown(ui.kpi(l, v, col), unsafe_allow_html=True)
        st.markdown(ui.chip("coverage = true mask pixels" if rec["coverage_source"].startswith("mask") else
                            "coverage = bbox union (over-estimates)", "ok" if rec["coverage_source"].startswith("mask") else "warn") +
                    ui.chip(f"GPS: {rec['gps_source']}", "ok" if rec["gps_source"] != "simulated" else "warn") +
                    ui.chip(f"{rec['density_per_mpx']} objects / Mpx", "ok"), unsafe_allow_html=True)

        g1, g2, g3 = st.columns([1, 1, 1])
        with g1:
            if rec["risk_level"]:
                st.plotly_chart(ui.risk_gauge(rec["risk_level"], rec["risk_conf"]), width="stretch")
                st.caption(f"Risk by {rec['risk_model']} · **prototype / synthetic labels**")
        with g2:
            if rec["material_mix"]:
                st.plotly_chart(ui.donut(list(rec["material_mix"]), list(rec["material_mix"].values()), "Material mix"), width="stretch")
            else:
                st.info("No confident material labels (classifier not trained, or crops too small/uncertain).")
        with g3:
            if det.count:
                st.plotly_chart(ui.size_hist([d.box_area for d in det.detections]), width="stretch")

        if det.count:
            df = pd.DataFrame([{"#": i + 1, "confidence %": round(d.confidence * 100, 1), "w px": int(d.box_xyxy[2] - d.box_xyxy[0]),
                                "h px": int(d.box_xyxy[3] - d.box_xyxy[1]), "material": o.material_class or "—"}
                               for i, (d, o) in enumerate(zip(det.detections, objs))])
            e1, e2 = st.columns([2, 1])
            e1.dataframe(df, width="stretch", hide_index=True, height=260)
            n = e2.number_input("Zoom into object #", 1, det.count, 1)
            x1, y1, x2, y2 = [int(v) for v in det.detections[n - 1].box_xyxy]
            pad = max(12, (x2 - x1))
            crop = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
            e2.image(to_rgb(cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)) if max(crop.shape[:2]) < 120 else to_rgb(crop),
                     width="stretch")
    else:
        st.info("Nothing analysed yet — upload images above or press **Load samples**.")

# ═════════════ HOTSPOTS & ROUTES ═════════════
with t_map:
    if len(history) < 2:
        st.info("Analyse at least 2 images to cluster hotspots and plan a route.")
    else:
        import folium
        from folium.plugins import HeatMap, AntPath
        from streamlit_folium import st_folium

        c = st.columns(4)
        if c[0].button("✨ Auto-suggest ε"):
            S["eps"] = round(suggest_eps_km(located[["latitude", "longitude"]].values), 3); st.rerun()
        c[0].number_input("DBSCAN ε (km)", 0.05, 10.0, key="eps", step=0.05, **({} if "eps" in S else {"value": 0.6}))
        c[1].number_input("min samples", 1, 50, key="min_samples", **({} if "min_samples" in S else {"value": 2}))
        c[2].toggle("Weight by plastic count", key="weighted", **({} if "weighted" in S else {"value": False}),
                    help="A single very polluted image can form a hotspot on its own")
        urgency = c[3].slider("Urgency weighting", 0.0, 2.0, 0.3, 0.1, help="Visit CRITICAL hotspots earlier, at the cost of extra km")

        if summary.empty:
            st.warning("No dense clusters at this ε / min-samples. Increase ε or lower min samples.")
        else:
            cen = (float(located["latitude"].mean()), float(located["longitude"].mean()))
            with st.expander("🛑 No-fly zones & drone settings", expanded=False):
                zones_df = st.data_editor(pd.DataFrame([{"name": "zone 1", "lat": cen[0] + 0.004, "lon": cen[1] + 0.004, "radius_km": 0.0}]),
                                          num_rows="dynamic", width="stretch", key="zones")
                d1, d2, d3, d4 = st.columns(4)
                gens = d1.number_input("GA generations", 20, 1000, 200, 20)
                two_opt = d2.toggle("2-opt polish", True)
                speed = d3.number_input("Speed km/h", 10.0, 120.0, float(DRONE_SPEED_KMH))
                rng_km = d4.number_input("Max range km", 1.0, 100.0, float(DRONE_MAX_RANGE_KM))
                b1, b2 = st.columns(2)
                base_lat = b1.number_input("Base lat", value=cen[0], format="%.6f")
                base_lon = b2.number_input("Base lon", value=cen[1], format="%.6f")
            zones = [{"lat": float(z.lat), "lon": float(z.lon), "radius_km": float(z.radius_km), "name": z.name}
                     for z in zones_df.itertuples() if z.radius_km and z.radius_km > 0]
            route = genetic_route(summary.to_dict("records"), (base_lat, base_lon), generations=int(gens), two_opt=two_opt,
                                  urgency_weight=urgency, no_fly_zones=zones, max_range_km=rng_km, speed_kmh=speed)

            m = folium.Map(location=cen, zoom_start=14, tiles="OpenStreetMap")
            folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                             attr="Esri World Imagery", name="Satellite").add_to(m)
            HeatMap([[r.latitude, r.longitude, max(r.plastic_count, 1)] for r in located.itertuples()], radius=28, blur=22,
                    name="Plastic heat").add_to(m)
            for r in located.itertuples():
                folium.CircleMarker([r.latitude, r.longitude], radius=5, weight=1, fill=True, fill_opacity=.9,
                                    color=LEVEL_COLOR[r.pollution_level], tooltip=f"{r.image_name}: {r.plastic_count} objects "
                                    f"({'simulated' if r.simulated else r.gps_source} GPS)").add_to(m)
            for h in summary.itertuples():
                col = {"Critical": "#ef4444", "High": "#f97316", "Medium": "#eab308", "Low": "#22c55e"}[h.density_label]
                if len(h.hull) >= 3:
                    folium.Polygon(h.hull, color=col, weight=2, fill=True, fill_opacity=.15).add_to(m)
                folium.Marker([h.latitude, h.longitude], tooltip=f"{h.hotspot_label} · {int(h.total_plastic_count)} plastic · {h.density_label}",
                              icon=folium.DivIcon(html=f'<div style="background:{col};color:#000;font-weight:700;border-radius:12px;'
                                                       f'padding:1px 8px;white-space:nowrap">{h.hotspot_label.split("#")[1]}</div>')).add_to(m)
            for z in zones:
                folium.Circle([z["lat"], z["lon"]], radius=z["radius_km"] * 1000, color="#ef4444", fill=True, fill_opacity=.25,
                              tooltip=f"No-fly: {z['name']}").add_to(m)
            folium.Marker([base_lat, base_lon], tooltip="Base station", icon=folium.Icon(color="green", icon="home")).add_to(m)
            for leg in route["legs"]:
                AntPath([list(p) for p in leg], color="#00e5c0", weight=4, delay=900, dash_array=[12, 24]).add_to(m)
            folium.LayerControl().add_to(m)
            st_folium(m, height=520, width=None, returned_objects=[])
            if any(located["simulated"]):
                st.markdown(ui.chip("some points use SIMULATED coordinates — upload GPS-tagged images or set manual GPS for real positions"),
                            unsafe_allow_html=True)

            r = st.columns(5)
            for col, (l, v) in zip(r, [("Route length", f"{route['total_distance_km']} km"), ("Flight time", f"{route['estimated_minutes']} min"),
                                       ("vs nearest-neighbour", f"−{route['improvement_vs_naive_pct']}%"),
                                       ("Critical covered", route["critical_hotspots_covered"]),
                                       ("Battery range", "✅ OK" if route["within_range"] else "⚠️ exceeds")]):
                col.markdown(ui.kpi(l, v), unsafe_allow_html=True)
            st.write("**Visit order:** " + " ➜ ".join(route["route"]))
            x1, x2 = st.columns([2, 1])
            x1.plotly_chart(ui.ga_curve(route["history"]), width="stretch")
            x2.dataframe(summary[["hotspot_label", "n_detections", "total_plastic_count", "avg_coverage_percent", "density_label", "severity_score"]],
                         width="stretch", hide_index=True)
            d1, d2 = st.columns(2)
            d1.download_button("⬇ Hotspots GeoJSON", json.dumps(hotspots_geojson(summary)), "hotspots.geojson", "application/geo+json")
            d2.download_button("⬇ Route JSON", json.dumps({k: v for k, v in route.items() if k != "legs"}, default=float), "route.json")

# ═════════════ ANALYTICS ═════════════
with t_an:
    if not history:
        st.info("No data yet.")
    else:
        df = pd.DataFrame(history)
        a1, a2, a3 = st.columns(3)
        a1.plotly_chart(ui.donut(*zip(*df["pollution_level"].value_counts().items()), "Pollution level",
                                 [LEVEL_COLOR[x] for x in df["pollution_level"].value_counts().index]), width="stretch")
        rc = df["risk_level"].dropna().value_counts()
        if len(rc):
            a2.plotly_chart(ui.donut(list(rc.index), list(rc.values), "Risk level (synthetic)", [LEVEL_COLOR[x] for x in rc.index]), width="stretch")
        ev = df["environment"].value_counts()
        a3.plotly_chart(ui.donut(list(ev.index), list(ev.values), "Environment"), width="stretch")
        if len(df) >= 3:
            from src.clustering.kmeans_pollution import fit_pollution_clusters
            try:
                lab, meta = fit_pollution_clusters(df.rename(columns={"object_count": "plastic_count"}))
                k1, k2 = st.columns([3, 2])
                k1.plotly_chart(ui.cluster_3d(lab), width="stretch")
                k2.plotly_chart(ui.k_curves(meta), width="stretch")
                k2.dataframe(pd.DataFrame(meta["centroids"]).round(2), width="stretch")
            except Exception as e:
                st.warning(f"K-Means needs more variety: {e}")
        else:
            st.info("K-Means groups appear once 3+ images are analysed.")
        meta = load_json(RISK_MODEL_META_PATH)
        if meta:
            best = meta["results"].get(meta["best_model"], {})
            if best.get("feature_importance"):
                st.plotly_chart(ui.importance_bar(best["feature_importance"], f"What drives risk ({meta['best_model']})"), width="stretch")
            if meta.get("warning"):
                st.warning(meta["warning"])

# ═════════════ MODEL ARENA ═════════════
with t_arena:
    st.markdown("#### Model zoo")
    cols = st.columns(len(zoo))
    for c, m in zip(cols, zoo):
        c.markdown(f'<div class="node {"on" if m["available"] else "off"}"><b>{m["label"]}</b><span>{m["role"]}</span><br>'
                   f'{ui.chip("ready · %s MB" % m["size_mb"], "ok") if m["available"] else ui.chip("not trained", "off")}</div>',
                   unsafe_allow_html=True)
    rep = load_json(MODEL_COMPARISON_REPORT)
    if rep:
        ok = [dict(v, key=k) for k, v in rep["models"].items() if v.get("status") == "ok"]
        st.caption(f"Evaluated {rep['eval_set']['n_images']} images from {rep['eval_set']['n_unique_scenes']} unique scenes. {rep['eval_set']['note']}")
        if ok:
            st.plotly_chart(ui.arena_bars(ok), width="stretch")
            st.dataframe(pd.DataFrame([{"model": m["label"], "precision": m["precision"], "recall": m["recall"], "F1": m["f1"],
                                        "count MAE": m["count_mae"], "latency ms": m["latency_ms"],
                                        "pixel IoU (weak GT)": m.get("pixel", {}).get("iou")} for m in ok]), width="stretch", hide_index=True)
        for k, v in rep["models"].items():
            if v.get("status") != "ok":
                st.markdown(f"**{v['label']}** — {v['status']}: `{v.get('train_cmd') or v.get('error')}`")
    else:
        st.info("No comparison yet. After training, run `python compare_models.py` (or `train_all.py`) — real numbers will appear here.")
        legacy = load_json(os.path.join(REPORTS_DIR, "evaluation_report.json")) or {}
        if legacy.get("detector", {}).get("mAP50"):
            d = legacy["detector"]
            st.markdown(f"Shipped YOLOv8m, measured earlier on the 15 validation images (5 unique scenes): precision **{d['precision']:.3f}**, "
                        f"recall **{d['recall']:.3f}**, mAP50 **{d['mAP50']:.3f}**, mAP50-95 **{d['mAP50-95']:.3f}**. Indicative only.")
    st.markdown("#### Material classifier")
    ce = load_json(CLASSIFIER_EVAL_REPORT)
    hist = load_json(os.path.join(CLASSIFIER_MODEL_DIR, "training_history.json"))
    if ce:
        st.json(ce, expanded=False)
    if hist and len(hist) > 1:
        st.plotly_chart(ui.history_curve(hist, "train_acc", "val_acc", "Classifier training"), width="stretch")
    elif hist:
        st.warning("The shipped classifier was trained for 1 epoch from random weights (~31% test accuracy). "
                   "Run `python train_classifier.py --epochs 25 --grouped` on your machine.")

# ═════════════ ALERTS ═════════════
with t_al:
    al = alerts_from(history)
    if not history:
        st.info("No data yet.")
    elif not al:
        st.success("No HIGH / CRITICAL alerts.")
    for a_ in al:
        col = LEVEL_COLOR[a_["severity"]]
        st.markdown(f'<div class="alert" style="border-color:{col}"><b style="color:{col}">{a_["severity"]}</b> · {a_["image_name"]} · '
                    f'{a_["object_count"]} objects · {a_["plastic_coverage_percent"]}% coverage · risk {a_["risk_level"]}<br>'
                    f'<span style="color:#9db3d1">{a_["action"]}</span></div>', unsafe_allow_html=True)
    if history:
        st.download_button("⬇ Session report (CSV)", pd.DataFrame(history).drop(columns=["material_mix"]).to_csv(index=False), "session_report.csv")
