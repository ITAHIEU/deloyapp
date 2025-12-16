import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import folium
from streamlit_folium import st_folium
import joblib
from math import radians, cos, sin, asin, sqrt
import os
import time
import heapq

# ================= CONFIG =================
CONFIG = {
    "DATA_PATH": "data/final_training_data.csv",
    "MAPPING_PATH": "data/node_mapping.json",
    "MODEL_PATH": "checkpoints/model_best_val.pt",
    "SCALER_PATH": "data/scaler.pkl",

    "EMBED_DIM": 128,
    "HIDDEN_DIM": 512,

    "NEAREST_MAX_KM": 0.5,

    # AI search params
    "AI_TOP_ACTIONS": 24,        # top theo Q
    "AI_K_HEUR": 12,             # top theo heuristic gần đích
    "AI_K_COST": 12,             # top theo cost thấp
    "AI_K_RAND": 6,              # random thêm để chống Q sai
    "AI_MAX_EXPANSIONS": 20000,  # số lần mở rộng tối đa
    "AI_PRUNE_ALPHA": 1.6,       # prune theo Dijkstra * alpha
    "HEURISTIC_SPEED_KMH": 35.0, # dùng để đổi khoảng cách -> thời gian heuristic
    "AI_ALLOW_FALLBACK": True,   # demo: AI fail thì fallback Dijkstra
}

device = torch.device("cpu")


# ================= 1. MODEL =================
class QNetwork(nn.Module):
    def __init__(self, num_nodes, edge_feat_dim, embed_dim, hidden_dim):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, embed_dim)
        input_dim = (embed_dim * 4) + edge_feat_dim

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)

        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, curr, prev, dest, next_node, edge_feats):
        c_emb = self.node_emb(curr)
        p_emb = self.node_emb(prev)
        d_emb = self.node_emb(dest)
        n_emb = self.node_emb(next_node)

        x = torch.cat([c_emb, p_emb, d_emb, n_emb, edge_feats], dim=-1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        return self.fc3(x)


# ================= 2. UTILITIES =================
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    return 6371 * c

def format_time(seconds):
    seconds = float(seconds or 0.0)
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}:{secs:02d}"

def _infer_num_nodes(node_map: dict) -> int:
    # ưu tiên max(values)+1 nếu values là số
    vals = []
    ok_vals = True
    for v in node_map.values():
        try:
            vals.append(int(v))
        except:
            ok_vals = False
            break
    if ok_vals and vals:
        return max(vals) + 1

    # thử max(keys)+1 nếu keys là số
    keys = []
    ok_keys = True
    for k in node_map.keys():
        try:
            keys.append(int(k))
        except:
            ok_keys = False
            break
    if ok_keys and keys:
        return max(keys) + 1

    return len(node_map)


@st.cache_resource(show_spinner=False)
def load_system():
    required_files = {
        "CSV Data": CONFIG["DATA_PATH"],
        "Node Mapping": CONFIG["MAPPING_PATH"],
        "Model Weights": CONFIG["MODEL_PATH"],
        "Scaler": CONFIG["SCALER_PATH"]
    }

    missing = []
    for name, path in required_files.items():
        if not os.path.exists(path):
            missing.append(f"- {name}: `{path}`")

    if missing:
        st.error("### ❌ Thiếu files cần thiết:\n" + "\n".join(missing))
        st.info("""
        **📁 Cấu trúc thư mục cần có:**
        ```
        project/
        ├── app.py
        ├── data/
        │   ├── final_training_data.csv
        │   ├── node_mapping.json
        │   └── scaler.pkl
        └── checkpoints/
            └── model_best_val.pt
        ```
        """)
        st.stop()

    progress = st.progress(0, text="Loading...")

    try:
        progress.progress(10, text="Loading CSV...")
        df = pd.read_csv(CONFIG["DATA_PATH"])

        progress.progress(20, text="Loading node mapping...")
        with open(CONFIG["MAPPING_PATH"], "r") as f:
            node_map = json.load(f)
        num_nodes = _infer_num_nodes(node_map)

        progress.progress(30, text="Loading scaler...")
        scaler = joblib.load(CONFIG["SCALER_PATH"])

        # ✅ FIX: sort TRƯỚC khi inverse_transform để mọi thứ khớp index
        progress.progress(40, text="Sorting data...")
        if "from_node" not in df.columns or "to_node" not in df.columns:
            st.error("❌ CSV thiếu from_node/to_node")
            st.stop()
        df = df.sort_values(["from_node", "to_node"]).reset_index(drop=True)

        progress.progress(50, text="Inverse transform...")
        scale_cols = [
            "length_m", "lanes", "exact_hour", "current_speed_kmh",
            "reference_speed_kmh", "travel_time_current_s",
            "travel_time_reference_s", "delay_seconds", "congestion_ratio",
            "confidence_score", "from_lat", "from_lon", "to_lat", "to_lon",
        ]
        missing_cols = [c for c in scale_cols if c not in df.columns]
        if missing_cols:
            st.error(f"❌ CSV thiếu columns: {missing_cols}")
            st.stop()

        inv = scaler.inverse_transform(df[scale_cols].values)

        lat_idx = scale_cols.index("from_lat")
        lon_idx = scale_cols.index("from_lon")
        to_lat_idx = scale_cols.index("to_lat")
        to_lon_idx = scale_cols.index("to_lon")
        time_idx = scale_cols.index("travel_time_current_s")

        # coords
        node_coords = {}
        for i, row in df.iterrows():
            u = int(row["from_node"])
            v = int(row["to_node"])
            if u < 0 or v < 0 or u >= num_nodes or v >= num_nodes:
                continue

            if u not in node_coords:
                node_coords[u] = (float(inv[i, lat_idx]), float(inv[i, lon_idx]))
            if v not in node_coords:
                node_coords[v] = (float(inv[i, to_lat_idx]), float(inv[i, to_lon_idx]))

        progress.progress(65, text="Building graph + features...")
        cost_col = "travel_time_current_s"
        exclude_cols = ["from_node", "to_node", cost_col]
        feat_cols = [c for c in df.columns if c not in exclude_cols]

        # ⚠️ bảo vệ: không cho object/string lọt vào features
        non_numeric = [c for c in feat_cols if (df[c].dtype == "object")]
        if non_numeric:
            st.error(
                "❌ Dữ liệu feature có cột dạng text/object nên không thể feed vào model.\n"
                f"Các cột lỗi: {non_numeric}\n\n"
                "👉 Hãy đảm bảo CSV inference có cùng feature numeric như lúc train (đã encode/one-hot)."
            )
            st.stop()

        edge_index_all = df[["from_node", "to_node"]].values.astype(np.int64)
        real_costs_all = inv[:, time_idx].astype(np.float32)

        edge_cost_scaled = df[cost_col].values.astype(np.float32)
        cmin, cmax = float(edge_cost_scaled.min()), float(edge_cost_scaled.max())
        edge_cost01 = (edge_cost_scaled - cmin) / ((cmax - cmin) + 1e-6)

        base_feats = df[feat_cols].values.astype(np.float32)
        edge_feats_all = np.concatenate([base_feats, edge_cost01[:, None]], axis=1).astype(np.float32)

        valid = (
            (edge_index_all[:, 0] >= 0) & (edge_index_all[:, 1] >= 0) &
            (edge_index_all[:, 0] < num_nodes) & (edge_index_all[:, 1] < num_nodes)
        )

        edge_index = edge_index_all[valid]
        real_costs = real_costs_all[valid]
        edge_feats = edge_feats_all[valid]

        out_edges = [[] for _ in range(num_nodes)]
        G = nx.DiGraph()
        for idx, (u, v) in enumerate(edge_index):
            u = int(u); v = int(v)
            out_edges[u].append(idx)
            w = float(max(0.1, real_costs[idx]))
            G.add_edge(u, v, weight=w)

        progress.progress(85, text="Loading model...")
        edge_feat_dim = int(edge_feats.shape[1])
        model = QNetwork(num_nodes, edge_feat_dim, CONFIG["EMBED_DIM"], CONFIG["HIDDEN_DIM"])
        state_dict = torch.load(CONFIG["MODEL_PATH"], map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        progress.progress(100, text="Done!")
        time.sleep(0.2)
        progress.empty()

        return {
            "node_coords": node_coords,
            "G": G,
            "model": model,
            "edge_index": edge_index,
            "edge_feats": edge_feats,
            "out_edges": out_edges,
            "real_costs": real_costs,
            "num_nodes": num_nodes,
            "num_edges": int(edge_index.shape[0]),
        }

    except Exception as e:
        progress.empty()
        st.error(f"❌ **Lỗi khi load hệ thống:**\n```\n{str(e)}\n```")
        st.stop()


# ================= 3. PATHFINDING =================
def find_nearest_node(coords, lat, lon, max_dist_km=0.5):
    min_dist = float("inf")
    nearest_node = None
    for node, (nlat, nlon) in coords.items():
        dist = haversine(lon, lat, nlon, nlat)
        if dist < min_dist:
            min_dist = dist
            nearest_node = node
    if min_dist > max_dist_km:
        return None, min_dist
    return nearest_node, min_dist


def run_dijkstra(res, start, dest):
    try:
        path = nx.shortest_path(res["G"], start, dest, weight="weight")
        total_time = nx.shortest_path_length(res["G"], start, dest, weight="weight")
        return path, float(total_time)
    except nx.NetworkXNoPath:
        return None, 0.0
    except Exception:
        return None, 0.0


def _heuristic_time_s(res, node, dest):
    if node not in res["node_coords"] or dest not in res["node_coords"]:
        return 0.0
    nlat, nlon = res["node_coords"][node]
    dlat, dlon = res["node_coords"][dest]
    km = haversine(nlon, nlat, dlon, dlat)
    return float(km * 3600.0 / CONFIG["HEURISTIC_SPEED_KMH"])


def _ai_best_first(res, start, dest, mode="max", baseline_time=None):
    """
    Hybrid Best-First (A* like):
    - Candidates = top-Q + top-heuristic + top-lowcost + random
    - Priority = g + h
    - Prune if g > baseline * alpha
    - No cycle: không quay lại node đã có trong path
    """
    start = int(start); dest = int(dest)
    if start == dest:
        return [start], 0.0, "Trivial"

    hard_limit = None
    if baseline_time is not None and baseline_time > 0:
        hard_limit = float(baseline_time * CONFIG["AI_PRUNE_ALPHA"])

    def h(n):
        return _heuristic_time_s(res, n, dest)

    pq = [(h(start), 0.0, start, start, (start,))]  # (f, g, curr, prev, path_tuple)
    best_g = {(start, start): 0.0}
    expansions = 0

    while pq and expansions < CONFIG["AI_MAX_EXPANSIONS"]:
        f, g, curr, prev, path = heapq.heappop(pq)
        expansions += 1

        if hard_limit is not None and g > hard_limit:
            continue

        if curr == dest:
            return list(path), float(g), f"Success ({mode}-Q, expansions={expansions})"

        candidates = res["out_edges"][curr]
        if not candidates:
            continue

        next_nodes = np.array([int(res["edge_index"][i][1]) for i in candidates], dtype=np.int64)
        step_costs = np.array([float(max(0.1, res["real_costs"][i])) for i in candidates], dtype=np.float32)

        # batch Q
        with torch.no_grad():
            n = len(candidates)
            curr_t = torch.full((n,), curr, dtype=torch.long)
            prev_t = torch.full((n,), prev, dtype=torch.long)
            dest_t = torch.full((n,), dest, dtype=torch.long)
            next_t = torch.tensor(next_nodes, dtype=torch.long)
            feats = torch.tensor(res["edge_feats"][candidates], dtype=torch.float32)
            q = res["model"](curr_t, prev_t, dest_t, next_t, feats).squeeze(-1).cpu().numpy()

        order_q = np.argsort(-q) if mode == "max" else np.argsort(q)
        h_next = np.array([h(int(nn)) for nn in next_nodes], dtype=np.float32)
        order_h = np.argsort(h_next)
        order_c = np.argsort(step_costs)

        kq = min(CONFIG["AI_TOP_ACTIONS"], len(candidates))
        kh = min(CONFIG["AI_K_HEUR"], len(candidates))
        kc = min(CONFIG["AI_K_COST"], len(candidates))

        chosen = set()
        for idx in order_q[:kq]:
            chosen.add(int(idx))
        for idx in order_h[:kh]:
            chosen.add(int(idx))
        for idx in order_c[:kc]:
            chosen.add(int(idx))

        remaining = [i for i in range(len(candidates)) if i not in chosen]
        if remaining and CONFIG["AI_K_RAND"] > 0:
            np.random.shuffle(remaining)
            for idx in remaining[: min(CONFIG["AI_K_RAND"], len(remaining))]:
                chosen.add(int(idx))

        for j in chosen:
            edge_idx = candidates[j]
            nxt = int(res["edge_index"][edge_idx][1])

            if nxt in path:
                continue

            newg = g + float(step_costs[j])
            if hard_limit is not None and newg > hard_limit:
                continue

            state_key = (nxt, curr)
            old = best_g.get(state_key)
            if old is not None and newg >= old - 1e-6:
                continue
            best_g[state_key] = newg

            newf = newg + float(h_next[j])
            heapq.heappush(pq, (newf, newg, nxt, curr, path + (nxt,)))

    return None, 0.0, f"Fail ({mode}-Q, expansions={expansions}, pruned_limit={hard_limit})"


def run_ai(res, start, dest, baseline_time=None):
    """
    Return: (path, time, reason, used_fallback)
    """
    p1, t1, r1 = _ai_best_first(res, start, dest, mode="max", baseline_time=baseline_time)
    p2, t2, r2 = _ai_best_first(res, start, dest, mode="min", baseline_time=baseline_time)

    ok1 = p1 is not None
    ok2 = p2 is not None

    if ok1 and ok2:
        if t1 <= t2:
            return p1, t1, r1, False
        return p2, t2, r2, False
    if ok1:
        return p1, t1, r1, False
    if ok2:
        return p2, t2, r2, False

    if CONFIG.get("AI_ALLOW_FALLBACK", True):
        dpath, dtime = run_dijkstra(res, int(start), int(dest))
        if dpath:
            return dpath, dtime, f"AI failed ({r1} / {r2}) → fallback Dijkstra", True

    return None, 0.0, f"AI failed ({r1} / {r2})", False


# ================= 4. UI =================
st.set_page_config(page_title="Traffic AI - Quận 7", page_icon="🚗", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stat-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🚗 Hệ thống Điều hướng Giao thông AI - Quận 7</div>', unsafe_allow_html=True)

with st.spinner("⏳ Đang khởi động hệ thống..."):
    res = load_system()

# Session state
if "start_point" not in st.session_state:
    st.session_state.start_point = None
if "dest_point" not in st.session_state:
    st.session_state.dest_point = None
if "results" not in st.session_state:
    st.session_state.results = None
if "map_version" not in st.session_state:
    st.session_state.map_version = 0

# Sidebar
with st.sidebar:
    st.header("⚙️ Điều khiển")

    st.subheader("📊 Thông tin hệ thống")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Nodes", f"{res['num_nodes']:,}")
    with c2:
        st.metric("Edges", f"{res['num_edges']:,}")

    st.divider()

    st.subheader("📍 Hướng dẫn")
    st.info(
        "**Bước 1:** Click chọn **điểm xuất phát** (🟢)\n\n"
        "**Bước 2:** Click chọn **điểm đến** (🔴)\n\n"
        "**Bước 3:** Nhấn **🚀 TÌM ĐƯỜNG**"
    )

    st.divider()

    st.subheader("🗺️ Hiển thị đường")
    display_mode = st.radio(
        "Chọn đường hiển thị:",
        ["Cả hai", "Chỉ AI", "Chỉ Dijkstra"],
        horizontal=True
    )

    st.divider()

    st.subheader("📌 Trạng thái")
    start_node = None
    dest_node = None

    if st.session_state.start_point:
        lat, lon = st.session_state.start_point
        start_node, dist = find_nearest_node(res["node_coords"], lat, lon, CONFIG["NEAREST_MAX_KM"])
        if start_node is not None:
            st.success(f"🟢 **Xuất phát:** Node {start_node}\n(Cách {dist*1000:.0f}m)")
        else:
            st.warning(f"⚠️ Không tìm thấy node gần đây (>{dist:.2f}km)")
    else:
        st.info("🟢 Chưa chọn điểm xuất phát")

    if st.session_state.dest_point:
        lat, lon = st.session_state.dest_point
        dest_node, dist = find_nearest_node(res["node_coords"], lat, lon, CONFIG["NEAREST_MAX_KM"])
        if dest_node is not None:
            st.success(f"🔴 **Đích:** Node {dest_node}\n(Cách {dist*1000:.0f}m)")
        else:
            st.warning(f"⚠️ Không tìm thấy node gần đây (>{dist:.2f}km)")
    else:
        st.info("🔴 Chưa chọn điểm đến")

    st.divider()
    b1, b2 = st.columns(2)

    with b1:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.start_point = None
            st.session_state.dest_point = None
            st.session_state.results = None
            st.session_state.map_version += 1
            st.rerun()

    with b2:
        can_run = (start_node is not None and dest_node is not None and start_node != dest_node)
        if st.button("🚀 TÌM ĐƯỜNG", disabled=not can_run, use_container_width=True, type="primary"):
            with st.spinner("🧠 Đang tính toán..."):
                d_path, d_time = run_dijkstra(res, int(start_node), int(dest_node))

                t0 = time.time()
                a_path, a_time, a_reason, a_fallback = run_ai(
                    res, int(start_node), int(dest_node), baseline_time=d_time
                )
                ai_compute_time = time.time() - t0

                st.session_state.results = {
                    "dijkstra": {"path": d_path, "time": d_time},
                    "ai": {
                        "path": a_path,
                        "time": a_time,
                        "reason": a_reason,
                        "compute_time": ai_compute_time,
                        "fallback": a_fallback,
                    }
                }
                st.session_state.map_version += 1
            st.rerun()

# ===== MAP =====
m = folium.Map(location=[10.7340, 106.7216], zoom_start=14, tiles="OpenStreetMap")

# Ranh giới Quận 7 - chỉ vẽ đường viền để không chặn click
district7_boundary = [
    [10.7550, 106.6950],  # Điểm Bắc
    [10.7600, 106.7100],  # Điểm Đông Bắc
    [10.7500, 106.7350],  # Điểm Đông
    [10.7350, 106.7450],  # Điểm Đông Nam 1
    [10.7200, 106.7500],  # Điểm Đông Nam 2
    [10.7000, 106.7450],  # Điểm Nam Đông
    [10.6950, 106.7200],  # Điểm Nam
    [10.7000, 106.6900],  # Điểm Tây Nam
    [10.7200, 106.6850],  # Điểm Tây
    [10.7400, 106.6900],  # Điểm Tây Bắc
    [10.7550, 106.6950],  # Quay về điểm đầu
]

folium.PolyLine(
    locations=district7_boundary,
    color="#667eea",
    weight=3,
    opacity=0.7,
    dash_array="10, 5",
    tooltip="<b>Ranh giới Quận 7</b>"
).add_to(m)

if st.session_state.start_point:
    folium.Marker(
        st.session_state.start_point,
        popup="<b>Điểm xuất phát</b>",
        icon=folium.Icon(color="green", icon="play", prefix="fa")
    ).add_to(m)

if st.session_state.dest_point:
    folium.Marker(
        st.session_state.dest_point,
        popup="<b>Điểm đến</b>",
        icon=folium.Icon(color="red", icon="stop", prefix="fa")
    ).add_to(m)

if st.session_state.results:
    results = st.session_state.results

    # Dijkstra path - chỉ hiển thị nếu được chọn
    if (display_mode in ["Cả hai", "Chỉ Dijkstra"]) and results["dijkstra"]["path"]:
        d_coords = [res["node_coords"][n] for n in results["dijkstra"]["path"] if n in res["node_coords"]]
        if len(d_coords) >= 2:
            folium.PolyLine(
                d_coords,
                color="#0066FF",
                weight=6,
                opacity=0.8,
                popup=f"<b>🔵 Dijkstra</b><br>Time: {format_time(results['dijkstra']['time'])}"
            ).add_to(m)

    # AI / Fallback path - chỉ hiển thị nếu được chọn
    if (display_mode in ["Cả hai", "Chỉ AI"]) and results["ai"]["path"]:
        a_coords = [res["node_coords"][n] for n in results["ai"]["path"] if n in res["node_coords"]]
        if len(a_coords) >= 2:
            is_fb = results["ai"].get("fallback", False)
            folium.PolyLine(
                a_coords,
                color="#FF00FF" if is_fb else "#FF0000",
                weight=4,
                opacity=0.9,
                dash_array="6, 10" if is_fb else None,
                popup=f"<b>{'🛟 Fallback' if is_fb else '🔴 AI Path'}</b><br>"
                      f"Time: {format_time(results['ai']['time'])}<br>{results['ai']['reason']}"
            ).add_to(m)

    # ===== Result cards =====
    st.subheader("📊 Kết quả so sánh")

    col1, col2, col3 = st.columns(3)

    with col1:
        if results["dijkstra"]["path"]:
            st.markdown(f"""
            <div class="stat-box">
                <h3>📘 Dijkstra</h3>
                <h2>{format_time(results["dijkstra"]["time"])}</h2>
                <p>{len(results["dijkstra"]["path"])} nodes</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.error("❌ Dijkstra: Không có đường đi")

    with col2:
        if results["ai"]["path"]:
            is_fb = results["ai"].get("fallback", False)
            title = "🛟 Fallback (Dijkstra)" if is_fb else "🤖 AI Model"
            grad = "linear-gradient(135deg, #c3cfe2 0%, #c3cfe2 100%)" if is_fb else "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)"
            st.markdown(f"""
            <div class="stat-box" style="background: {grad};">
                <h3>{title}</h3>
                <h2>{format_time(results["ai"]["time"])}</h2>
                <p>{len(results["ai"]["path"])} nodes</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.error(f"❌ AI: {results['ai']['reason']}")

    with col3:
        # Chỉ tính hiệu suất nếu AI thật (không fallback)
        if (results["dijkstra"]["path"] and results["ai"]["path"]
            and results["dijkstra"]["time"] > 0 and (not results["ai"].get("fallback", False))):
            ratio = results["ai"]["time"] / results["dijkstra"]["time"]
            efficiency = (1 - ratio) * 100

            if ratio <= 1.05:
                color = "green"; verdict = "Tuyệt vời! 🎉"
            elif ratio <= 1.15:
                color = "orange"; verdict = "Tốt 👍"
            else:
                color = "red"; verdict = "Cần cải thiện 🔧"

            st.markdown(f"""
            <div class="stat-box" style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);">
                <h3>📈 Hiệu suất</h3>
                <h2 style="color: {color};">{efficiency:+.1f}%</h2>
                <p>{verdict}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="stat-box" style="background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);">
                <h3>📈 Hiệu suất</h3>
                <h2 style="color: #333;">N/A</h2>
                <p>{'AI fallback → không đánh giá' if results["ai"].get("fallback", False) else 'Thiếu dữ liệu'}</p>
            </div>
            """, unsafe_allow_html=True)

    with st.expander("🔍 Phân tích chi tiết"):
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**📘 Dijkstra**")
            if results["dijkstra"]["path"]:
                st.write(f"- ⏱️ Thời gian: {format_time(results['dijkstra']['time'])}")
                st.write(f"- 📍 Số nodes: {len(results['dijkstra']['path'])}")
            else:
                st.error("❌ Không tìm thấy đường")

        with c2:
            st.markdown("**🤖 AI / Fallback**")
            if results["ai"]["path"]:
                st.write(f"- ⏱️ Thời gian: {format_time(results['ai']['time'])}")
                st.write(f"- 📍 Số nodes: {len(results['ai']['path'])}")
                st.write(f"- ⚡ Compute time: {results['ai']['compute_time']*1000:.1f}ms")
                st.write(f"- 🧾 Reason: {results['ai']['reason']}")
                st.write(f"- 🧷 Fallback: {results['ai'].get('fallback', False)}")
            else:
                st.error(f"❌ {results['ai']['reason']}")

# Render map
output = st_folium(
    m,
    width=1400,
    height=650,
    returned_objects=["last_clicked"],
    key=f"map_{st.session_state.map_version}"
)

# Handle clicks
if output and output.get("last_clicked"):
    clicked_coords = (output["last_clicked"]["lat"], output["last_clicked"]["lng"])
    if st.session_state.start_point is None:
        st.session_state.start_point = clicked_coords
        st.rerun()
    elif st.session_state.dest_point is None:
        st.session_state.dest_point = clicked_coords
        st.rerun()

# Footer
st.divider()
st.markdown(f"""
<div style="text-align: center; color: gray; padding: 1rem;">
    <p>🚗 Traffic AI Demo | <b>Blue = Dijkstra</b> | <b>Red = AI</b> | <b>Purple dashed = Fallback</b></p>
    <p>AI: Hybrid Best-First (top-Q + heuristic + lowcost + random) | prune = Dijkstra × {CONFIG["AI_PRUNE_ALPHA"]}</p>
</div>
""", unsafe_allow_html=True)
