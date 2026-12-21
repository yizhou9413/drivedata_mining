"""Hybrid taxonomy (fixed core dimensions + natural-language summary + open tags)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

# Fixed core dimensions with concise Chinese descriptions for VLM grounding.
TAXONOMY_SPEC: Dict[str, Dict[str, str]] = {
    "road_type": {
        "highway_expressway": "全封闭高速公路（高护栏、高速绿牌、无红绿灯/非机动车/路边停车）",
        "urban_elevated": "高架桥上层主线（视野开阔在桥面之上，绝不包含高架桥下方的地面辅路）",
        "under_elevated_road": "高架桥下地面道路（头顶可见高架桥底板与两侧桥墩）",
        "urban_main_road": "城市地面主干道（多车道、有路口/红绿灯/绿化带）",
        "urban_side_road": "城市支路/辅道/工业物流园窄路/小区周边道路",
        "ramp_connector": "匝道/立交上下桥连接道",
        "tunnel": "封闭隧道内部或隧道洞门进出段",
        "bridge_viaduct": "跨河/跨线桥梁路面",
        "toll_plaza": "收费站广场/ETC车道",
        "parking_internal": "停车场/园区内部道路",
        "rural_road": "乡村/郊区/国省道无中心隔离道路",
        "other": "其他无法归类的道路类型",
    },
    "road_structure": {
        "straight": "常规直行路段",
        "curve_bend": "明显弯道/大曲率转弯路段",
        "intersection_crossroads": "平交十字路口（含停止线/斑马线/信号灯）",
        "t_junction": "丁字路口/三岔路口",
        "roundabout": "环岛",
        "ramp_split_diverge": "高速/快速路分流口（可见Y型分叉、导流鱼肚线或分流鼻端）",
        "ramp_merge_converge": "高速/快速路汇流口（加速车道/匝道汇入主路）",
        "lane_split_or_merge": "普通车道数增减/车道合并变窄",
        "u_turn_opening": "掉头口/中央分隔带掉头缺口",
        "narrow_road": "道路变窄/无标线窄通道",
    },
    "ego_maneuver": {
        "go_straight": "沿车道直行/巡航",
        "lane_change_left": "向左变道",
        "lane_change_right": "向右变道",
        "turn_left": "路口左转",
        "turn_right": "路口右转",
        "u_turn": "掉头",
        "merge_onto_mainline": "自车从匝道/辅道汇入主路",
        "exit_to_ramp": "自车驶离主路进入匝道",
        "stop_or_creeping": "停车等待/红灯驻车/低速蠕行",
        "detour_around_obstacle": "绕行障碍物/锥桶/施工占道借道",
    },
    "lighting": {
        "daylight": "白天晴朗或正常自然光",
        "overcast": "阴天/低对比度漫射光",
        "dusk_dawn": "黄昏/黎明低太阳角度",
        "night_lit": "夜间有路灯照明",
        "night_dark": "夜间无路灯或极暗路段",
        "tunnel_portal_transition": "隧道进出明暗剧烈过渡",
        "strong_glare": "强逆光/对向远光灯眩光",
    },
    "weather_surface": {
        "dry": "晴好/干燥路面",
        "rain_wet": "降雨或明显湿滑反光路面",
        "standing_water": "明显积水/水洼",
        "fog_haze": "大雾/浓霾低能见度",
        "snow_ice": "冰雪路面",
    },
    "special_elements": {
        "construction_zone": "道路施工区域/围挡占道",
        "traffic_cones_barriers": "锥桶/水马/防撞桶阵列",
        "gore_chevron_marking": "导流线/鱼肚线（V型斜纹标线）",
        "faded_or_double_markings": "新旧重叠标线/磨损不清标线",
        "heavy_congestion": "明显交通拥堵/多车缓行排队",
        "dense_vru_pedestrians_cyclists": "密集行人/两轮车/非机动车混行",
        "large_truck_or_special_vehicle": "大型货车/挂车/工程特种车临近",
        "cut_in_or_close_vehicle": "旁车加塞切入/近距离交互车辆",
        "roadside_parking_occlusion": "路侧违停或排停车辆遮挡视线",
        "camera_blur_or_raindrop": "镜头雨滴/污渍/强模糊",
    },
}

SINGLE_CHOICE_DIMS = {"lighting", "weather_surface"}
MULTI_CHOICE_DIMS = ("road_type", "road_structure", "ego_maneuver", "special_elements")
ALL_DIMS = ("road_type", "road_structure", "ego_maneuver", "lighting", "weather_surface", "special_elements")

ALLOWED_CONFIDENCE = {"high", "medium", "low"}


class ClipTagRecord(BaseModel):
    """Canonical persisted record for one tagged video clip."""

    model_config = ConfigDict(protected_namespaces=())

    clip_id: str
    scene_token: str
    video_path: str
    model_name: str
    view_mode: str
    total_video_frames: int
    sampled_frame_indices: List[int] = Field(default_factory=list)
    approx_duration_sec: float = 0.0

    # Structured fixed core dimensions
    road_type: List[str] = Field(default_factory=list)
    road_structure: List[str] = Field(default_factory=list)
    ego_maneuver: List[str] = Field(default_factory=list)
    lighting: List[str] = Field(default_factory=list)
    weather_surface: List[str] = Field(default_factory=list)
    special_elements: List[str] = Field(default_factory=list)

    # Free-form summary and open-set extension
    summary_zh: str = ""
    open_tags: List[str] = Field(default_factory=list)
    visual_evidence: str = ""
    confidence: str = "medium"

    # Derived flat tags for fast inverted-index filtering
    flat_tags: List[str] = Field(default_factory=list)

    # Diagnostics
    parse_ok: bool = True
    error: Optional[str] = None
    raw_output: Optional[str] = None
    elapsed_sec: float = 0.0


def build_system_prompt() -> str:
    return (
        "你是自动驾驶视觉数据标注专家。你会看到一段按时间先后均匀抽样的行车前视连续帧（约20秒驾驶片段）。"
        "请严格依据真实画面内容，客观总结这段视频发生的道路环境、道路结构、自车动作、光照天气和显著特殊元素，"
        "并仅输出一个合法的 JSON 对象（不要输出 Markdown 围栏以外的任何多余解释）。\n"
        "核心原则：\n"
        "1. 只标注画面中**明确可见**的事实，不确定就不要硬凑标签，宁缺毋滥。\n"
        "2. 严格区分『高架桥上主线』(`urban_elevated`，自车行驶在桥面高处、视野开阔) 与『高架桥下地面道路』(`under_elevated_road`，头顶有高架桥底板和桥墩遮挡、常遇地面路口)。\n"
        "3. 严格区分封闭高速公路(`highway_expressway`)与普通地面窄路/工业区道路(`urban_side_road`)：若道路狭窄、单黄线或两侧停放挂车，绝不要标为高速公路；桥面白色立柱护栏不要误认为交通锥桶(`traffic_cones_barriers`)。\n"
        "4. 严格区分平交路口（有红绿灯/斑马线/停止线）与高速/快速路分汇流（无信号灯、导流鱼肚线/匝道分叉）。\n"
        "5. `special_elements` 仅在确实出现对应元素时填写，没有就返回空数组 `[]`。\n"
        "6. `open_tags` 用于补充固定词表之外、画面中显著且有价值的长尾场景词（0~5个简短中文词），若无则填 `[]`。"
    )


def build_user_prompt(num_frames: int, approx_duration_sec: float, view_mode: str) -> str:
    view_desc = (
        "左前 + 前广角 + 右前 三视角横向拼接"
        if view_mode == "front_3cam"
        else "前视广角相机"
    )
    lines: List[str] = [
        f"上面是从同一段约 {approx_duration_sec:.1f} 秒驾驶视频中按时间顺序均匀抽取的 {num_frames} 帧（{view_desc}）。",
        "请通观整段视频的变化过程，严格从以下各维度的允许英文标准码中挑选命中项，并撰写简洁准确的中文总结：",
        "",
    ]
    for dim in ALL_DIMS:
        entries = TAXONOMY_SPEC[dim]
        opts = "; ".join(f"`{code}`({desc})" for code, desc in entries.items())
        limit_hint = "通常选1~2项" if dim in SINGLE_CHOICE_DIMS else "可多选，无明确命中可空数组[]"
        lines.append(f"- **{dim}**（{limit_hint}）: {opts}")

    lines.extend(
        [
            "",
            "请严格输出如下 JSON 结构（所有键必须存在）：",
            "{",
            '  "road_type": ["..."],',
            '  "road_structure": ["..."],',
            '  "ego_maneuver": ["..."],',
            '  "lighting": ["..."],',
            '  "weather_surface": ["..."],',
            '  "special_elements": ["..."],',
            '  "open_tags": ["词表外显著长尾场景中文词，无则[]"],',
            '  "summary_zh": "1~3句中文，按时间先后客观描述这段视频的道路环境、可见关键元素与自车行为。",',
            '  "visual_evidence": "1句简短视觉依据，说明支撑核心标签的关键画面线索。",',
            '  "confidence": "high | medium | low"',
            "}",
        ]
    )
    return "\n".join(lines)


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Robustly extract the first JSON object from VLM raw output."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned, flags=re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return None


def _sanitize_dim_values(raw_val: Any, allowed: Sequence[str], max_items: int = 8) -> List[str]:
    if isinstance(raw_val, str):
        candidates = [s.strip() for s in re.split(r"[,;/\n]+", raw_val) if s.strip()]
    elif isinstance(raw_val, list):
        candidates = [str(x).strip() for x in raw_val if x is not None and str(x).strip()]
    else:
        return []

    allowed_set = set(allowed)
    # Guard against a model echoing nearly the entire vocabulary
    if len(candidates) >= max(6, len(allowed_set) - 1) and len(allowed_set) >= 6:
        return []

    out: List[str] = []
    for item in candidates:
        norm = item.strip().strip("`").strip()
        if norm in allowed_set and norm not in out:
            out.append(norm)
            if len(out) >= max_items:
                break
    return out


def _sanitize_open_tags(raw_val: Any, max_items: int = 5) -> List[str]:
    if isinstance(raw_val, str):
        candidates = [s.strip() for s in re.split(r"[,，;；/\n]+", raw_val) if s.strip()]
    elif isinstance(raw_val, list):
        candidates = [str(x).strip() for x in raw_val if x is not None and str(x).strip()]
    else:
        return []

    skip_tokens = {"无", "无明显异常", "none", "n/a", "null", "无特殊元素", "正常"}
    out: List[str] = []
    for item in candidates:
        clean = item.strip().strip("`\"'").strip()
        if not clean or clean.lower() in skip_tokens or len(clean) > 24:
            continue
        if clean not in out:
            out.append(clean)
            if len(out) >= max_items:
                break
    return out


def build_flat_tags(dim_values: Dict[str, List[str]], open_tags: Sequence[str]) -> List[str]:
    flat: List[str] = []
    for dim in ALL_DIMS:
        for code in dim_values.get(dim, []):
            flat.append(f"{dim}:{code}")
    for otag in open_tags:
        flat.append(f"open:{otag}")
    return flat


def parse_vlm_tag_output(raw_text: str) -> Tuple[bool, Dict[str, Any]]:
    """Parse and sanitize VLM output into structured fields matching `ClipTagRecord`."""
    parsed = extract_json_object(raw_text)
    if not parsed:
        return False, {
            **{dim: [] for dim in ALL_DIMS},
            "summary_zh": "",
            "open_tags": [],
            "visual_evidence": "",
            "confidence": "low",
            "flat_tags": [],
        }

    dim_values: Dict[str, List[str]] = {}
    for dim in ALL_DIMS:
        max_k = 3 if dim in SINGLE_CHOICE_DIMS else 6
        dim_values[dim] = _sanitize_dim_values(
            parsed.get(dim),
            allowed=list(TAXONOMY_SPEC[dim].keys()),
            max_items=max_k,
        )

    summary_zh = str(parsed.get("summary_zh") or "").strip()[:500]
    visual_evidence = str(parsed.get("visual_evidence") or "").strip()[:300]
    open_tags = _sanitize_open_tags(parsed.get("open_tags"), max_items=5)

    # Align road_type when summary/evidence explicitly states driving underneath an overpass
    combined_zh = f"{summary_zh} {visual_evidence} {' '.join(open_tags)}"
    if any(kw in combined_zh for kw in ("高架桥下", "高架下方", "桥下地面", "桥下辅路")) and not any(
        kw in combined_zh for kw in ("高架桥上", "驶上高架")
    ):
        rt = [c for c in dim_values["road_type"] if c != "urban_elevated"]
        if "under_elevated_road" not in rt:
            rt.insert(0, "under_elevated_road")
        dim_values["road_type"] = rt
    conf = str(parsed.get("confidence") or "medium").strip().lower()
    if conf not in ALLOWED_CONFIDENCE:
        conf = "medium"

    flat_tags = build_flat_tags(dim_values, open_tags)
    return True, {
        **dim_values,
        "summary_zh": summary_zh,
        "open_tags": open_tags,
        "visual_evidence": visual_evidence,
        "confidence": conf,
        "flat_tags": flat_tags,
    }
