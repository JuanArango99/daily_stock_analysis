# -*- coding: utf-8 -*-
"""
===================================
Report Engine - Jinja2 Report Renderer
===================================

Renders reports from Jinja2 templates. Falls back to caller's logic on template
missing or render error. Template path is relative to project root.
Any expensive data preparation should be injected by the caller via extra_context.
"""

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.analyzer import AnalysisResult
from src.config import get_config
from src.core.trading_calendar import get_market_for_stock, get_market_report_date
from src.market_phase_summary import format_public_market_status_line, format_public_phase_pack_excerpt
from src.report_language import (
    get_localized_stock_name,
    get_report_labels,
    get_signal_level,
    get_chip_unavailable_reason,
    is_chip_structure_unavailable,
    localize_chip_health,
    localize_conflict_severity,
    localize_consensus_level,
    localize_operation_advice,
    localize_strategy_signal,
    localize_strategy_skill,
    localize_strategy_conflict_description,
    localize_strategy_synthesis_summary,
    localize_trend_prediction,
    normalize_report_language,
    normalize_strategy_synthesis_payload,
    strategy_invalid_opinion_count,
)
from src.schemas.decision_action import (
    display_action_fields_for_result,
    display_decision_type_for_result,
    display_operation_advice_for_result,
    localize_action_label,
)
from src.utils.data_processing import (
    normalize_model_used,
    signal_attribution_has_content,
    signal_attribution_weight_items,
)

logger = logging.getLogger(__name__)


def _escape_md(text: str) -> str:
    """Escape markdown special chars (*ST etc)."""
    if not text:
        return ""
    return text.replace("*", "\\*").replace("_", "\\_")


_SNIPER_PREFIX_RE = re.compile(
    r"^(?:理想买入点|次优买入点|止损位|目标位|"
    r"ideal\s+(?:entry|buy(?:\s+point)?)|"
    r"secondary\s+(?:entry|buy(?:\s+point)?)|"
    r"stop[- ]?loss(?:\s+level)?|"
    r"target(?:\s+price)?|"
    r"take[- ]?profit(?:\s+target)?)\s*[:：]\s*",
    re.IGNORECASE,
)
_POSITION_PREFIX_RE = re.compile(
    r"^(?:仓位建议|建议仓位|suggested\s+position|position\s+size)\s*[:：]\s*",
    re.IGNORECASE,
)
_RISK_PREFIX_RE = re.compile(
    r"^(?:风险\s*\d+|risk\s*\d+)(?:\s*\([^)]*\))?\s*[:：]\s*",
    re.IGNORECASE,
)


def _clean_sniper_value(val: Any) -> str:
    """Format sniper point value for display (strip label prefixes)."""
    if val is None:
        return "N/A"
    if isinstance(val, (int, float)):
        return str(val)
    s = str(val).strip() if val else ""
    if not s or s == "N/A":
        return s or "N/A"
    return _SNIPER_PREFIX_RE.sub("", s).strip() or s


_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EMPTY_DISPLAY_VALUES = {"", "n/a", "na", "none", "null", "-", "--", "未知", "暂无"}


def _is_meaningful_display_value(val: Any) -> bool:
    if val is None:
        return False
    return str(val).strip().lower() not in _EMPTY_DISPLAY_VALUES


def resolve_default_report_date(results: Optional[List[AnalysisResult]] = None) -> str:
    """Resolve the most accurate trading-session date for aggregate reports.

    Priority:
    1. Latest valid YYYY-MM-DD bar date carried in ``result.market_snapshot['date']``.
    2. Market session date via ``get_market_report_date(market)`` when results map
       to a single market (prevents delayed UTC crons from stamping Saturday on
       Friday's US market session).
    3. Local system date fallback.
    """
    snapshot_dates: List[str] = []
    markets: set[str] = set()

    for result in results or []:
        snapshot = getattr(result, "market_snapshot", None)
        if isinstance(snapshot, dict):
            raw_date = str(snapshot.get("date") or "").strip()
            if _ISO_DATE_RE.match(raw_date):
                snapshot_dates.append(raw_date)

        phase_summary = getattr(result, "market_phase_summary", None)
        market = None
        if isinstance(phase_summary, dict):
            raw_market = str(phase_summary.get("market") or "").strip().lower()
            if raw_market in ("cn", "hk", "us", "jp", "kr"):
                market = raw_market
        if not market:
            code = getattr(result, "code", None)
            if code:
                market = get_market_for_stock(str(code))
        if market:
            markets.add(market)

    if snapshot_dates:
        return max(snapshot_dates)
    if len(markets) == 1:
        return get_market_report_date(next(iter(markets))).strftime("%Y-%m-%d")
    return datetime.now().strftime("%Y-%m-%d")


def _truncate_cleanly(text: Any, max_len: int) -> str:
    """Collapse whitespace and truncate at a word/punctuation boundary if needed."""
    cleaned = " ".join(str(text or "").split())
    if not cleaned or len(cleaned) <= max_len:
        return cleaned

    cutoff = max(1, max_len - 3)
    window = cleaned[:cutoff]
    min_boundary = int(cutoff * 0.6)
    for sep in (" ", "，", "。", "；", ",", ";", "."):
        pos = window.rfind(sep)
        if pos >= min_boundary:
            candidate = window[:pos].rstrip(" ,;，；、-")
            if candidate:
                return f"{candidate}..."
    return f"{window.rstrip()}..."


def format_brief_summary_text(text: Any, report_language: str = "zh") -> str:
    """Format a brief report one-line decision without mid-word truncation."""
    normalized = normalize_report_language(report_language)
    max_len = 240 if normalized == "en" else 140
    return _truncate_cleanly(text, max_len)


def format_brief_price_badge(result: AnalysisResult) -> str:
    """Format compact price + % change badge from ``result.market_snapshot``."""
    snapshot = getattr(result, "market_snapshot", None)
    if not isinstance(snapshot, dict) or not snapshot:
        return ""

    price = snapshot.get("price")
    if not _is_meaningful_display_value(price):
        price = snapshot.get("close")
    if not _is_meaningful_display_value(price):
        return ""

    price_str = str(price).strip()
    pct_chg = snapshot.get("pct_chg")
    if _is_meaningful_display_value(pct_chg):
        return f"{price_str} ({str(pct_chg).strip()})"
    return price_str


def build_brief_action_lines(
    result: AnalysisResult,
    labels: Dict[str, str],
    report_language: str = "zh",
) -> List[str]:
    """Extract compact, actionable investor lines (levels, advice, top risk) for brief reports."""
    dashboard = getattr(result, "dashboard", None)
    if not isinstance(dashboard, dict) or not dashboard:
        return []

    normalized = normalize_report_language(report_language)
    detail_cap = 180 if normalized == "en" else 100
    colon = ": " if normalized == "en" else "："
    lines: List[str] = []

    battle = dashboard.get("battle_plan") if isinstance(dashboard.get("battle_plan"), dict) else {}
    sniper = battle.get("sniper_points") if isinstance(battle.get("sniper_points"), dict) else {}
    position_strategy = (
        battle.get("position_strategy")
        if isinstance(battle.get("position_strategy"), dict)
        else {}
    )

    level_parts: List[str] = []
    for key, emoji, label_key in (
        ("ideal_buy", "🎯", "ideal_buy_label"),
        ("stop_loss", "🛑", "stop_loss_label"),
        ("take_profit", "🎊", "take_profit_label"),
    ):
        raw_val = sniper.get(key)
        if _is_meaningful_display_value(raw_val):
            cleaned_val = _truncate_cleanly(_clean_sniper_value(raw_val), 75)
            if _is_meaningful_display_value(cleaned_val):
                level_parts.append(f"{emoji} {labels[label_key]}{colon}{cleaned_val}")

    suggested_pos = position_strategy.get("suggested_position")
    if _is_meaningful_display_value(suggested_pos):
        cleaned_pos = _POSITION_PREFIX_RE.sub("", str(suggested_pos).strip()).strip()
        if _is_meaningful_display_value(cleaned_pos):
            level_parts.append(
                f"💰 {labels['suggested_position_label']}{colon}{_truncate_cleanly(cleaned_pos, 32)}"
            )

    if level_parts:
        lines.append(" | ".join(level_parts))

    core = dashboard.get("core_conclusion") if isinstance(dashboard.get("core_conclusion"), dict) else {}
    pos_advice = core.get("position_advice") if isinstance(core.get("position_advice"), dict) else {}
    no_pos = pos_advice.get("no_position")
    has_pos = pos_advice.get("has_position")
    if _is_meaningful_display_value(no_pos):
        lines.append(f"🆕 {labels['no_position_label']}{colon}{_truncate_cleanly(no_pos, detail_cap)}")
    if _is_meaningful_display_value(has_pos):
        lines.append(f"💼 {labels['has_position_label']}{colon}{_truncate_cleanly(has_pos, detail_cap)}")

    intel = dashboard.get("intelligence") if isinstance(dashboard.get("intelligence"), dict) else {}
    risks = intel.get("risk_alerts") if isinstance(intel.get("risk_alerts"), list) else []
    for risk in risks:
        if _is_meaningful_display_value(risk):
            cleaned_risk = _RISK_PREFIX_RE.sub("", str(risk).strip()).strip()
            if _is_meaningful_display_value(cleaned_risk):
                lines.append(f"🚨 {labels['risk_alerts_label']}{colon}{_truncate_cleanly(cleaned_risk, detail_cap)}")
                break

    return lines


def _resolve_templates_dir() -> Path:
    """Resolve template directory relative to project root."""
    config = get_config()
    base = Path(__file__).resolve().parent.parent.parent
    templates_dir = Path(config.report_templates_dir)
    if not templates_dir.is_absolute():
        return base / templates_dir
    return templates_dir


from src.services.empty_news import empty_news_disclosure


def render(
    platform: str,
    results: List[AnalysisResult],
    report_date: Optional[str] = None,
    summary_only: bool = False,
    extra_context: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """
    Render report using Jinja2 template.

    Args:
        platform: One of: markdown, wechat, brief
        results: List of AnalysisResult
        report_date: Report date string (default: today)
        summary_only: Whether to output summary only
        extra_context: Additional template context

    Returns:
        Rendered string, or None on error (caller should fallback).
    """
    from datetime import datetime

    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape
    except ImportError:
        logger.warning("jinja2 not installed, report renderer disabled")
        return None

    if report_date is None:
        report_date = resolve_default_report_date(results)

    templates_dir = _resolve_templates_dir()
    template_name = f"report_{platform}.j2"
    template_path = templates_dir / template_name
    if not template_path.exists():
        logger.debug("Report template not found: %s", template_path)
        return None

    report_language = normalize_report_language(
        (extra_context or {}).get("report_language")
        or next(
            (getattr(result, "report_language", None) for result in results if getattr(result, "report_language", None)),
            None,
        )
        or getattr(get_config(), "report_language", "zh")
    )
    labels = get_report_labels(report_language)

    # Build template context with pre-computed signal levels (sorted by score)
    sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)
    sorted_enriched = []
    for r in sorted_results:
        display_action = display_action_fields_for_result(
            r,
            report_language=report_language,
        )["action"]
        display_advice = display_operation_advice_for_result(
            r,
            report_language=report_language,
        )
        signal_action = {
            "buy": "buy",
            "add": "buy",
            "hold": "hold",
            "reduce": "reduce",
            "sell": "sell",
            "watch": "watch",
            "avoid": "hold",
            "alert": "sell",
        }.get(display_action, display_action)
        _, se, _ = get_signal_level(signal_action or display_advice, r.sentiment_score, report_language)
        rn = get_localized_stock_name(r.name, r.code, report_language)
        sorted_enriched.append({
            "result": r,
            "empty_news_disclosure": empty_news_disclosure(r, report_language),
            "signal_text": display_advice,
            "signal_emoji": se,
            "stock_name": _escape_md(rn),
            "localized_operation_advice": display_advice,
            "localized_trend_prediction": localize_trend_prediction(r.trend_prediction, report_language),
            "brief_price_badge": format_brief_price_badge(r),
            "brief_summary": format_brief_summary_text(
                (r.dashboard or {}).get("core_conclusion", {}).get("one_sentence")
                if isinstance(r.dashboard, dict) and isinstance(r.dashboard.get("core_conclusion"), dict)
                else r.analysis_summary,
                report_language,
            ) or format_brief_summary_text(r.analysis_summary, report_language),
            "brief_action_lines": build_brief_action_lines(r, labels, report_language),
        })

    display_buckets = [
        display_decision_type_for_result(r, report_language=report_language)
        for r in results
    ]
    buy_count = sum(1 for bucket in display_buckets if bucket == "buy")
    sell_count = sum(1 for bucket in display_buckets if bucket == "sell")
    hold_count = len(display_buckets) - buy_count - sell_count
    show_llm_model = bool(getattr(get_config(), "report_show_llm_model", True))
    models_used: List[str] = []
    if show_llm_model:
        for result in results:
            model = normalize_model_used(getattr(result, "model_used", None))
            if model:
                models_used.append(model)
        models_used = list(dict.fromkeys(models_used))

    report_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def failed_checks(checklist: List[str]) -> List[str]:
        return [c for c in (checklist or []) if c.startswith("❌") or c.startswith("⚠️")]

    def phase_pack_excerpt(result: AnalysisResult) -> str:
        return format_public_phase_pack_excerpt(
            getattr(result, "market_phase_summary", None),
            getattr(result, "analysis_context_pack_overview", None),
            source=getattr(result, "analysis_visibility_source", None) or "evaluator_snapshot",
            report_language=report_language,
        )

    def market_status_line() -> str:
        for source_results in (results or [], sorted_results):
            for result in source_results:
                line = format_public_market_status_line(
                    getattr(result, "market_phase_summary", None),
                    report_language=report_language,
                )
                if line:
                    return line
        return ""

    context: Dict[str, Any] = {
        "report_date": report_date,
        "report_timestamp": report_timestamp,
        "results": sorted_results,
        "enriched": sorted_enriched,  # Sorted by sentiment_score desc
        "summary_only": summary_only,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "hold_count": hold_count,
        "labels": labels,
        "report_language": report_language,
        "models_used": models_used,
        "show_llm_model": show_llm_model,
        "market_status_line": market_status_line(),
        "escape_md": _escape_md,
        "clean_sniper": _clean_sniper_value,
        "failed_checks": failed_checks,
        "phase_pack_excerpt": phase_pack_excerpt,
        "history_by_code": {},
        "get_chip_unavailable_reason": get_chip_unavailable_reason,
        "is_chip_structure_unavailable": is_chip_structure_unavailable,
        "localize_operation_advice": localize_operation_advice,
        "localize_action_label": localize_action_label,
        "localize_trend_prediction": localize_trend_prediction,
        "localize_chip_health": localize_chip_health,
        "localize_strategy_signal": localize_strategy_signal,
        "localize_strategy_skill": localize_strategy_skill,
        "localize_strategy_conflict_description": localize_strategy_conflict_description,
        "localize_strategy_synthesis_summary": localize_strategy_synthesis_summary,
        "localize_consensus_level": localize_consensus_level,
        "localize_conflict_severity": localize_conflict_severity,
        "normalize_strategy_synthesis_payload": normalize_strategy_synthesis_payload,
        "strategy_invalid_opinion_count": strategy_invalid_opinion_count,
        "signal_attribution_has_content": signal_attribution_has_content,
        "signal_attribution_weight_items": signal_attribution_weight_items,
    }
    if extra_context:
        safe_extra_context = dict(extra_context)
        safe_extra_context.pop("labels", None)
        safe_extra_context.pop("report_language", None)
        context.update(safe_extra_context)

    try:
        env = Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=select_autoescape(default=False),
        )
        template = env.get_template(template_name)
        return template.render(**context)
    except Exception as e:
        logger.warning("Report render failed for %s: %s", template_name, e)
        return None
