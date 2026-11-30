# -*- coding: utf-8 -*-
"""Regression tests for actionable brief reports, US market dates, Discord tables, and Yahoo Finance news."""

from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import requests
import yaml

import main
from src.analyzer import AnalysisResult, stabilize_decision_with_structure
from src.config import Config
from src.core.trading_calendar import get_market_report_date
from src.formatters import format_discord_markdown
from src.market_analyzer import MarketAnalyzer, MarketIndex, MarketOverview
from src.notification import NotificationService
from src.notification_sender.discord_sender import DiscordSender
from src.search_service import SearchResponse, SearchResult, SearchService, YFinanceNewsProvider
from src.services.report_renderer import (
    format_brief_summary_text,
    resolve_default_report_date,
)


ROOT_DIR = Path(__file__).resolve().parent.parent


def _make_rich_us_result() -> AnalysisResult:
    return AnalysisResult(
        code="AAPL",
        name="Apple Inc.",
        sentiment_score=55,
        trend_prediction="Sideways",
        operation_advice="Watch",
        decision_type="hold",
        report_language="en",
        data_sources="US Technical Data, Daily Price Bars, Yahoo Finance News",
        market_snapshot={
            "date": "2026-11-27",
            "price": "266.17",
            "close": "266.17",
            "pct_chg": "-0.43%",
        },
        dashboard={
            "core_conclusion": {
                "one_sentence": (
                    "Apple is in a sideways consolidation phase with tangled moving averages; "
                    "wait for a clean breakout above resistance before adding exposure."
                ),
                "position_advice": {
                    "no_position": "Do not chase; wait for a pullback near MA5 support or volume breakout.",
                    "has_position": "Hold with a disciplined stop below MA20 support at 256.44.",
                },
            },
            "battle_plan": {
                "sniper_points": {
                    "ideal_buy": "Ideal Entry: 265.89 (Near MA5 support)",
                    "stop_loss": "Stop Loss: 256.44 (Break below MA20)",
                    "take_profit": "Target: 275.00",
                },
                "position_strategy": {
                    "suggested_position": "3/10",
                },
            },
            "intelligence": {
                "risk_alerts": [
                    "Elevated valuation multiple and macro rate sensitivity ahead of Fed commentary.",
                    "Second lower-priority risk that should stay concise.",
                ],
            },
        },
    )


class TestActionableBriefReport(unittest.TestCase):
    """Brief reports should include complete, actionable investing information without mid-word cuts."""

    @mock.patch("src.notification.get_config")
    def test_brief_report_renders_full_summary_price_levels_advice_and_risk(self, mock_get_config):
        result = _make_rich_us_result()
        for renderer_enabled in (False, True):
            with self.subTest(renderer_enabled=renderer_enabled):
                mock_get_config.return_value = Config(
                    stock_list=[],
                    report_renderer_enabled=renderer_enabled,
                    report_language="en",
                )
                service = NotificationService()
                out = service.generate_brief_report([result])

                # Uses bar date from market_snapshot instead of delayed runner date
                self.assertIn("2026-11-27 Decision Brief", out)
                # Price + % change badge on header line
                self.assertIn("**Apple Inc.(AAPL)**", out)
                self.assertIn("Score 55 | 266.17 (-0.43%)", out)
                # Full one-line conclusion without 60-char mid-word cut
                self.assertIn("tangled moving averages; wait for a clean breakout above resistance", out)
                # Actionable sniper levels and position size (prefix stripped)
                self.assertIn("🎯 Ideal Entry: 265.89 (Near MA5 support)", out)
                self.assertIn("🛑 Stop Loss: 256.44 (Break below MA20)", out)
                self.assertIn("🎊 Target: 275.00", out)
                self.assertIn("💰 Position Size: 3/10", out)
                # Position advice & top risk alert
                self.assertIn("🆕 No Position: Do not chase; wait for a pullback near MA5 support", out)
                self.assertIn("💼 Holding: Hold with a disciplined stop below MA20 support", out)
                self.assertIn("🚨 Risk Alerts: Elevated valuation multiple", out)
                self.assertNotIn("Second lower-priority risk", out)

    def test_brief_summary_truncates_at_word_boundary_when_oversized(self):
        long_text = (
            "Apple remains in a multi-week consolidation range with constructive institutional accumulation "
            "near support while awaiting clearer guidance on services margin expansion, supply-chain tariffs, "
            "and artificial intelligence hardware upgrade cycles across North America and Europe next quarter."
        )
        truncated = format_brief_summary_text(long_text, "en")
        self.assertLessEqual(len(truncated), 240)
        self.assertTrue(truncated.endswith("..."))
        # Word right before ellipsis must be an intact word from the original text
        prefix_words = truncated[:-3].split()
        self.assertIn(prefix_words[-1].rstrip(",;."), long_text.split())

    @mock.patch("src.notification.get_config")
    def test_brief_report_strips_duplicate_llm_prefixes(self, mock_get_config):
        mock_get_config.return_value = Config(
            stock_list=[],
            report_renderer_enabled=False,
            report_language="en",
        )
        result = AnalysisResult(
            code="VOO",
            name="Vanguard S&P 500 ETF",
            sentiment_score=55,
            trend_prediction="Sideways",
            operation_advice="Watch",
            decision_type="hold",
            report_language="en",
            market_snapshot={"date": "2026-11-30", "price": "672.84", "pct_chg": "0.08%"},
            dashboard={
                "core_conclusion": {"one_sentence": "Wait for breakout above MA20."},
                "battle_plan": {
                    "sniper_points": {
                        "ideal_buy": "Ideal buy point: 665.22 (near MA5 support)",
                        "stop_loss": "Stop-loss: 658.00 (break below MA10)",
                        "take_profit": "Target price: 680.00",
                    },
                    "position_strategy": {"suggested_position": "Suggested position: 3/10"},
                },
                "intelligence": {
                    "risk_alerts": [
                        "Risk 1 (2026-11-30): Overhead MA20 resistance at 677.66.",
                    ]
                },
            },
        )
        out = NotificationService().generate_brief_report([result])
        self.assertIn("🎯 Ideal Entry: 665.22 (near MA5 support)", out)
        self.assertNotIn("Ideal buy point:", out)
        self.assertIn("🛑 Stop Loss: 658.00 (break below MA10)", out)
        self.assertNotIn("Stop-loss:", out)
        self.assertIn("🎊 Target: 680.00", out)
        self.assertNotIn("Target price:", out)
        self.assertIn("💰 Position Size: 3/10", out)
        self.assertNotIn("Suggested position:", out)
        self.assertIn("🚨 Risk Alerts: Overhead MA20 resistance at 677.66.", out)
        self.assertNotIn("Risk 1 (2026-11-30):", out)


class TestUSDecisionStabilityCapitalFlow(unittest.TestCase):
    """US/offshore Buy signals must not be downgraded solely because CN capital flow is unsupported."""

    def test_us_buy_signal_preserved_when_capital_flow_not_supported(self):
        us_buy = AnalysisResult(
            code="AAPL",
            name="Apple Inc.",
            sentiment_score=74,
            trend_prediction="Bullish",
            operation_advice="Buy",
            decision_type="buy",
            report_language="en",
            current_price=354.0,
            dashboard={
                "core_conclusion": {
                    "one_sentence": "Bullish momentum above key moving averages with strong cash flow.",
                },
                "data_perspective": {
                    "price_position": {
                        "current_price": 354.0,
                        "support_level": 346.0,
                        "resistance_level": 365.0,
                    }
                },
            },
        )
        stabilize_decision_with_structure(
            us_buy,
            SimpleNamespace(support_levels=[346.0], resistance_levels=[365.0]),
            {"market": "us", "capital_flow": {"status": "not_supported", "data": {}}},
        )
        self.assertEqual(us_buy.decision_type, "buy")
        self.assertEqual(us_buy.operation_advice, "Buy")
        self.assertEqual(us_buy.sentiment_score, 74)
        self.assertFalse(us_buy.dashboard["decision_stability"]["applied"])
        self.assertIn("Bullish momentum", us_buy.dashboard["core_conclusion"]["one_sentence"])


class TestMarketReportDate(unittest.TestCase):
    """Report dates should reflect the actual market session even after delayed UTC cron triggers."""

    def test_us_market_report_date_after_midnight_utc_stays_friday(self):
        # Saturday 2026-11-28 03:26 UTC == Friday 2026-11-27 22:26 EST
        sat_early_utc = datetime(2026, 11, 28, 3, 26, tzinfo=timezone.utc)
        self.assertEqual(get_market_report_date("us", current_time=sat_early_utc), date(2026, 11, 27))

    def test_us_market_report_date_saturday_est_rolls_back_to_friday(self):
        # Saturday 2026-11-28 06:30 UTC == Saturday 2026-11-28 01:30 EST
        sat_est_utc = datetime(2026, 11, 28, 6, 30, tzinfo=timezone.utc)
        self.assertEqual(get_market_report_date("us", current_time=sat_est_utc), date(2026, 11, 27))

    def test_resolve_default_report_date_prefers_valid_snapshot_date(self):
        r1 = AnalysisResult(
            code="AAPL",
            name="Apple",
            sentiment_score=60,
            trend_prediction="Bullish",
            operation_advice="Watch",
            market_snapshot={"date": "2026-11-27"},
        )
        r2 = AnalysisResult(
            code="NVDA",
            name="NVIDIA",
            sentiment_score=50,
            trend_prediction="Sideways",
            operation_advice="Watch",
            market_snapshot={"date": "未知"},
        )
        self.assertEqual(resolve_default_report_date([r1, r2]), "2026-11-27")

    @mock.patch("src.market_analyzer.get_market_report_date", return_value=date(2026, 11, 27))
    @mock.patch("src.market_analyzer.DataFetcherManager")
    def test_market_analyzer_overview_uses_market_report_date(self, mock_dfm, mock_report_date):
        mock_dfm.return_value.get_main_indices.return_value = []
        ma = MarketAnalyzer(region="us", config=Config(stock_list=[], report_language="en"))
        overview = ma.get_market_overview()
        self.assertEqual(overview.date, "2026-11-27")
        mock_report_date.assert_called_once_with("us")


class TestMarketRecapVixAndDiscordFormatting(unittest.TestCase):
    """VIX polarity, Discord table conversion, and English headings."""

    def test_vix_color_arrow_inverts_for_volatility(self):
        cfg = Config(stock_list=[], report_language="en", market_review_color_scheme="green_up")
        ma = MarketAnalyzer(region="us", config=cfg)
        overview = MarketOverview(
            date="2026-11-27",
            indices=[
                MarketIndex(code="SPX", name="S&P 500", current=7297.49, change_pct=1.60),
                MarketIndex(code="^VIX", name="Cboe VIX", current=23.81, change_pct=-11.16),
                MarketIndex(code="VIX", name="Cboe VIX Spike", current=30.00, change_pct=15.00),
            ],
        )
        block = ma._build_indices_block(overview)
        self.assertIn("| S&P 500 | 7297.49 | 🟢 +1.60% |", block)
        self.assertIn("| Cboe VIX | 23.81 | 🟢 -11.16% |", block)
        self.assertIn("| Cboe VIX Spike | 30.00 | 🔴 +15.00% |", block)

    def test_format_discord_markdown_converts_pipe_table_and_hides_na(self):
        md = (
            "### Index Commentary\n\n"
            "| Index | Last | Change % | Open | Turnover (USD bn) |\n"
            "|-------|------|----------|------|-------------------|\n"
            "| S&P 500 | 7297.49 | 🟢 +1.60% | 7262.61 | N/A |\n"
            "| Cboe VIX | 23.81 | 🟢 -11.16% | 24.89 | N/A |\n"
        )
        out = format_discord_markdown(md)
        self.assertNotIn("|-------|", out)
        self.assertNotIn("Turnover (USD bn)", out)
        self.assertIn("• **S&P 500** — Last: 7297.49 | Change %: 🟢 +1.60% | Open: 7262.61", out)
        self.assertIn("• **Cboe VIX** — Last: 23.81 | Change %: 🟢 -11.16% | Open: 24.89", out)

    def test_format_discord_markdown_leaves_plain_and_fenced_code_untouched(self):
        plain = "[详情][ref]\n\n[ref]: https://example.com/report"
        self.assertEqual(format_discord_markdown(plain), plain)

        fenced = "Intro\n```markdown\n| A | B |\n|---|---|\n| 1 | 2 |\n```"
        self.assertEqual(format_discord_markdown(fenced), fenced)

    @mock.patch("src.notification_sender.discord_sender.requests.post")
    def test_discord_sender_formats_tables_and_localizes_webhook_username(self, mock_post):
        resp = requests.Response()
        resp.status_code = 204
        mock_post.return_value = resp

        cfg = Config(
            stock_list=[],
            discord_webhook_url="https://discord.com/webhook/1",
            report_language="en",
        )
        sender = DiscordSender(cfg)
        ok = sender.send_to_discord(
            "| Index | Last | Turnover |\n|---|---|---|\n| S&P 500 | 7297.49 | N/A |"
        )
        self.assertTrue(ok)
        payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(payload["username"], "Stock Analyzer")
        self.assertIn("• **S&P 500** — Last: 7297.49", payload["content"])
        self.assertNotIn("N/A", payload["content"])

    def test_main_report_section_headings_localized(self):
        self.assertEqual(
            main._get_report_section_headings(SimpleNamespace(report_language="en")),
            ("# 📈 Market Review", "# 🚀 Stock Decision Dashboard"),
        )
        self.assertEqual(
            main._get_report_section_headings(SimpleNamespace(report_language="ko")),
            ("# 📈 시황 리뷰", "# 🚀 종목 의사결정 대시보드"),
        )
        self.assertEqual(
            main._get_report_section_headings(SimpleNamespace(report_language="zh")),
            ("# 📈 大盘复盘", "# 🚀 个股决策仪表盘"),
        )


class TestYFinanceNewsProvider(unittest.TestCase):
    """Optional zero-key Yahoo Finance news fallback provider."""

    def test_symbol_resolution(self):
        self.assertEqual(YFinanceNewsProvider._resolve_symbols(stock_code="AAPL"), ["AAPL"])
        self.assertEqual(YFinanceNewsProvider._resolve_symbols(stock_code="AAPL.US"), ["AAPL"])
        self.assertEqual(YFinanceNewsProvider._resolve_symbols(stock_code="BRK.B"), ["BRK-B"])
        self.assertEqual(YFinanceNewsProvider._resolve_symbols(stock_code="HK00700"), ["0700.HK"])
        self.assertEqual(YFinanceNewsProvider._resolve_symbols(stock_code="00700"), ["0700.HK"])
        self.assertEqual(YFinanceNewsProvider._resolve_symbols(stock_code="600519"), ["600519.SS"])
        self.assertEqual(YFinanceNewsProvider._resolve_symbols(stock_code="000001"), ["000001.SZ"])
        self.assertEqual(
            YFinanceNewsProvider._resolve_symbols(
                stock_code="market", stock_name="US market", query="S&P 500 NASDAQ"
            ),
            ["^GSPC", "^IXIC", "^DJI"],
        )

    def test_parse_modern_and_legacy_items_and_deduplicate(self):
        provider = YFinanceNewsProvider(enabled=True)
        fake_items = [
            {
                "content": {
                    "title": "Apple launches next-gen AI Siri update",
                    "description": "<p>Apple partnered with major newsrooms.</p>",
                    "pubDate": "2026-11-30T17:56:23Z",
                    "canonicalUrl": {"url": "https://finance.yahoo.com/news/aapl-1"},
                    "provider": {"displayName": "Yahoo Finance"},
                }
            },
            # Duplicate URL should be dropped
            {
                "content": {
                    "title": "Duplicate item",
                    "summary": "Duplicate",
                    "pubDate": "2026-11-30T17:56:23Z",
                    "canonicalUrl": {"url": "https://finance.yahoo.com/news/aapl-1"},
                }
            },
            # Legacy schema
            {
                "title": "Apple quarterly cash flow beats estimates",
                "link": "https://finance.yahoo.com/news/aapl-2",
                "publisher": "Reuters",
                "providerPublishTime": 1796050000,
            },
        ]
        with mock.patch.object(YFinanceNewsProvider, "_fetch_ticker_news", return_value=fake_items):
            resp = provider.search("Apple news", max_results=5, stock_code="AAPL", stock_name="Apple Inc.")

        self.assertTrue(resp.success)
        self.assertEqual(resp.provider, "YahooFinance")
        self.assertEqual(len(resp.results), 2)
        self.assertEqual(resp.results[0].title, "Apple launches next-gen AI Siri update")
        self.assertEqual(resp.results[0].snippet, "Apple partnered with major newsrooms.")
        self.assertEqual(resp.results[0].published_date, "2026-11-30 17:56")
        self.assertEqual(resp.results[1].source, "Reuters")

    def test_config_opt_in_and_provider_priority(self):
        self.assertFalse(Config(stock_list=[]).yfinance_news_enabled)
        self.assertFalse(Config(stock_list=[]).has_search_capability_enabled())
        self.assertTrue(Config(stock_list=[], yfinance_news_enabled=True).has_search_capability_enabled())

        svc = SearchService(tavily_keys=["tvly-test"], yfinance_news_enabled=True)
        self.assertEqual([p.name for p in svc._providers], ["Tavily", "YahooFinance"])
        self.assertTrue(svc._constructor_kwargs["yfinance_news_enabled"])

    def test_search_comprehensive_intel_uses_yfinance_fallback_with_stock_code(self):
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        fake_items = [
            {
                "content": {
                    "title": "Apple expands AI partnership across global newsrooms",
                    "summary": "Apple announced a new Siri AI deal with major publishers.",
                    "pubDate": now_iso,
                    "canonicalUrl": {"url": "https://finance.yahoo.com/news/aapl-ai-deal"},
                    "provider": {"displayName": "Yahoo Finance"},
                }
            }
        ]
        svc = SearchService(yfinance_news_enabled=True, news_max_age_days=3)
        with mock.patch.object(
            YFinanceNewsProvider, "_fetch_ticker_news", return_value=fake_items
        ) as fetch_mock:
            intel = svc.search_comprehensive_intel("AAPL", "Apple Inc.", max_searches=5)

        self.assertEqual(list(intel.keys()), ["latest_news"])
        fetch_mock.assert_called_once_with("AAPL")
        self.assertTrue(intel["latest_news"].success)
        self.assertEqual(len(intel["latest_news"].results), 1)
        self.assertIn("Apple expands AI partnership", intel["latest_news"].results[0].title)

    def test_company_identity_terms_clean_us_legal_suffixes_and_dot_com(self):
        self.assertIn("Amazon", SearchService._company_identity_terms("Amazon.com, Inc."))
        self.assertIn("Amazon.com", SearchService._company_identity_terms("Amazon.com, Inc."))
        self.assertNotIn("Amazon.com,", SearchService._company_identity_terms("Amazon.com, Inc."))
        self.assertIn("Eli Lilly", SearchService._company_identity_terms("Eli Lilly and Company"))
        self.assertNotIn("Eli Lilly and", SearchService._company_identity_terms("Eli Lilly and Company"))
        self.assertIn("Meta Platforms", SearchService._company_identity_terms("Meta Platforms, Inc."))

    def test_market_analyzer_deduplicates_news_across_queries(self):
        dup = SearchResult(
            title="S&P 500 rallies",
            snippet="Broad rally",
            url="https://finance.yahoo.com/news/spx-1",
            source="Yahoo Finance",
        )
        uniq = SearchResult(
            title="Nasdaq leads tech surge",
            snippet="Tech rally",
            url="https://finance.yahoo.com/news/ixic-1",
            source="Yahoo Finance",
        )
        search_svc = mock.MagicMock()
        search_svc.search_stock_news.side_effect = [
            SearchResponse(query="q1", results=[dup], provider="YahooFinance", success=True),
            SearchResponse(query="q2", results=[dup, uniq], provider="YahooFinance", success=True),
            SearchResponse(query="q3", results=[uniq], provider="YahooFinance", success=True),
        ]
        ma = MarketAnalyzer(
            search_service=search_svc,
            region="us",
            config=Config(stock_list=[], report_language="en"),
        )
        items = ma.search_market_news()
        self.assertEqual([item.url for item in items], [dup.url, uniq.url])

    def test_daily_workflow_sets_off_peak_cron_timeout_and_yfinance_news(self):
        workflow = yaml.safe_load(
            (ROOT_DIR / ".github/workflows/00-daily-analysis.yml").read_text(encoding="utf-8")
        )
        on_section = workflow.get("on", workflow.get(True))
        self.assertEqual(on_section["schedule"][0]["cron"], "43 21 * * 1-5")
        job = workflow["jobs"]["analyze"]
        self.assertIn("'45'", job["timeout-minutes"])
        analyze_step = next(s for s in job["steps"] if s.get("name") == "执行股票分析")
        self.assertEqual(
            analyze_step["env"]["YFINANCE_NEWS_ENABLED"],
            "${{ vars.YFINANCE_NEWS_ENABLED || secrets.YFINANCE_NEWS_ENABLED || 'true' }}",
        )


if __name__ == "__main__":
    unittest.main()
