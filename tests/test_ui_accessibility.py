"""前端可访问性小改进的静态回归：键盘回车提交、ARIA 标签与焦点样式。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


def test_keyboard_enter_and_aria_labels_present():
    assert "focus-visible" in HTML
    assert 'aria-label="用户编号"' in HTML and 'aria-label="要发布的内容"' in HTML
    assert 'aria-label="推荐条数 Top-K"' in HTML
    assert HTML.count("event.key==='Enter'") == 2
    assert "login();}" in HTML and "publish();}" in HTML
    assert HTML.count('aria-live="polite"') >= 3


def test_audit_log_label_filter_wired_to_api_query():
    assert 'id="logFilter"' in HTML and 'aria-label="审核记录标签筛选"' in HTML
    for opt in ['<option value="">全部标签</option>', '<option value="normal">normal</option>',
                '<option value="ad">ad</option>', '<option value="abuse">abuse</option>',
                '<option value="privacy">privacy</option>']:
        assert opt in HTML
    assert "encodeURIComponent(lf)" in HTML and "/api/audit?limit=15" in HTML


def test_audit_export_buttons_honor_current_label_filter():
    assert "exportAudit('csv')" in HTML and "exportAudit('jsonl')" in HTML
    assert "function exportAudit(fmt)" in HTML
    assert "/api/audit/export?format=" in HTML and "encodeURIComponent(fmt)" in HTML
    assert "&label='+encodeURIComponent(lf)" in HTML
