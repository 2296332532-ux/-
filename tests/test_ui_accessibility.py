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
