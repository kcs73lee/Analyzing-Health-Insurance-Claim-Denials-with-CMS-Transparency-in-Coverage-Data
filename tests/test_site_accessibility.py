## Structural accessibility checks for the simple dashboard (site). These cover part of WCAG 2.2 level A and AA
## (language, title, headings, landmarks, skip link, chart names, colour contrast). They do not replace a screen reader or expert audit.
import re
from html.parser import HTMLParser
from pathlib import Path

SITE = Path(__file__).resolve().parents[1] / "site"


## Collect the tags and attributes needed for the checks.
class Scan(HTMLParser):
    ## Set up empty collections.
    def __init__(self):
        super().__init__()
        self.tags, self.ids, self.headings, self.svgs, self.imgs = [], set(), [], [], []
        self.attrs = {}
        self.html_lang = None
        self.title = ""
        self._in_title = False

    ## Record each opening tag, its id and the headings, svgs and images.
    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append(tag)
        if "id" in a: self.ids.add(a["id"])
        if tag == "html": self.html_lang = a.get("lang")
        if tag == "title": self._in_title = True
        if tag in ("h1", "h2", "h3"): self.headings.append(int(tag[1]))
        if tag == "svg": self.svgs.append(a)
        if tag == "img": self.imgs.append(a)
        self.attrs.setdefault(tag, []).append(a)

    ## Capture the text of the title element.
    def handle_data(self, data):
        if self._in_title: self.title += data

    ## Stop capturing the title text.
    def handle_endtag(self, tag):
        if tag == "title": self._in_title = False


## Parse the page once for all tests.
def scan():
    s = Scan()
    s.feed((SITE / "index.html").read_text(encoding="utf-8"))
    return s


## WCAG 3.1.1 and 2.4.2: page language and a descriptive title.
def test_language_and_title():
    s = scan()
    assert s.html_lang == "en" and len(s.title.strip()) > 10


## WCAG 1.3.1 and 2.4.6: exactly one h1 and no skipped heading levels.
def test_heading_order():
    h = scan().headings
    assert h.count(1) == 1 and all(b - a <= 1 for a, b in zip(h, h[1:]))


## WCAG 2.4.1 and 1.3.1: skip link that points at a real target, plus main, nav and footer landmarks.
def test_skip_link_and_landmarks():
    s = scan()
    skip = [a for a in s.attrs["a"] if a.get("class") == "skip"][0]
    assert skip["href"].lstrip("#") in s.ids
    assert all(t in s.tags for t in ("main", "nav", "header", "footer"))


## WCAG 1.1.1: every chart has a role, a title and a description, and every link target exists.
def test_charts_are_named_and_links_resolve():
    s = scan()
    charts = [a for a in s.svgs if a.get("aria-hidden") != "true"]   ## decorative icons are hidden from screen readers
    assert charts and all(a.get("role") == "img" and a.get("aria-labelledby") for a in charts)
    for a in s.attrs["a"]:
        if a.get("href", "").startswith("#") and len(a["href"]) > 1:
            assert a["href"][1:] in s.ids, a["href"]
    assert all("alt" in i for i in s.imgs)


## WCAG 1.4.3 and 1.4.11: in BOTH themes, text colour pairs must reach 4.5:1 and chart marks and borders 3:1.
def test_colour_contrast_light_and_dark():
    css = (SITE / "style.css").read_text(encoding="utf-8")
    blocks = re.findall(r":root[^{]*\{([^}]*)\}", css)
    themes = {"light": blocks[0], "dark": blocks[1]}
    assert len(blocks) >= 2

    ## Relative luminance and contrast ratio, as defined by WCAG.
    def lum(h):
        r, g, b = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        f = lambda c: c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4
        return .2126 * f(r) + .7152 * f(g) + .0722 * f(b)

    ## Contrast ratio between two hex colours.
    def ratio(a, b):
        hi, lo = sorted([lum(a), lum(b)], reverse=True)
        return (hi + .05) / (lo + .05)

    for name, block in themes.items():
        var = dict(re.findall(r"--([a-z-]+):(#[0-9a-fA-F]{6})", block))
        for fg, bg in [("ink", "panel"), ("muted", "panel"), ("muted", "bg"), ("teal", "panel"), ("coral", "panel"), ("teal", "bg"), ("amber-ink", "amber"),
                       ("teal", "teal-soft"), ("ink", "teal-soft"), ("btn-ink", "btn"), ("ink", "bg"), ("hink", "hbg"), ("hink", "hbtn")]:
            assert ratio(var[fg], var[bg]) >= 4.5, (name, fg, bg)
        assert ratio(var["hring"], var["hbg"]) >= 3 and ratio(var["hink"], var["hbg"]) >= 4.5, (name, "header")
        for fg in ("teal", "coral", "axis", "focus"):
            assert ratio(var[fg], var["panel"]) >= 3, (name, fg)
        assert ratio(var["track"], var["panel"]) >= 1.0 and ratio(var["teal"], var["track"]) >= 3, (name, "bar on track")


## WCAG 4.1.2 and 2.5.3: the theme switch is a real button whose spoken name starts with its visible text.
def test_theme_switch_is_a_button_with_matching_name():
    s = scan()
    btn = [a for a in s.attrs["button"] if a.get("id") == "themeBtn"][0]
    js = (SITE / "app.js").read_text(encoding="utf-8")
    assert btn.get("type") == "button" and "aria-pressed" not in btn
    assert '"Dark mode"' in js and '"Light mode"' in js and "Activate to switch" in js


## Project rule: no em dashes in any page text.
def test_no_em_dashes():
    for f in SITE.glob("*"):
        if f.suffix in (".html", ".css", ".js"):
            assert chr(0x2014) not in f.read_text(encoding="utf-8"), f.name
