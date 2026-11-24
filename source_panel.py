"""Bilingual source attribution rendered in a native browser popover."""

from datetime import date
from functools import lru_cache
from html import escape
from pathlib import Path
import re

import streamlit as st

from translations import UI, language, tr

ROOT = Path(__file__).resolve().parent
MONTHS = "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split()
MONTHS_EN = "January February March April May June July August September October November December".split()
DATASET_KEYS = (
    "source_tcl_stops", "source_metro_access", "source_bus_lines", "source_tram_lines",
    "source_metro_lines", "source_iris", "source_iris_large", "source_pedestrian",
)


@lru_cache(maxsize=1)
def source_attribution():
    report = (ROOT / "DATA_SOURCES.md").read_text(encoding="utf-8")
    links = re.findall(r"\[[^\]]+\]\((https://[^)]+)\)", report)
    rows = re.findall(r"^\| ([^|]+) \| ([^|]+) \| \[[^\]]+\]\((https://[^)]+)\) · ([^|]+) \|$", report, re.M)
    labels = {UI[key][0]: key for key in DATASET_KEYS}
    return links[0], tuple((labels[name], provider, url, updated) for name, provider, url, updated in rows)


def update_date(text):
    match = re.fullmatch(r"(\d+) (\w+) (\d+)", text)
    if not match:
        return tr("source_date_on_listing")
    day, month, year = match.groups()
    index = MONTHS.index(month)
    iso = date(int(year), index + 1, int(day)).isoformat()
    label = text if language() == "fr" else f"{day} {MONTHS_EN[index]} {year}"
    return f'<time datetime="{iso}">{escape(label)}</time>'


def show_sources():
    licence, sources = source_attribution()
    headers = ("source_dataset", "source_provider", "source_updated")
    rows = []
    for key, provider, url, updated in sources:
        provider = provider.replace("coédition", tr("source_copublisher"))
        provider = provider.replace("INSEE et IGN", f'INSEE {tr("source_and")} IGN')
        cells = (
            f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer" title="{escape(tr("source_link"))}">{escape(tr(key))} <span aria-hidden="true">↗</span></a>',
            escape(provider),
            update_date(updated),
        )
        rows.append("<tr>" + "".join(f'<td data-label="{escape(tr(header))}">{cell}</td>'
                                     for header, cell in zip(headers, cells)) + "</tr>")
    headings = "".join(f'<th scope="col">{escape(tr(key))}</th>' for key in headers)
    label = escape(tr("data_sources_and_licence"))
    close = escape(tr("source_close"))
    css = (ROOT / "dashboard.css").read_text(encoding="utf-8")
    st.markdown(f"""<style>{css}</style>
<div class="lmi-source-control">
<button class="lmi-source-trigger" type="button" popovertarget="lmi-sources"><span aria-hidden="true">ⓘ</span> {label}</button>
<section id="lmi-sources" popover="auto" role="dialog" aria-labelledby="lmi-sources-title">
<header class="lmi-source-header"><h2 id="lmi-sources-title">{label}</h2><button class="lmi-source-close" type="button" popovertarget="lmi-sources" popovertargetaction="hide" aria-label="{close}" title="{close}">×</button></header>
<div class="lmi-source-scroll" tabindex="0">
<div class="lmi-license"><a href="{escape(licence)}" target="_blank" rel="noopener noreferrer">{escape(tr("source_licence"))} ↗</a><p>{escape(tr("source_licence_terms"))}</p></div>
<div class="lmi-source-table"><table><thead><tr>{headings}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<div class="lmi-source-notes"><p>{escape(tr("source_date_note"))}</p><p>{escape(tr("source_project_credit"))}</p></div>
</div></section></div>""", unsafe_allow_html=True)
