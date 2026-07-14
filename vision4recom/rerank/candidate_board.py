"""Render label-free MIND candidates as a compact visual comparison board."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CandidateBoard:
    path: Path
    width: int
    height: int
    candidate_count: int
    font_size: int
    columns: int
    layout: str = "grid"
    column_splits: list[int] = field(default_factory=list)
    column_heights: list[int] = field(default_factory=list)
    unused_area_ratio: float = 0.0
    text_width_utilization: float = 0.0


def _font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def _text_width(font: Any, text: str) -> float:
    try:
        return float(font.getlength(text))
    except Exception:
        return float(len(text) * 7)


def _wrap_pixels(text: str, font: Any, max_width: int) -> list[str]:
    """Greedily wrap words by their real rendered pixel width."""
    words = " ".join(str(text or "").split()).split()
    if not words:
        return [""]
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if _text_width(font, candidate) <= max_width:
            current = candidate
            continue
        if current:
            lines.append(current)
            current = ""
        if _text_width(font, word) <= max_width:
            current = word
            continue
        fragment = ""
        for character in word:
            candidate = fragment + character
            if fragment and _text_width(font, candidate) > max_width:
                lines.append(fragment)
                fragment = character
            else:
                fragment = candidate
        current = fragment
    if current:
        lines.append(current)
    return lines or [""]


def _build_cards(
    candidates: list[dict[str, str]],
    *,
    body_font: Any,
    text_width: int,
    max_profile_lines: int,
    card_padding: int,
    line_height: int,
) -> tuple[list[dict[str, Any]], float, int]:
    cards: list[dict[str, Any]] = []
    used_width = 0.0
    available_width = 0.0
    visible_characters = 0
    for index, candidate in enumerate(candidates, start=1):
        news_id = str(candidate["news_id"])
        all_lines = _wrap_pixels(str(candidate.get("profile") or ""), body_font, text_width)
        clipped = len(all_lines) > max_profile_lines
        profile_lines = all_lines[:max_profile_lines]
        if clipped and profile_lines:
            profile_lines[-1] = profile_lines[-1].rstrip(" .") + "…"
        for line in profile_lines:
            used_width += min(float(text_width), _text_width(body_font, line))
            available_width += float(text_width)
            visible_characters += len(line.rstrip("…"))
        card_height = card_padding * 2 + line_height * (len(profile_lines) + 1) + 8
        cards.append(
            {
                "index": index,
                "news_id": news_id,
                "profile_lines": profile_lines,
                "height": card_height,
            }
        )
    utilization = used_width / available_width if available_width else 0.0
    return cards, utilization, visible_characters


def _balanced_split(cards: list[dict[str, Any]], gutter: int) -> tuple[int, list[int]]:
    if len(cards) < 2:
        return len(cards), [sum(int(card["height"]) for card in cards)]
    best: tuple[tuple[int, int], int, list[int]] | None = None
    for split in range(1, len(cards)):
        left = sum(int(card["height"]) for card in cards[:split]) + gutter * max(0, split - 1)
        right_count = len(cards) - split
        right = sum(int(card["height"]) for card in cards[split:]) + gutter * max(0, right_count - 1)
        candidate = ((max(left, right), abs(left - right)), split, [left, right])
        if best is None or candidate[0] < best[0]:
            best = candidate
    assert best is not None
    return best[1], best[2]


def _layout_metrics(
    cards: list[dict[str, Any]],
    *,
    layout: str,
    columns: int,
    gutter: int,
) -> tuple[int, list[int], list[int], int]:
    if layout == "balanced_columns":
        if columns != 2:
            raise ValueError("balanced_columns currently requires --columns 2")
        split, heights = _balanced_split(cards, gutter)
        wasted_height = max(heights) * 2 - sum(heights)
        return max(heights), [split], heights, wasted_height
    rows = math.ceil(len(cards) / columns)
    row_heights = [
        max(int(card["height"]) for card in cards[row * columns : (row + 1) * columns])
        for row in range(rows)
    ]
    content_height = sum(row_heights) + gutter * max(0, rows - 1)
    wasted_height = 0
    for row, row_height in enumerate(row_heights):
        wasted_height += sum(
            row_height - int(card["height"])
            for card in cards[row * columns : (row + 1) * columns]
        )
    return content_height, [], [content_height] * columns, wasted_height


def _draw_card(
    draw: Any,
    card: dict[str, Any],
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    card_padding: int,
    line_height: int,
    body_font: Any,
    id_font: Any,
) -> None:
    draw.rounded_rectangle(
        (x, y, x + width, y + height),
        radius=10,
        fill=(255, 255, 255),
        outline=(198, 204, 214),
        width=2,
    )
    text_x = x + card_padding
    text_y = y + card_padding
    draw.text(
        (text_x, text_y),
        f"[{card['index']}] {card['news_id']}",
        fill=(20, 65, 125),
        font=id_font,
    )
    text_y += line_height + 8
    for line in card["profile_lines"]:
        draw.text((text_x, text_y), line, fill=(30, 32, 36), font=body_font)
        text_y += line_height


def render_candidate_board(
    impression_id: str,
    candidates: list[dict[str, str]],
    output_path: str | Path,
    *,
    width: int = 1400,
    font_size: int = 16,
    columns: int = 2,
    max_profile_lines: int = 14,
    layout: str = "grid",
    adaptive_width: bool = False,
    min_width: int = 1000,
) -> CandidateBoard:
    """Render candidates without labels or outcomes, preserving their numbered order."""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise RuntimeError(
            "Visual reranking requires Pillow. Install it with `python -m pip install Pillow`."
        ) from exc
    if not candidates:
        raise ValueError("candidate board requires at least one candidate")
    if width < 640:
        raise ValueError("candidate board width must be at least 640 pixels")
    if layout not in {"grid", "balanced_columns"}:
        raise ValueError(f"unsupported board layout: {layout}")
    columns = max(1, min(columns, len(candidates)))
    if layout == "balanced_columns" and columns != 2:
        raise ValueError("balanced_columns currently requires --columns 2")
    min_width = max(640, min(min_width, width))
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    body_font = _font(font_size)
    id_font = _font(font_size + 2, bold=True)
    title_font = _font(font_size + 5, bold=True)
    margin = max(18, font_size + 4)
    gutter = max(14, font_size)
    card_padding = max(12, font_size)
    line_height = font_size + 5
    header_height = font_size + 5 + margin * 2

    widths = [width]
    if adaptive_width:
        widths = list(range(min_width, width + 1, 100))
        if widths[-1] != width:
            widths.append(width)
    variants: list[dict[str, Any]] = []
    for candidate_width in widths:
        card_width = (candidate_width - margin * 2 - gutter * (columns - 1)) // columns
        text_width = card_width - card_padding * 2
        cards, utilization, visible_characters = _build_cards(
            candidates,
            body_font=body_font,
            text_width=text_width,
            max_profile_lines=max_profile_lines,
            card_padding=card_padding,
            line_height=line_height,
        )
        content_height, splits, column_heights, wasted_height = _layout_metrics(
            cards,
            layout=layout,
            columns=columns,
            gutter=gutter,
        )
        canvas_height = header_height + margin + content_height + margin
        variants.append(
            {
                "width": candidate_width,
                "height": canvas_height,
                "card_width": card_width,
                "cards": cards,
                "utilization": utilization,
                "visible_characters": visible_characters,
                "splits": splits,
                "column_heights": column_heights,
                "wasted_height": wasted_height,
            }
        )
    max_visible = max(int(variant["visible_characters"]) for variant in variants)
    eligible = [
        variant
        for variant in variants
        if int(variant["visible_characters"]) >= int(max_visible * 0.98)
    ]
    chosen = min(eligible, key=lambda variant: (variant["width"] * variant["height"], -variant["width"]))
    cards = chosen["cards"]
    canvas = Image.new("RGB", (chosen["width"], chosen["height"]), (246, 247, 249))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (margin, margin),
        f"Candidate news board · impression {impression_id}",
        fill=(20, 25, 35),
        font=title_font,
    )

    if layout == "balanced_columns":
        split = int(chosen["splits"][0])
        column_cards = [cards[:split], cards[split:]]
        for column, values in enumerate(column_cards):
            x = margin + column * (chosen["card_width"] + gutter)
            y = header_height
            for card in values:
                _draw_card(
                    draw,
                    card,
                    x=x,
                    y=y,
                    width=chosen["card_width"],
                    height=int(card["height"]),
                    card_padding=card_padding,
                    line_height=line_height,
                    body_font=body_font,
                    id_font=id_font,
                )
                y += int(card["height"]) + gutter
    else:
        rows = math.ceil(len(cards) / columns)
        y = header_height
        for row in range(rows):
            row_cards = cards[row * columns : (row + 1) * columns]
            row_height = max(int(card["height"]) for card in row_cards)
            for column, card in enumerate(row_cards):
                x = margin + column * (chosen["card_width"] + gutter)
                _draw_card(
                    draw,
                    card,
                    x=x,
                    y=y,
                    width=chosen["card_width"],
                    height=row_height,
                    card_padding=card_padding,
                    line_height=line_height,
                    body_font=body_font,
                    id_font=id_font,
                )
            y += row_height + gutter

    canvas.save(output_path, format="PNG", optimize=True)
    content_area = max(1, sum(int(card["height"]) * chosen["card_width"] for card in cards))
    wasted_area = max(0, int(chosen["wasted_height"]) * chosen["card_width"])
    return CandidateBoard(
        path=output_path,
        width=canvas.width,
        height=canvas.height,
        candidate_count=len(candidates),
        font_size=font_size,
        columns=columns,
        layout=layout,
        column_splits=list(chosen["splits"]),
        column_heights=list(chosen["column_heights"]),
        unused_area_ratio=round(wasted_area / (content_area + wasted_area), 6),
        text_width_utilization=round(float(chosen["utilization"]), 6),
    )
