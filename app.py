#!/usr/bin/env python3
"""Local web app: recognize numbers in a photo and compare two arrays."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
from collections import Counter
from decimal import Decimal, InvalidOperation
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

try:
    from PIL import Image, ImageChops, ImageFilter, ImageOps
except ImportError:  # Show a useful error instead of failing at startup.
    Image = None
    ImageFilter = None
    ImageOps = None

try:
    from pillow_heif import register_heif_opener

    register_heif_opener(thumbnails=False)
except ImportError:
    pass

class TesseractNotFoundError(RuntimeError):
    pass


def tesseract_data(image, config: str, timeout: int, extra_pages=()) -> dict[str, list]:
    """Run the installed OCR executable and return word boxes and confidence."""
    import shlex

    buffer = io.BytesIO()
    if extra_pages:
        image.save(buffer, format="TIFF", save_all=True, append_images=extra_pages)
    else:
        image.save(buffer, format="PNG")
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "eng", *shlex.split(config), "tsv"],
            input=buffer.getvalue(), capture_output=True, timeout=timeout, check=True,
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except FileNotFoundError as exc:
        raise TesseractNotFoundError from exc
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Tesseract timeout") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode("utf-8", errors="replace").strip()) from exc
    rows = csv.DictReader(io.StringIO(result.stdout.decode("utf-8", errors="replace")), delimiter="\t", quoting=csv.QUOTE_NONE)
    data: dict[str, list] = {key: [] for key in ("text", "conf", "top", "left", "page_num")}
    for row in rows:
        for key in data:
            data[key].append(row.get(key) or ("" if key == "text" else "0"))
    return data


def read_cells(cells, config):
    """Use one Tesseract process for a stack of independent cell images."""
    if not cells:
        return []
    for cell in cells:
        cell.thumbnail((384, 384), Image.Resampling.BICUBIC)
    try:
        data = tesseract_data(cells[0], config, 15, cells[1:])
    except TimeoutError:
        for cell in cells:
            cell.thumbnail((160, 160), Image.Resampling.BICUBIC)
        data = tesseract_data(cells[0], config, 15, cells[1:])
    pages = [[] for _ in cells]
    for page, text, score in zip(data["page_num"], data["text"], data["conf"]):
        if text.strip():
            pages[int(page) - 1].append((float(score), text.strip()))
    return pages


MAX_NUMBERS = 54
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
NUMBER_PATTERN = re.compile(r"\d+")


def canonical_number(value: Decimal) -> str:
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def extract_numbers(text: str) -> list[str]:
    values: list[str] = []
    for token in NUMBER_PATTERN.findall(text):
        try:
            values.append(canonical_number(Decimal(token)))
        except InvalidOperation:
            continue
    return values


def parse_array(text: str, label: str) -> list[str]:
    values = extract_numbers(text)
    if not values:
        raise ValueError(f"В массиве {label} не найдено чисел от 0 до 99.")
    if any(Decimal(value) > 99 for value in values):
        raise ValueError(f"В массиве {label} допустимы только целые числа от 0 до 99.")
    if len(values) > MAX_NUMBERS:
        raise ValueError(f"В массиве {label} найдено {len(values)} чисел. Максимум — {MAX_NUMBERS}.")
    return values


def is_lotto_ticket(image) -> tuple[bool, int]:
    """Recognize the red-logo Russian Lotto card and return its grid's left edge."""
    width, height = image.size
    ratio = width / height
    if not 1.35 <= ratio <= 2.5:
        return False, 0

    # Analyze a small preview so large phone photos stay cheap to inspect.
    preview = image.copy()
    preview.thumbnail((500, 500), Image.Resampling.LANCZOS)
    pw, ph = preview.size
    probe = preview.convert("RGB")
    logo_right = -1
    red_pixels = 0
    left_limit = int(pw * 0.32)
    top_limit = int(ph * 0.52)
    for y in range(top_limit):
        for x in range(left_limit):
            red, green, blue = probe.getpixel((x, y))
            if red > 125 and red > green * 1.35 and red > blue * 1.25:
                red_pixels += 1
                logo_right = max(logo_right, x)

    region_size = max(1, left_limit * top_limit)
    if red_pixels / region_size < 0.008 or logo_right < 0:
        return False, 0

    # Skip the logo panel and the printed ticket number. The grid begins just
    # to the right of the red logo on this ticket layout.
    crop_fraction = logo_right / pw + 0.05
    crop_left = min(int(width * 0.38), max(int(width * 0.20), int(width * crop_fraction)))
    return True, crop_left


def upright_selected_ticket(image):
    """Use the selected card's header checkbox to orient screen photos."""
    preview = image.copy()
    preview.thumbnail((640, 640), Image.Resampling.LANCZOS)
    for angle in (0, 90, 180, 270):
        view = preview.rotate(angle, expand=True) if angle else preview
        for left, top, right, bottom in find_screen_ticket_cards(view):
            w, h = right - left, bottom - top
            header = view.crop((int(right - w * .18), top, right, int(top + h * .16)))
            red = sum(r > 80 and r > 1.6 * g and r > 1.6 * b for r, g, b in header.getdata())
            if red > header.width * header.height * .025:
                return image.rotate(angle, expand=True) if angle else image
    return image


def locate_paper_ticket(image):
    found, edge = is_lotto_ticket(image)
    if found:
        return image, edge
    # The paper panel and number field are both much lighter than a dark table.
    preview = image.convert("L")
    preview.thumbnail((400, 400))
    mask = preview.filter(ImageFilter.MedianFilter(5)).point(lambda p: 255 if p > 205 else 0)
    box = mask.getbbox()
    if box:
        left, top, right, bottom = box
        area = (right - left) * (bottom - top)
        if area > preview.width * preview.height * .08 and mask.histogram()[255] > area * .70:
            box = tuple(round(v * scale) for v, scale in zip(box, (image.width / preview.width,
                        image.height / preview.height) * 2))
            card = image.crop(box)
            for angle in (0, 90, 180, 270):
                candidate = card.rotate(angle, expand=True) if angle else card
                found, edge = is_lotto_ticket(candidate)
                if found:
                    return candidate, edge
    return image, 0


def prepare_image(image_bytes: bytes) -> tuple[bytes, bool]:
    if Image is None:
        raise RuntimeError("Не установлена библиотека Pillow. Выполните: python -m pip install -r requirements.txt")
    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            source.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            image = ImageOps.exif_transpose(source).convert("RGB")
            image, grid_left = locate_paper_ticket(image)
            ticket_mode = bool(grid_left)
            if not ticket_mode:
                image = upright_selected_ticket(image)
            if ticket_mode:
                image = image.crop((grid_left, 0, image.width, image.height))
                # The number cells on a shared ticket photo can be small.
                # Enlarging the cropped grid gives OCR more pixels per digit.
                scale = min(3.0, 1100 / max(image.size))
                if scale > 1:
                    image = image.resize(
                        (int(image.width * scale), int(image.height * scale)),
                        Image.Resampling.LANCZOS,
                    )
                    image = ImageOps.autocontrast(image.convert("L")).convert("RGB")
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=90)
            return output.getvalue(), ticket_mode
    except Exception as exc:
        raise ValueError("Не удалось открыть изображение. Поддерживаются JPG, PNG, WEBP и HEIC/HEIF.") from exc


def read_ticket_grid(positions, primary, alternate, *verification_layers, with_positions=False):
    """Keep visually supported readings compatible with a 90-ball ticket."""
    evidence = {pos: {} for pos in positions}
    config = "--psm 7 -c tessedit_char_whitelist=0123456789"
    for index, layer in enumerate((primary, alternate, *verification_layers)):
        if layer is None:
            continue
        pending = positions if index < 2 else [
            pos for pos, readings in evidence.items()
            if len(readings) != 1 or len(next(iter(readings.values()))) < 2
        ]
        page_config = config if index < 3 else "--psm 8 -c tessedit_char_whitelist=0123456789"
        for pos, words in zip(pending, read_cells([layer(*p) for p in pending], page_config)):
            if len(words) != 1:
                continue
            score, token = words[0]
            if not token.isdigit() or len(token) > 2:
                continue
            value = int(token)
            if score < 50 or not 1 <= value <= 90 or min(value // 10, 8) != pos[1]:
                continue
            evidence[pos].setdefault(value, []).append((score, token))

    choices = []
    for pos, readings in evidence.items():
        ranked = sorted(((len(votes), max(votes)[0], value, max(votes)[1])
                         for value, votes in readings.items()), reverse=True)
        if not ranked:
            continue
        votes, score, value, token = ranked[0]
        if votes == 1 and (score < 75 or len(ranked) > 1):
            continue
        choices.append((votes, score, pos, value, token))

    seen = set()
    rows = Counter()
    accepted = {}
    for _, _, pos, value, token in sorted(choices, reverse=True):
        if value not in seen and rows[pos[0]] < 5:
            accepted[pos] = token
            seen.add(value)
            rows[pos[0]] += 1
    return accepted if with_positions else [accepted[pos] for pos in sorted(accepted)]


def recognize_lotto_cells(image) -> list[str]:
    """Read a Russian Lotto ticket one cell at a time to prevent merged digits."""
    gray = ImageOps.autocontrast(image.convert("L"))
    cell_width, cell_height = gray.width / 9, gray.height / 6
    cells = {}
    for row in range(6):
        for column in range(9):
            left = int(column * cell_width + cell_width * 0.12)
            right = int((column + 1) * cell_width - cell_width * 0.12)
            top = int(row * cell_height + cell_height * 0.12)
            bottom = int((row + 1) * cell_height - cell_height * 0.12)
            cell = gray.crop((left, top, right, bottom))

            # Skip blank cells without starting an OCR process for them.
            dark_pixels = sum(cell.histogram()[:150])
            if dark_pixels < max(8, int(cell.width * cell.height * 0.003)):
                continue

            cells[row, column] = cell

    def alternate(row, column):
        cell = cells[row, column]
        return cell.resize((cell.width * 2, cell.height * 2), Image.Resampling.BICUBIC)

    def isolated(row, column):
        cell = cells[row, column].point(lambda x: 255 if x > 155 else 0)
        bounds = ImageOps.invert(cell).getbbox()
        if bounds:
            cell = cell.crop(bounds)
        return ImageOps.expand(cell, border=10, fill=255)

    return read_ticket_grid(list(cells), lambda r, c: cells[r, c], alternate,
                            lambda r, c: cells[r, c].point(lambda x: 255 if x > 155 else 0), isolated)


def _runs(flags: list[bool], gap: int, min_length: int) -> list[tuple[int, int]]:
    """Return contiguous true intervals, allowing short gaps from screen glare."""
    indexes = [index for index, active in enumerate(flags) if active]
    if not indexes:
        return []
    intervals: list[tuple[int, int]] = []
    start = previous = indexes[0]
    for index in indexes[1:]:
        if index - previous > gap + 1:
            if previous - start + 1 >= min_length:
                intervals.append((start, previous + 1))
            start = index
        previous = index
    if previous - start + 1 >= min_length:
        intervals.append((start, previous + 1))
    return intervals


def find_screen_ticket_cards(image) -> list[tuple[int, int, int, int]]:
    """Find full light ticket cards in a phone photo of the online ticket page."""
    width, height = image.size
    preview = image.convert("L")
    preview.thumbnail((400, 400), Image.Resampling.LANCZOS)
    preview = preview.filter(ImageFilter.GaussianBlur(3))
    preview_width, preview_height = preview.size

    histogram = preview.histogram()
    pixel_count = preview_width * preview_height
    target_count = int(pixel_count * 0.55)
    accumulated = 0
    percentile_55 = 0
    for value, count in enumerate(histogram):
        accumulated += count
        if accumulated >= target_count:
            percentile_55 = value
            break
    threshold = max(90, min(225, percentile_55 + 4))

    x_start, x_end = int(preview_width * 0.04), int(preview_width * 0.96)
    row_support = []
    for y in range(preview_height):
        samples = [preview.getpixel((x, y)) >= threshold for x in range(x_start, x_end, 2)]
        row_support.append(sum(samples) / max(1, len(samples)))

    candidates: list[tuple[int, int, int, int]] = []
    row_runs = _runs(
        [support >= 0.33 for support in row_support],
        gap=max(2, int(preview_height * 0.015)),
        min_length=max(80, int(preview_height * 0.24)),
    )
    for top, bottom in row_runs:
        card_height = bottom - top
        column_support = []
        for x in range(preview_width):
            samples = [preview.getpixel((x, y)) >= threshold for y in range(top, bottom, 2)]
            column_support.append(sum(samples) / max(1, len(samples)))
        column_runs = _runs(
            [support >= 0.25 for support in column_support],
            gap=max(2, int(preview_width * 0.01)),
            min_length=max(120, int(preview_width * 0.45)),
        )
        for left, right in column_runs:
            card_width = right - left
            ratio = card_width / max(1, card_height)
            if 0.85 <= ratio <= 1.65:
                scale_x, scale_y = width / preview_width, height / preview_height
                candidates.append((
                    max(0, int(left * scale_x)),
                    max(0, int(top * scale_y)),
                    min(width, int(right * scale_x)),
                    min(height, int(bottom * scale_y)),
                ))
    # A tight crop can remove the background used to locate the card edges.
    # The selected electronic ticket still has a red checkbox in its header.
    if not candidates and 1.05 <= width / height <= 1.5:
        header = image.crop((width * 3 // 4, 0, width, height // 5)).convert("RGB")
        header.thumbnail((100, 64))
        red = sum(r > 80 and r > 1.6 * g and r > 1.6 * b for r, g, b in header.getdata())
        if red > header.width * header.height * 0.015:
            candidates.append((0, 0, width, height))
    return candidates


def recognize_screen_ticket_cards(image) -> list[str]:
    """Read online ticket cards photographed from a screen, skipping UI labels."""
    values: list[str] = []
    for left, top, right, bottom in find_screen_ticket_cards(image):
        card_width, card_height = right - left, bottom - top
        grid = image.crop((
            int(left + card_width * 0.025),
            int(top + card_height * 0.166),
            int(left + card_width * 0.966),
            int(top + card_height * 0.968),
        ))
        found = read_screen_grid(grid)
        if 12 <= len(found) < 30:
            # Retry missing positions at a different sampling scale. Preserve the
            # first pass wherever it already read a digit in the original image.
            width = 1170 if grid.width < 1050 else 780
            retry = grid.resize((width, round(grid.height * width / grid.width)), Image.Resampling.BICUBIC)
            extra = read_screen_grid(retry)
            used = set(map(int, found.values()))
            for pos, token in extra.items():
                if pos not in found and int(token) not in used and sum(r == pos[0] for r, c in found) < 5:
                    found[pos] = token
                    used.add(int(token))
        card_values = [found[pos] for pos in sorted(found)]
        # A ticket card has 30 filled cells. Reject unrelated white panels.
        if len(card_values) >= 12:
            values.extend(card_values)
    return values


def read_screen_grid(grid):
    cell_width, cell_height = grid.width / 9, grid.height / 6
    # A small blur averages out moiré from photographing a monitor.
    blur_radius = max(0.6, min(2.0, min(cell_width, cell_height) * 0.009))
    source_gray = grid.convert("L")
    gray = ImageOps.autocontrast(source_gray.filter(ImageFilter.GaussianBlur(blur_radius)))
    config = "--psm 7 -c tessedit_char_whitelist=0123456789"

    def crop_cell(image, row, column):
        cell = image.crop((
            int(column * cell_width + cell_width * 0.07),
            int(row * cell_height + cell_height * 0.07),
            int((column + 1) * cell_width - cell_width * 0.07),
            int((row + 1) * cell_height - cell_height * 0.07),
        ))
        return cell.resize(
            (min(384, cell.width * 4), min(384, cell.height * 4)),
            Image.Resampling.BICUBIC,
        )

    radius = max(0.4, min(1.5, min(cell_width, cell_height) * 0.0068))
    alternate = ImageOps.autocontrast(source_gray.filter(ImageFilter.GaussianBlur(radius)))
    # Subtract the local background to isolate ink from screen texture and glare.
    ink = ImageChops.subtract(gray.filter(ImageFilter.GaussianBlur(max(2, cell_width / 15))), gray)
    binary = ink.point(lambda shade: 0 if shade > 34 else 255)
    def verify_cell(row, column, layer=binary):
        cell = crop_cell(layer, row, column)
        w, h = cell.size
        center = cell.crop((w // 8, h // 8, w - w // 8, h - h // 8))
        bounds = ImageOps.invert(center).getbbox()
        if bounds:
            center = center.crop(bounds)
            center.thumbnail((100, 54), Image.Resampling.LANCZOS)
        return ImageOps.expand(center, border=12, fill=255)

    lighter = ink.point(lambda shade: 0 if shade > 21 else 255)
    return read_ticket_grid(
        [(r, c) for r in range(6) for c in range(9)],
        lambda r, c: crop_cell(gray, r, c),
        lambda r, c: crop_cell(alternate, r, c),
        verify_cell,
        lambda r, c: verify_cell(r, c, lighter),
        with_positions=True,
    )


def recognize(image_bytes: bytes, require_ticket: bool = False) -> tuple[str, list[str], bool]:
    if Image is None:
        raise RuntimeError("Локальный OCR не установлен. Пересоберите приложение через Docker.")
    prepared, ticket_mode = prepare_image(image_bytes)
    try:
        with Image.open(io.BytesIO(prepared)) as image:
            if ticket_mode:
                values = recognize_lotto_cells(image)
            else:
                values = recognize_screen_ticket_cards(image)
                if values:
                    ticket_mode = True
                else:
                    if require_ticket:
                        raise ValueError("Не удалось определить сетку билета. Нужна одна целая карточка в кадре.")
                    image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
                    data = tesseract_data(image, "--psm 11 -c tessedit_char_whitelist=0123456789", timeout=25)
                    recognized_words: list[str] = []
                    order = sorted(
                        range(len(data.get("text", []))),
                        key=lambda index: (int(data["top"][index]), int(data["left"][index])),
                    )
                    for index in order:
                        recognized_words.extend(NUMBER_PATTERN.findall(str(data["text"][index])))
                    values = list(dict.fromkeys(str(int(word)) for word in recognized_words if len(word) <= 2))
    except ValueError:
        raise
    except TesseractNotFoundError as exc:
        raise RuntimeError("На сервере не найден Tesseract OCR. Пересоберите приложение через Docker.") from exc
    except (TimeoutError, RuntimeError) as exc:
        if "timeout" in str(exc).lower() or "timed out" in str(exc).lower():
            raise RuntimeError(
                "Сервер не успел завершить распознавание. "
                "Попробуйте загрузить этот же файл ещё раз."
            ) from exc
        raise RuntimeError(
            "Tesseract не смог обработать изображение на сервере. Это техническая ошибка OCR, "
            "а не оценка резкости снимка. Попробуйте кадрировать фото вокруг билета или чисел."
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Ошибка локального OCR: {exc}") from exc

    if require_ticket and (len(values) > 30 or len({int(value) for value in values}) != len(values)):
        raise ValueError("На фото несколько билетов или есть повторяющиеся числа. Выберите одну карточку.")
    recognized_text = ", ".join(values)
    if any(Decimal(value) > 99 for value in values):
        raise ValueError(
            "Распознано число больше 99. Допустимы только однозначные и двузначные числа. "
            "Проверьте, что на фото нет посторонних чисел, и переснимите массив крупнее."
        )
    if len(values) > MAX_NUMBERS:
        raise ValueError(f"На фото найдено {len(values)} чисел. Максимум — {MAX_NUMBERS}; проверьте фото.")
    return recognized_text, values, ticket_mode


def compare_arrays(m1: list[str], m2: list[str], mode: str) -> dict:
    first = [Decimal(value) for value in m1]
    second = [Decimal(value) for value in m2]
    first_counts, second_counts = Counter(first), Counter(second)
    common = first_counts & second_counts
    common_display = [
        {"value": canonical_number(value), "count": count}
        for value, count in sorted(common.items(), key=lambda item: first.index(item[0]))
    ]
    missing = first_counts - second_counts
    extra = second_counts - first_counts

    def list_difference(source: list[Decimal], difference: Counter) -> list[str]:
        seen: Counter = Counter()
        result: list[str] = []
        for value in source:
            seen[value] += 1
            if seen[value] <= difference[value]:
                result.append(canonical_number(value))
        return result

    missing_values = list_difference(first, missing)
    extra_values = list_difference(second, extra)
    positional_matches = sum(a == b for a, b in zip(first, second))
    count = positional_matches if mode == "position" else sum(common.values())
    return {
        "matched_count": count,
        "by_value_count": sum(common.values()),
        "positional_count": positional_matches,
        "m1_count": len(first),
        "m2_count": len(second),
        "matched_values": common_display,
        "missing_from_photo": missing_values,
        "extra_on_photo": extra_values,
        "mode": mode,
    }


PAGE = r"""<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Сравнение массивов чисел</title>
  <style>
    :root { color-scheme: light; --ink:#172b45; --muted:#637b94; --line:#d8e6f2; --blue:#2563eb; --pale:#eaf7ff; --red:#a9364a; }
    * { box-sizing:border-box; }
    body { margin:0; background:#f3f8fc; color:var(--ink); font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
    main { width:min(900px, calc(100% - 32px)); margin:42px auto 64px; }
    h1 { margin:0 0 8px; font-size:clamp(28px,5vw,40px); letter-spacing:-.035em; }
    .intro { margin:0 0 28px; color:var(--muted); }
    .card { background:white; border:1px solid var(--line); border-radius:18px; padding:24px; margin:16px 0; box-shadow:0 6px 20px #173b6010; }
    h2 { font-size:20px; margin:0 0 8px; }
    .hint { color:var(--muted); margin:0 0 16px; font-size:14px; }
    label { display:block; font-weight:650; margin:0 0 8px; }
    textarea { display:block; width:100%; min-height:112px; padding:13px 14px; border:1px solid #cadbec; border-radius:11px; resize:vertical; font:15px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace; color:var(--ink); }
    textarea:focus, input:focus { outline:3px solid #2563eb25; border-color:var(--blue); }
    .row { display:flex; flex-wrap:wrap; align-items:center; gap:12px; }
    button { border:0; border-radius:10px; padding:11px 17px; background:linear-gradient(135deg,#2563eb,#0891b2); color:#fff; font-weight:700; font-size:15px; cursor:pointer; }
    button:disabled { opacity:.55; cursor:wait; }
    .file-input { position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip:rect(0,0,0,0); white-space:nowrap; border:0; }
    .camera-button { display:inline-flex; align-items:center; justify-content:center; border-radius:10px; padding:12px 18px; background:linear-gradient(135deg,#2563eb,#0891b2); color:#fff; font-weight:700; cursor:pointer; }
    .camera-button:focus-within, .file-input:focus + .camera-button { outline:3px solid #2563eb25; outline-offset:2px; }
    .camera-button.disabled { opacity:.55; cursor:wait; pointer-events:none; }
    .secondary { background:#e7f4ff; color:#14508f; }
    .message { min-height:24px; margin:10px 0 0; color:var(--muted); font-size:14px; }
    .error { color:var(--red); }
    .mode { border:1px solid var(--line); border-radius:12px; padding:12px 14px; margin:14px 0 18px; }
    .mode label { display:inline-flex; align-items:center; gap:8px; margin:4px 22px 4px 0; font-weight:500; cursor:pointer; }
    .result { display:none; background:var(--pale); border:1px solid #c6e8f7; border-radius:16px; padding:18px 20px; margin-top:18px; }
    .result.visible { display:block; }
    .count { font-size:48px; line-height:1.1; color:var(--blue); font-weight:800; letter-spacing:-.04em; }
    .count-label { color:#275982; font-weight:650; }
    details { margin-top:18px; border-top:1px solid #d1e7f4; padding-top:12px; }
    summary { cursor:pointer; font-weight:700; }
    .details-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin-top:12px; }
    .details-grid p { margin:4px 0 0; overflow-wrap:anywhere; color:#405970; }
    .foot { margin-top:20px; color:var(--muted); font-size:13px; }
    @media(max-width:560px) { main{margin:24px auto 40px}.card{padding:18px}.row button{width:100%} }
  </style>
</head>
<body>
<main>
  <h1>Сравнение массивов чисел</h1>
  <p class="intro">Введите исходный массив 1 текстом или с фотографии, затем загрузите фото массива 2.</p>

  <label for="photoMode">Что на фотографии?</label>
  <select id="photoMode"><option value="ticket">Билет «Русское лото»</option><option value="auto">Обычный список чисел</option></select>
  <section class="card">
    <h2>1. Массив 1</h2>
    <p class="hint">До 54 целых чисел от 0 до 99. Введите их через запятую или распознайте с фотографии; билет «Русское лото» тоже можно загрузить целиком. Массив 1 сохраняется в этом браузере.</p>
    <label for="m1">Числа массива 1</label>
    <textarea id="m1" placeholder="Например: 12, 7, 4, 18, 7"></textarea>
    <div class="row" style="margin-top:12px">
      <input id="m1Photo" class="file-input" type="file" accept="image/*,.heic,.heif" capture="environment">
      <label id="m1CameraButton" class="camera-button" for="m1Photo">Сфотографировать или загрузить массив 1</label>
    </div>
    <p id="m1OcrMessage" class="message" aria-live="polite"></p>
  </section>

  <section class="card">
    <h2>2. Массив 2</h2>
    <p class="hint">Нажмите кнопку, чтобы открыть камеру или выбрать фото. Можно загрузить бумажный билет или фото экрана с карточкой: приложение выделит сетку, исключит номер билета и распознает числа по клеткам. Снимок загрузится автоматически; результат можно поправить вручную.</p>
    <div class="row">
      <input id="photo" class="file-input" type="file" accept="image/*,.heic,.heif" capture="environment">
      <label id="cameraButton" class="camera-button" for="photo">Сфотографировать или загрузить массив 2</label>
    </div>
    <p id="ocrMessage" class="message" aria-live="polite"></p>
    <label for="m2">Числа массива 2</label>
    <textarea id="m2" placeholder="Например: 12, 7, 4, 18, 7"></textarea>
  </section>

  <section class="card">
    <h2>3. Сравнение</h2>
    <fieldset class="mode">
      <legend>Как считать совпадения</legend>
      <label><input type="radio" name="mode" value="unordered" checked> Без учёта порядка (повторы учитываются)</label>
      <label><input type="radio" name="mode" value="position"> Только одинаковые позиции</label>
    </fieldset>
    <button id="compare" type="button">Сравнить массивы</button>
    <p id="compareMessage" class="message" aria-live="polite"></p>
    <div id="result" class="result" aria-live="polite">
      <div class="count" id="count">0</div>
      <div class="count-label" id="countLabel">совпадений</div>
      <p id="summary"></p>
      <details>
        <summary>Показать отдельное сравнение</summary>
        <div class="details-grid">
          <div><strong>Совпавшие значения</strong><p id="matched"></p></div>
          <div><strong>Есть в массиве 1, нет в массиве 2</strong><p id="missing"></p></div>
          <div><strong>Есть в массиве 2, нет в массиве 1</strong><p id="extra"></p></div>
          <div><strong>Совпадения по позициям</strong><p id="positions"></p></div>
        </div>
      </details>
    </div>
  </section>
  <p class="foot">Для билета «Русское лото» приложение распознаёт поле с клетками и пропускает логотип с номером билета. Распознавание выполняется на сервере, без отправки фото во внешний OCR-сервис; проверьте распознанные числа перед сравнением.</p>
</main>
<script>
  const byId = id => document.getElementById(id);
  function showMessage(id, text, isError=false) {
    const el = byId(id); el.textContent = text; el.classList.toggle('error', isError);
  }
  try { byId('m1').value = localStorage.getItem('arrayCompare.m1') || ''; } catch (_) {}
  byId('m1').addEventListener('input', () => {
    try { localStorage.setItem('arrayCompare.m1', byId('m1').value); } catch (_) {}
  });
  const incomplete = new Set();
  async function prepareUpload(file) {
    if (file.size < 1024 * 1024 || !/^image\/(jpeg|png|webp)$/i.test(file.type)) return file;
    const url = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.src = url;
      await img.decode();
      const scale = Math.min(1, 2000 / Math.max(img.naturalWidth, img.naturalHeight));
      if (scale === 1) return file;
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(img.naturalWidth * scale);
      canvas.height = Math.round(img.naturalHeight * scale);
      canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.94));
      return blob && blob.size < file.size ? new File([blob], 'camera.jpg', {type: blob.type}) : file;
    } catch { return file; }
    finally { URL.revokeObjectURL(url); }
  }
  async function recognizeFile(file) {
    const form = new FormData(); form.append('photo', await prepareUpload(file)); form.append('mode', byId('photoMode').value);
    const response = await fetch('/api/recognize', {method:'POST', body:form});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || 'Не удалось распознать фото.');
    return data;
  }
  function recognitionMessage(data, label) {
    const subject = data.ticket ? 'В сетке билета' : `В массиве ${label}`;
    const ticketNote = data.ticket && data.numbers.length < 30 ? ' Билет прочитан частично. Сверьте пропущенные числа с фото.' : '';
    return `${subject} найдено чисел: ${data.numbers.length}.${ticketNote} Проверьте результат и при необходимости исправьте его.`;
  }
  byId('m1Photo').addEventListener('change', async () => {
    const file = byId('m1Photo').files[0];
    if (!file) return;
    const input = byId('m1Photo'); const button = byId('m1CameraButton');
    input.disabled = true; button.classList.add('disabled'); button.textContent = 'Распознаю массив 1…';
    showMessage('m1OcrMessage', 'Обрабатываю фото массива 1…');
    try {
      const data = await recognizeFile(file);
      if (data.ticket && data.numbers.length < 30) incomplete.add('m1'); else incomplete.delete('m1');
      byId('m1').value = data.numbers.join(', ');
      try { localStorage.setItem('arrayCompare.m1', byId('m1').value); } catch (_) {}
      showMessage('m1OcrMessage', recognitionMessage(data, '1'));
      if (incomplete.size) { byId('result').classList.remove('visible'); showMessage('compareMessage', 'Проверьте неполный массив и нажмите «Сравнить массивы».'); }
      else if (byId('m2').value.trim()) await compareArrays();
      else showMessage('compareMessage', 'Теперь загрузите фото массива 2.');
    } catch (error) { showMessage('m1OcrMessage', error.message, true); }
    finally { input.disabled = false; button.classList.remove('disabled'); button.textContent = 'Сфотографировать или загрузить массив 1'; input.value = ''; }
  });
  byId('photo').addEventListener('change', async () => {
    const file = byId('photo').files[0];
    if (!file) return;
    const input = byId('photo'); const button = byId('cameraButton');
    input.disabled = true; button.classList.add('disabled'); button.textContent = 'Распознаю массив 2…';
    showMessage('ocrMessage', 'Обрабатываю фото массива 2…');
    try {
      const data = await recognizeFile(file);
      if (data.ticket && data.numbers.length < 30) incomplete.add('m2'); else incomplete.delete('m2');
      byId('m2').value = data.numbers.join(', ');
      showMessage('ocrMessage', recognitionMessage(data, '2'));
      if (incomplete.size) { byId('result').classList.remove('visible'); showMessage('compareMessage', 'Проверьте неполный массив и нажмите «Сравнить массивы».'); }
      else if (byId('m1').value.trim()) await compareArrays();
      else showMessage('compareMessage', 'Введите или распознайте массив 1, чтобы посчитать совпадения.');
    } catch (error) { showMessage('ocrMessage', error.message, true); }
    finally { input.disabled = false; button.classList.remove('disabled'); button.textContent = 'Сфотографировать или загрузить массив 2'; input.value = ''; }
  });
  async function compareArrays() {
    const button = byId('compare'); button.disabled = true;
    showMessage('compareMessage', 'Считаю совпадения…'); byId('result').classList.remove('visible');
    try {
      const mode = document.querySelector('input[name="mode"]:checked').value;
      const response = await fetch('/api/compare', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({m1:byId('m1').value,m2:byId('m2').value,mode})});
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'Не удалось сравнить массивы.');
      byId('count').textContent = data.matched_count;
      byId('countLabel').textContent = data.matched_count === 1 ? 'совпадение' : (data.matched_count >= 2 && data.matched_count <= 4 ? 'совпадения' : 'совпадений');
      byId('summary').textContent = `В массиве 1: ${data.m1_count}; в массиве 2: ${data.m2_count}. Совпадений без учёта порядка: ${data.by_value_count}.`;
      byId('matched').textContent = data.matched_values.length ? data.matched_values.map(item => `${item.value} × ${item.count}`).join(', ') : 'Нет';
      byId('missing').textContent = data.missing_from_photo.length ? data.missing_from_photo.join(', ') : 'Нет';
      byId('extra').textContent = data.extra_on_photo.length ? data.extra_on_photo.join(', ') : 'Нет';
      byId('positions').textContent = `${data.positional_count} совпадений из ${Math.min(data.m1_count, data.m2_count)} сравниваемых позиций`;
      byId('result').classList.add('visible'); showMessage('compareMessage', '');
    } catch (error) { showMessage('compareMessage', error.message, true); }
    finally { button.disabled = false; }
  }
  byId('compare').addEventListener('click', compareArrays);
</script>
</body>
</html>"""


class AppHandler(BaseHTTPRequestHandler):
    server_version = "ArrayCompare/1.0"

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Некорректный размер запроса.") from exc
        if length <= 0:
            raise ValueError("Запрос пустой.")
        if length > MAX_UPLOAD_BYTES + 1024 * 1024:
            raise ValueError("Файл слишком большой. Максимальный размер — 30 МБ.")
        return self.rfile.read(length)

    def do_GET(self) -> None:
        if urlparse(self.path).path != "/":
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self.read_body()
            if path == "/api/recognize":
                if len(body) > MAX_UPLOAD_BYTES + 1024 * 1024:
                    raise ValueError("Файл слишком большой. Максимальный размер — 30 МБ.")
                message = BytesParser(policy=default).parsebytes(
                    b"Content-Type: " + self.headers.get("Content-Type", "").encode("ascii", errors="ignore")
                    + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
                )
                photo = next((part for part in message.iter_parts() if part.get_filename()), None)
                if photo is None:
                    raise ValueError("Не найден загруженный файл.")
                image_bytes = photo.get_payload(decode=True) or b""
                if len(image_bytes) > MAX_UPLOAD_BYTES:
                    raise ValueError("Файл слишком большой. Максимальный размер — 30 МБ.")
                require_ticket = any(part.get_param("name", header="content-disposition") == "mode"
                                     and part.get_payload(decode=True) == b"ticket" for part in message.iter_parts())
                raw_text, numbers, ticket_mode = recognize(image_bytes, require_ticket)
                if not numbers:
                    raise ValueError("На фото не найдены числа от 0 до 99. Снимите числа или билет крупно, резко и без наклона, или введите массив вручную.")
                self.send_json({"numbers": numbers, "recognized_text": raw_text, "ticket": ticket_mode})
                return
            if path == "/api/compare":
                try:
                    payload = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError("Некорректные данные для сравнения.") from exc
                m1 = parse_array(str(payload.get("m1", "")), "1")
                m2 = parse_array(str(payload.get("m2", "")), "2")
                mode = payload.get("mode", "unordered")
                if mode not in ("unordered", "position"):
                    raise ValueError("Выберите корректный режим сравнения.")
                self.send_json(compare_arrays(m1, m2, mode))
                return
            self.send_error(404)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, 400)
        except RuntimeError as exc:
            self.log_error("OCR runtime error: %s", exc)
            self.send_json({"error": str(exc)}, 503)
        except Exception as exc:
            self.log_error("Unexpected request error: %s", exc)
            self.send_json({"error": "Внутренняя ошибка приложения. Попробуйте ещё раз."}, 500)

    def log_message(self, format: str, *args) -> None:
        print(f"[{self.log_date_time_string()}] {format % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Локальный сайт для распознавания и сравнения массивов чисел")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес для запуска (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Порт (по умолчанию 8000)")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), AppHandler)
    print(f"Сайт запущен: http://{args.host}:{args.port}")
    print("Остановить сервер: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
