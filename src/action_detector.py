"""
Detecção de ações dos jogadores em frames do WPT Global / Nexa Poker.

Lê apostas na frente de cada seat, labels de ação e botões do hero.
"""
from __future__ import annotations

import re
import cv2
import numpy as np

# ---------------------------------------------------------------------------
# ROIs das apostas por seat (frações do crop: x1, y1, x2, y2)
# Layout 8-max WPT Global, sentido horário a partir do top-left.
# Cada ROI cobre a área onde aparecem os chips de aposta na frente do seat.
# ---------------------------------------------------------------------------
SEAT_BET_ROIS_F: list[tuple[float, float, float, float]] = [
    (0.245, 0.345, 0.375, 0.435),  # Seat 0: top-esq    — calibrado ✓ (1BB)
    (0.430, 0.285, 0.570, 0.360),  # Seat 1: top-centro — calibrado ✓ (2BB)
    (0.645, 0.455, 0.768, 0.548),  # Seat 2: top-dir    — chip "13" observado em (0.703, 0.504)
    (0.620, 0.440, 0.775, 0.540),  # Seat 3: direita    — calibrado ✓ (4BB)
    (0.620, 0.560, 0.760, 0.650),  # Seat 4: bot-dir    — simétrico ao Seat 6
    (0.430, 0.640, 0.570, 0.730),  # Seat 5: bot-centro — simétrico ao Seat 1
    (0.225, 0.540, 0.430, 0.660),  # Seat 6: bot-esq    — ampliado para capturar chip
    (0.210, 0.440, 0.330, 0.540),  # Seat 7: esquerda   — calibrado ✓ (0.5BB)
]

# ROIs dos labels de ação abaixo do nome+stack de cada seat
# (Passar, Straddle, Desistir aparecem aqui brevemente)
SEAT_LABEL_ROIS_F: list[tuple[float, float, float, float]] = [
    (0.14, 0.22, 0.37, 0.35),  # Seat 0: top-left
    (0.38, 0.16, 0.62, 0.30),  # Seat 1: top-center
    (0.63, 0.22, 0.86, 0.35),  # Seat 2: top-right
    (0.78, 0.44, 0.97, 0.58),  # Seat 3: right
    (0.54, 0.74, 0.84, 0.87),  # Seat 4: bottom-right
    (0.36, 0.84, 0.64, 0.97),  # Seat 5: hero
    (0.16, 0.74, 0.46, 0.87),  # Seat 6: bottom-left
    (0.03, 0.44, 0.22, 0.58),  # Seat 7: left
]

# Posições aproximadas dos avatares (para mapeamento nome→seat)
SEAT_AVATAR_CENTERS_F: list[tuple[float, float]] = [
    (0.24, 0.20),  # Seat 0: top-left
    (0.50, 0.14),  # Seat 1: top-center
    (0.76, 0.20),  # Seat 2: top-right
    (0.88, 0.50),  # Seat 3: right
    (0.68, 0.76),  # Seat 4: bottom-right
    (0.50, 0.84),  # Seat 5: bottom-center (hero)
    (0.32, 0.76),  # Seat 6: bottom-left
    (0.12, 0.50),  # Seat 7: left
]

ACTION_BAR_TOP_F = 0.89

_BB_RE    = re.compile(r'(\d[\d,\.]*)\s*BB', re.IGNORECASE)
# Fallback: aceita erros comuns de OCR do "BB" (B8, 88, BE, B, etc.)
_BB_FUZZY = re.compile(r'(\d[\d,\.]*)[\s]*(?:BB?|B[8Ee]|88|8B)', re.IGNORECASE)
_CALL_RE  = re.compile(r'pagar\s*(\d[\d,\.]*)\s*BB?', re.IGNORECASE)
_RAISE_RE = re.compile(r'aumentar\s*(?:para\s*)?(\d[\d,\.]*)\s*BB?', re.IGNORECASE)

FOLD_LABELS  = {'desistir', 'fold', 'desist'}
CHECK_LABELS = {'passar', 'check', 'pass'}
CALL_LABELS  = {'pagar', 'call', 'ligar', 'pago'}
RAISE_LABELS = {'aumentar', 'raise', 'aument'}


def _parse_bb(text: str) -> float | None:
    """
    '4 BB' → 4.0 | '21,5 BB' → 21.5 | '4E' (OCR error) → 4.0 | None
    Tenta padrão exato primeiro, depois fuzzy para erros de OCR do 'BB'.
    """
    for pat in (_BB_RE, _BB_FUZZY):
        m = pat.search(text)
        if m:
            try:
                v = float(m.group(1).replace(',', '.'))
                if 0.1 <= v <= 9999:
                    return v
            except ValueError:
                pass
    return None


def _ocr_small(img: np.ndarray) -> str:
    """OCR numa região pequena — upscale + RapidOCR."""
    if img is None or img.size == 0:
        return ""
    h, w = img.shape[:2]
    scale = max(2, int(50 / max(h, 1)))
    if scale > 1:
        img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
    try:
        from src.ocr_engine import _raw_ocr
        items = _raw_ocr(img)
        return " ".join(t for _, t, _ in items)
    except Exception:
        return ""


_STANDALONE_NUM = re.compile(r'(?<![,\d])(\d+(?:[,\.]\d+)?)(?![,\d])')


def read_seat_bets(crop: np.ndarray) -> dict[int, float | None]:
    """
    Lê os valores de aposta em frente a cada seat.
    Retorna {seat_idx: valor_bb} para os 8 seats (None = sem aposta visível).
    """
    h, w = crop.shape[:2]
    result: dict[int, float | None] = {}
    for i, (x1f, y1f, x2f, y2f) in enumerate(SEAT_BET_ROIS_F):
        roi = crop[int(y1f*h):int(y2f*h), int(x1f*w):int(x2f*w)]
        text = _ocr_small(roi)
        val = _parse_bb(text)

        # Fallback: texto curto com número isolado → provavelmente aposta
        # (chips de aposta têm textos curtos como "4E", "4", "2,5" sem "BB")
        if val is None and text and len(text.strip()) <= 8:
            m = _STANDALONE_NUM.search(text)
            if m:
                try:
                    v = float(m.group(1).replace(',', '.'))
                    if 0.1 <= v <= 500:  # range razoável para aposta em BB
                        val = v
                except ValueError:
                    pass

        result[i] = val
    return result


def read_action_labels(crop: np.ndarray) -> dict[int, str | None]:
    """
    Lê labels de ação abaixo dos seats (Passar, Straddle, Desistir...).
    Retorna {seat_idx: label_lower | None}.
    """
    h, w = crop.shape[:2]
    result: dict[int, str | None] = {}
    for i, (x1f, y1f, x2f, y2f) in enumerate(SEAT_LABEL_ROIS_F):
        roi = crop[int(y1f*h):int(y2f*h), int(x1f*w):int(x2f*w)]
        text = _ocr_small(roi).strip().lower()
        result[i] = text if text else None
    return result


def read_hero_buttons(crop: np.ndarray) -> dict:
    """
    Lê botões do hero: Desistir | Pagar X BB | Aumentar Y BB.
    Retorna {'has_buttons': bool, 'call': float|None, 'raise': float|None}.

    Estratégia robusta: extrai todos os valores BB da barra de ação e
    infere call/raise pela presença dos botões e pela ordem/tamanho.
    """
    h, w = crop.shape[:2]
    bar = crop[int(h * ACTION_BAR_TOP_F):, :]
    if bar.size == 0:
        return {'has_buttons': False, 'call': None, 'raise': None}

    text = _ocr_small(bar)
    tl = text.lower()

    has_fold  = any(f in tl for f in ('desistir', 'fold'))
    has_call  = any(c in tl for c in ('pagar', 'ligar', 'call'))
    has_raise = any(r in tl for r in ('aumentar', 'raise'))
    has_check = any(c in tl for c in ('passar', 'check'))

    has = has_fold or has_call or has_raise or has_check

    # Extrai todos os valores BB da barra (ex: "4BB", "6BB", "2BB")
    bb_vals = []
    for m in _BB_RE.finditer(tl):
        try:
            v = float(m.group(1).replace(',', '.'))
            if 0.1 <= v <= 5000:
                bb_vals.append(v)
        except ValueError:
            pass

    # Tenta match direto primeiro (ex: "pagar2bb", "pagar 4 bb")
    call_amount: float | None = None
    m = _CALL_RE.search(tl)
    if m:
        try:
            call_amount = float(m.group(1).replace(',', '.'))
        except ValueError:
            pass

    raise_amount: float | None = None
    m = _RAISE_RE.search(tl)
    if m:
        try:
            raise_amount = float(m.group(1).replace(',', '.'))
        except ValueError:
            pass

    # Fallback: infere da lista de valores BB
    if not call_amount and bb_vals:
        if has_call and has_raise and len(bb_vals) >= 2:
            # Menor = call, maior = raise
            bb_vals_sorted = sorted(bb_vals)
            call_amount  = bb_vals_sorted[0]
            raise_amount = bb_vals_sorted[-1]
        elif has_call:
            call_amount = bb_vals[0]
        elif has_check and not bb_vals:
            pass  # check disponível

    return {'has_buttons': has, 'call': call_amount, 'raise': raise_amount}


def map_bets_to_seats(
    seat_bets: dict[int, float | None],
    player_positions: list[dict],
    crop_w: int,
    crop_h: int,
) -> dict[str, float]:
    """
    Associa apostas por ROI ao jogador mais próximo espacialmente.

    player_positions: lista de {'name': str, 'cx': float, 'cy': float}
    Retorna {player_name: bet_bb}.
    """
    result: dict[str, float] = {}
    for seat_idx, bet in seat_bets.items():
        if bet is None or bet <= 0:
            continue
        ax_f, ay_f = SEAT_AVATAR_CENTERS_F[seat_idx]
        ax, ay = ax_f * crop_w, ay_f * crop_h

        best_name: str | None = None
        best_dist = 999.0
        for p in player_positions:
            dist = ((p['cx'] - ax)**2 + (p['cy'] - ay)**2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_name = p['name']

        if best_name and best_dist < crop_w * 0.30:
            result[best_name] = bet

    return result


# ---------------------------------------------------------------------------
# Diagnóstico: debug visual das ROIs num frame
# ---------------------------------------------------------------------------

def debug_draw_rois(crop: np.ndarray, out_path: str | None = None) -> np.ndarray:
    """Desenha todas as ROIs de aposta e label no frame para calibração."""
    vis = crop.copy()
    h, w = vis.shape[:2]

    for i, (x1f, y1f, x2f, y2f) in enumerate(SEAT_BET_ROIS_F):
        x1, y1, x2, y2 = int(x1f*w), int(y1f*h), int(x2f*w), int(y2f*h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(vis, f"B{i}", (x1+2, y1+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

    for i, (x1f, y1f, x2f, y2f) in enumerate(SEAT_LABEL_ROIS_F):
        x1, y1, x2, y2 = int(x1f*w), int(y1f*h), int(x2f*w), int(y2f*h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 165, 0), 1)
        cv2.putText(vis, f"L{i}", (x1+2, y1+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 165, 0), 1)

    if out_path:
        cv2.imwrite(out_path, vis)
    return vis
