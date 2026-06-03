"""
Calibrador visual de ROIs — apostas e nome/stack por seat.

Uso:
    python calibrate_action_rois.py                  # mesa1_HL4017
    python calibrate_action_rois.py mesa0_HL3458
    python calibrate_action_rois.py --mesa 3

Controles:
    A / D         Frame anterior / próximo (1 frame)
    W / X         Frame anterior / próximo (50 frames)
    ↑ / ↓         Seat anterior / próximo no menu
    Click menu    Seleciona seat diretamente
    Tab           Alterna modo: [Apostas] ↔ [Nome/Stack]
    Clique frame  Move a ROI do seat ativo para onde clicou (imediato)
    ENTER         Confirma como "calibrado" e avança ao próximo seat
    ESC / Z       Desfaz — restaura ROI original do seat ativo
    S             Salva ROIs em action_detector.py
    Q             Sair
"""
from __future__ import annotations
import cv2
import numpy as np
import sys, re, glob, json
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from src.action_detector import SEAT_BET_ROIS_F

# ─────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────
SIDE_W = 250
WIN_H  = 680
DISP_W = 960
WIN_W  = SIDE_W + DISP_W

ROI_HW = 0.055
ROI_HH = 0.040

SEAT_LABELS_SHORT = [
    "Top-Esq",  "Top-Ctr",  "Top-Dir",  "Direita",
    "Bot-Dir",  "Hero",     "Bot-Esq",  "Esquerda",
]

# Cores BGR
BG     = (28, 28, 28);   SIDE_BG = (40, 40, 40);  SEP   = (70, 70, 70)
TXT    = (220,220,220);  MUTED   = (110,110,110)
GREEN  = (60, 200, 60);  BLUE    = (255,160, 40);  ORANGE= (30,130,255)
YELLOW = (30, 220,220);  RED     = (50,  50,255);  WHITE = (255,255,255)
GRAY   = (90,  90, 90)

# ─────────────────────────────────────────────────────────────────
# Estado global
# ─────────────────────────────────────────────────────────────────
bet_rois:      list[list[float]] = [list(r) for r in SEAT_BET_ROIS_F]
bet_rois_orig: list[list[float]] = [list(r) for r in SEAT_BET_ROIS_F]  # para desfazer
name_rois:     list[list[float]] = [[0.0]*4] * 8
name_rois_orig:list[list[float]] = [[0.0]*4] * 8

bet_done:  list[bool] = [False]*8
name_done: list[bool] = [False]*8

active_seat = 0
mode        = 0          # 0=apostas, 1=nome/stack
frame_idx   = 0
frames: list[Path] = []
cur_img: np.ndarray | None = None

# Geometria do frame no canvas (atualizada a cada draw) — usada pelo mouse
_fx0 = SIDE_W; _fy0 = 0; _fnw = DISP_W; _fnh = WIN_H

seat_row_y: list[int] = [0]*8
ROW_H = 52

# ─────────────────────────────────────────────────────────────────
# Mouse — clique move a ROI imediatamente
# ─────────────────────────────────────────────────────────────────
def on_mouse(event, wx, wy, flags, _):
    global active_seat
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    # Clique na sidebar → seleciona seat
    if wx < SIDE_W:
        for i, sy in enumerate(seat_row_y):
            if sy <= wy < sy + ROW_H:
                active_seat = i
        return

    # Clique no frame → converte para fração e move ROI do seat ativo
    fx = wx - _fx0
    fy = wy - _fy0
    if _fnw > 0 and _fnh > 0 and 0 <= fx < _fnw and 0 <= fy < _fnh:
        cx_f = round(fx / _fnw, 3)
        cy_f = round(fy / _fnh, 3)
        r = [round(cx_f - ROI_HW, 3), round(cy_f - ROI_HH, 3),
             round(cx_f + ROI_HW, 3), round(cy_f + ROI_HH, 3)]
        if mode == 0:
            bet_rois[active_seat] = r
        else:
            name_rois[active_seat] = r
        print(f"  Seat {active_seat} ({SEAT_LABELS_SHORT[active_seat]}) "
              f"[{'apostas' if mode==0 else 'nome'}]: ({cx_f:.3f},{cy_f:.3f})")

# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
def draw_sidebar(canvas: np.ndarray, n_frames: int, ts: str):
    cv2.rectangle(canvas, (0,0), (SIDE_W, WIN_H), SIDE_BG, -1)

    # Título
    cv2.putText(canvas, "CALIBRAR ROIs", (10,22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLUE, 1)

    # Badge de modo
    mc = GREEN if mode==0 else YELLOW
    mode_txt = ["Apostas (chips)", "Nome / Stack"]
    cv2.rectangle(canvas, (6,28), (SIDE_W-6,50), mc, 1)
    cv2.putText(canvas, f"Modo: {mode_txt[mode]}", (10,44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, mc, 1)
    cv2.putText(canvas, "Tab=trocar", (10,58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.30, MUTED, 1)

    y = 65
    cv2.line(canvas, (4,y), (SIDE_W-4,y), SEP, 1)
    y += 4

    done_arr = bet_done  if mode==0 else name_done
    roi_arr  = bet_rois  if mode==0 else name_rois

    for i, lbl in enumerate(SEAT_LABELS_SHORT):
        seat_row_y[i] = y
        is_active = (i == active_seat)
        is_done   = done_arr[i]

        # Fundo
        bg = (65,65,65) if is_active else SIDE_BG
        cv2.rectangle(canvas, (2,y), (SIDE_W-2, y+ROW_H-2), bg, -1)

        # Barra lateral
        bar_c = BLUE if is_active else (GREEN if is_done else GRAY)
        cv2.rectangle(canvas, (2,y), (6, y+ROW_H-2), bar_c, -1)

        # S0 / label
        nc = WHITE if is_active else TXT
        cv2.putText(canvas, f"S{i}", (10, y+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, nc, 1)
        cv2.putText(canvas, lbl, (34, y+16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, nc, 1)

        # Status
        sc = GREEN if is_done else MUTED
        cv2.putText(canvas, "✓ calibrado" if is_done else "pendente",
                    (34, y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.30, sc, 1)

        # Fração atual (só quando ativo ou calibrado)
        if is_active or is_done:
            r = roi_arr[i]
            fstr = f"({r[0]:.2f},{r[1]:.2f})-({r[2]:.2f},{r[3]:.2f})"
            cv2.putText(canvas, fstr, (8, y+44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25, MUTED, 1)
        y += ROW_H

    # Frame info
    y += 4
    cv2.line(canvas, (4,y), (SIDE_W-4,y), SEP, 1)
    y += 10
    cv2.putText(canvas, f"Frame {frame_idx+1}/{n_frames}   {ts}",
                (8, y+10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, MUTED, 1)
    y += 16
    b = sum(bet_done); n = sum(name_done)
    cv2.putText(canvas, f"Apostas {b}/8   Nome {n}/8",
                (8, y+10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, TXT, 1)
    y += 18

    # Teclas
    cv2.line(canvas, (4,y), (SIDE_W-4,y), SEP, 1)
    y += 8
    for h in ["A/D  frame ±1", "W/X  frame ±50",
              "↑/↓  seat acima/abaixo",
              "Click  move ROI (imediato)",
              "ENTER  confirma + próximo",
              "Z/ESC  desfaz",
              "S  salva   Q  sair"]:
        cv2.putText(canvas, h, (8, y+10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, MUTED, 1)
        y += 14

# ─────────────────────────────────────────────────────────────────
# Frame area com ROIs
# ─────────────────────────────────────────────────────────────────
def draw_frame_area(canvas: np.ndarray, img: np.ndarray):
    global _fx0, _fy0, _fnw, _fnh
    ih, iw = img.shape[:2]
    avail_w = WIN_W - SIDE_W
    avail_h = WIN_H

    scale = min(avail_w/iw, avail_h/ih)
    nw = int(iw*scale)
    nh = int(ih*scale)
    x0 = SIDE_W + (avail_w-nw)//2
    y0 = (avail_h-nh)//2

    # Atualiza geometria global para o mouse
    _fx0, _fy0, _fnw, _fnh = x0, y0, nw, nh

    canvas[y0:y0+nh, x0:x0+nw] = cv2.resize(img, (nw,nh))

    def draw_roi(r, color, label, thick=1):
        if r[2] <= r[0] or r[3] <= r[1]:
            return
        p1 = (x0+int(r[0]*nw), y0+int(r[1]*nh))
        p2 = (x0+int(r[2]*nw), y0+int(r[3]*nh))
        cv2.rectangle(canvas, p1, p2, color, thick)
        cv2.putText(canvas, label, (p1[0]+2, p1[1]+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

    # ROIs de aposta (verde / azul se ativo)
    for i, r in enumerate(bet_rois):
        if i == active_seat and mode == 0:
            draw_roi(r, BLUE, f"B{i}", 2)
        elif bet_done[i]:
            draw_roi(r, GREEN, f"B{i}", 1)
        else:
            draw_roi(r, GRAY, f"B{i}", 1)

    # ROIs de nome (amarelo / azul se ativo)
    for i, r in enumerate(name_rois):
        if r[2] > r[0]:  # só se foi definida
            if i == active_seat and mode == 1:
                draw_roi(r, BLUE, f"N{i}", 2)
            elif name_done[i]:
                draw_roi(r, YELLOW, f"N{i}", 1)

    # Centro da ROI ativa marcado com crosshair
    r = bet_rois[active_seat] if mode==0 else name_rois[active_seat]
    if r[2] > r[0]:
        cx = x0 + int(((r[0]+r[2])/2)*nw)
        cy = y0 + int(((r[1]+r[3])/2)*nh)
        cv2.line(canvas, (cx-14,cy), (cx+14,cy), RED, 1)
        cv2.line(canvas, (cx,cy-14), (cx,cy+14), RED, 1)
        cv2.circle(canvas, (cx,cy), 3, RED, -1)

    # Instrução no rodapé
    mode_name = "chip de aposta (⚙ X BB)" if mode==0 else "nome / stack do jogador"
    inst = (f"Seat {active_seat} ({SEAT_LABELS_SHORT[active_seat]}) — "
            f"Clique no {mode_name} para mover ROI | ENTER=confirma")
    cv2.rectangle(canvas, (SIDE_W,WIN_H-22), (WIN_W,WIN_H), (0,0,0), -1)
    cv2.putText(canvas, inst, (SIDE_W+6, WIN_H-6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, BLUE, 1)

# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────
def ts_from_name(p: Path) -> str:
    m = re.search(r't(\d+)ms', p.name)
    return f"t={int(m.group(1))/1000:.1f}s" if m else p.stem

def load_frames_dir(mesa_dir: str) -> list[Path]:
    files = sorted(ROOT.glob(f"frames/{mesa_dir}/*.jpg"))
    if not files:
        files = sorted(f for d in ROOT.glob(f"frames/*{mesa_dir}*") for f in d.glob("*.jpg"))
    return files

def confirm_seat():
    """Marca o seat ativo como confirmado e avança para o próximo pendente."""
    global active_seat
    if mode == 0:
        bet_done[active_seat] = True
        print(f"  ✓ Seat {active_seat} aposta confirmada: {bet_rois[active_seat]}")
    else:
        name_done[active_seat] = True
        print(f"  ✓ Seat {active_seat} nome confirmado: {name_rois[active_seat]}")

    done_arr = bet_done if mode==0 else name_done
    for i in range(1, 9):
        nxt = (active_seat+i) % 8
        if not done_arr[nxt]:
            active_seat = nxt
            return
    print(f"  Todos os {'apostas' if mode==0 else 'nomes'} confirmados!")

def undo_seat():
    """Restaura a ROI original do seat ativo."""
    if mode == 0:
        bet_rois[active_seat] = list(bet_rois_orig[active_seat])
        bet_done[active_seat] = False
        print(f"  Seat {active_seat} restaurado: {bet_rois[active_seat]}")
    else:
        name_rois[active_seat] = list(name_rois_orig[active_seat])
        name_done[active_seat] = False
        print(f"  Seat {active_seat} nome restaurado.")

def save_rois():
    det_path = ROOT / "src" / "action_detector.py"
    lines_in = det_path.read_text(encoding='utf-8').splitlines()

    start = end = -1
    depth = 0
    for i, ln in enumerate(lines_in):
        if start == -1 and ln.strip().startswith("SEAT_BET_ROIS_F"):
            start = i
        if start != -1:
            depth += ln.count('[') - ln.count(']')
            if depth <= 0 and i >= start:
                end = i
                break

    if start == -1 or end == -1:
        print("  WARN: não encontrei SEAT_BET_ROIS_F no arquivo.")
        return

    new_block = ["SEAT_BET_ROIS_F: list[tuple[float, float, float, float]] = ["]
    for i, r in enumerate(bet_rois):
        st = "calibrado" if bet_done[i] else "estimado"
        new_block.append(
            f"    ({r[0]:.3f}, {r[1]:.3f}, {r[2]:.3f}, {r[3]:.3f}),"
            f"  # S{i} {SEAT_LABELS_SHORT[i]} — {st}"
        )
    new_block.append("]")

    out = lines_in[:start] + new_block + lines_in[end+1:]
    det_path.write_text("\n".join(out) + "\n", encoding='utf-8')
    print(f"  Salvo → {det_path}")

    if any(name_done):
        jp = ROOT / "src" / "seat_name_rois.json"
        jp.write_text(json.dumps(name_rois, indent=2))
        print(f"  Nome/Stack → {jp}")

# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main():
    global active_seat, frame_idx, cur_img, frames, mode

    mesa_dir = "mesa1_HL4017"
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--mesa" and i+1 < len(args):
            n = args[i+1]
            cs = sorted(ROOT.glob(f"frames/mesa{n}_*"))
            if cs:
                mesa_dir = cs[0].name
            i += 2
        elif not a.startswith("-"):
            mesa_dir = a; i += 1
        else:
            i += 1

    frames = load_frames_dir(mesa_dir)
    if not frames:
        print(f"Sem frames em frames/{mesa_dir}/")
        for d in sorted(ROOT.glob("frames/mesa*")):
            print(f"  {d.name}  ({len(list(d.glob('*.jpg')))} frames)")
        return

    print(f"\nCalibrador — {mesa_dir}  ({len(frames)} frames)")
    print("A/D=±1  W/X=±50  ↑↓=seat  Tab=modo  Click=move ROI  ENTER=confirma  Z=desfaz  S=salva  Q=sai\n")

    cv2.namedWindow("Calibrador", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Calibrador", WIN_W, WIN_H)
    cv2.setMouseCallback("Calibrador", on_mouse)

    cur_img = cv2.imread(str(frames[0]))

    while True:
        canvas = np.full((WIN_H, WIN_W, 3), BG, dtype=np.uint8)
        ts = ts_from_name(frames[frame_idx])
        draw_sidebar(canvas, len(frames), ts)
        if cur_img is not None:
            draw_frame_area(canvas, cur_img)

        cv2.imshow("Calibrador", canvas)

        raw = cv2.waitKey(20)
        if raw == -1:
            try:
                if cv2.getWindowProperty("Calibrador", cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                break
            continue

        k = raw & 0xFF

        # Navegação de frames
        step = 0
        if   raw in (2424832,65361) or k==ord('a') or k==ord('A'): step = -1
        elif raw in (2555904,65363) or k==ord('d') or k==ord('D'): step =  1
        elif raw in (2162688,65365) or k==ord('w') or k==ord('W'): step = -50
        elif raw in (2228224,65366) or k==ord('x') or k==ord('X'): step = 50
        if step:
            frame_idx = max(0, min(len(frames)-1, frame_idx+step))
            cur_img = cv2.imread(str(frames[frame_idx]))
            continue

        # Navegação de seat (setas cima/baixo)
        if raw in (2490368,65362) or k==82:
            active_seat = (active_seat-1) % 8; continue
        if raw in (2621440,65364) or k==84:
            active_seat = (active_seat+1) % 8; continue

        if   k == 9:                           mode = 1-mode    # Tab
        elif k in (13,10):                     confirm_seat()   # ENTER
        elif k==27 or k==ord('z') or k==ord('Z'): undo_seat()  # ESC/Z
        elif k==ord('s') or k==ord('S'):       save_rois()
        elif k==ord('q') or k==ord('Q'):       break
        elif ord('0') <= k <= ord('7'):        active_seat = k-ord('0')

    cv2.destroyAllWindows()

    done = sum(bet_done)
    print(f"\nEncerrado. {done}/8 apostas, {sum(name_done)}/8 nomes calibrados.")
    if done > 0 or any(name_done):
        ans = input("Salvar em src/action_detector.py? [S/n] ").strip().lower()
        if ans in ('','s','y'):
            save_rois()

if __name__ == "__main__":
    main()
