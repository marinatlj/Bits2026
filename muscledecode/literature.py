"""Local literature review. Never uses confidence, area or missing masks as fat grades."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path

from . import analysis
from .labels import ES, SIDE_ES

PATTERNS = json.loads(Path(__file__).with_name("patterns.json").read_text(encoding="utf8"))


def observations(result, excluded=()):
    """Only explicit reviewed ordinal measurements. Reject duplicate or ambiguous keys."""
    index = defaultdict(list)
    for f in result["findings"]:
        if f["is_bone"] or f["status"] != "identificado" or f["side"] not in ("left", "right"):
            continue
        label = f["label"]
        for item in (result.get("fat") or {}).get(label, []):
            k = item.get("slice")
            if type(k) is not int or k in excluded:
                continue
            pt = result["profiles"].get(label, {}).get(k)
            if not pt or not (pt["agreement"] >= analysis.TTA_OK and pt["confidence"] >= analysis.CONF_OK):
                continue
            grade, scale = item.get("grade"), item.get("scale")
            if (item.get("reviewed") is not True or not str(item.get("basis") or "").strip()
                    or scale != "Mercuri-0-4" or type(grade) is not int or not 0 <= grade <= 4):
                continue
            index[f["side"], k, f["anatomy"]].append((label, grade))
    return {key: values[0] for key, values in index.items() if len(values) == 1}


def contrasts(pattern, data):
    """Show the direction of each observed pair, never a disease score."""
    for (side, k, muscle), (label, grade) in sorted(data.items()):
        if muscle not in pattern["higher"]:
            continue
        for other in pattern["lower"]:
            match = data.get((side, k, other))
            if match is None:
                continue
            second, value = match
            direction = "Mismo sentido" if grade > value else "Sentido contrario" if grade < value else "Sin diferencia"
            yield side, k, label, muscle, grade, second, other, value, direction


def automatic_rows(result, excluded):
    """Separate T1 signal from reviewed grades. Keep matched, reliable slices only."""
    data = {}
    for f in result["findings"]:
        est = f.get("fat_infiltration") or {}
        if est.get("sensitivity") or f["status"] != "identificado" or est.get("grade") is None or f["side"] not in ("left", "right"):
            continue
        for row in est["evidence"]:
            k = row["slice"]
            pt = result["profiles"][f["label"]].get(k)
            if k in excluded or not pt or not (pt["agreement"] >= analysis.TTA_OK and pt["confidence"] >= analysis.CONF_OK):
                continue
            data[f["side"], k, f["anatomy"]] = f["label"], row
    return data


def pattern_pairs(pattern):
    """Extra comparisons must be explicit, never a cross-product between regions."""
    return list(dict.fromkeys([(a,b) for a in pattern["higher"] for b in pattern["lower"]]
                              + [tuple(pair) for pair in pattern.get("pairs", [])]))


def rank_scores(series):
    """Pool runs within side first, then sides, then anatomical pairs."""
    pooled = defaultdict(lambda: defaultdict(list))
    for sample in series:
        for code, record in sample.items():
            for key, value in record["votes"].items():
                pooled[code][key].append(value)
    scores = {}
    for code, keys in pooled.items():
        by_pair = defaultdict(list)
        for (a,b,side), values in keys.items():
            by_pair[a,b].append(sum(values)/len(values))
        n = series[0][code]["total"]
        # Half weight for unilateral support, missing data contributes zero.
        scores[code] = round(sum(sum(values)/2 for values in by_pair.values())/n, 8)
    return scores


def top_k(scores, k):
    """Abstain on non-positive evidence or ties crossing the kth position."""
    positive = {code:s for code,s in scores.items() if s > 0}
    return {code for code,s in positive.items() if sum(v >= s for v in positive.values()) <= k}


def paired_signal(pattern, data, jump, *, gaps=(), counts=None):
    """Count each anatomical pair once. Pool neither sides nor separated runs."""
    pairs = defaultdict(list)
    for (side, k, a), (lab, x) in sorted(data.items()):
        for high,b in pattern_pairs(pattern):
            if a != high:
                continue
            match = data.get((side,k,b))
            if match:
                lab2, y = match
                pairs[a,b,side,lab,lab2].append((k,x,y))
    lines = []
    outcomes = defaultdict(set)
    votes = defaultdict(list)
    for (a,b,side,lab,lab2), samples in sorted(pairs.items()):
        runs = []
        for k,x,y in samples:
            if not runs or k != runs[-1][-1][0]+1 or (k <= len(gaps) and gaps[k-1]):
                runs.append([])
            runs[-1].append((k,x,y))
        for run in runs:
            if len(run)<2:
                continue
            def avg(at, key):
                return sum(100 * r[at][key] / r[at]["pixels"] for r in run) / len(run)
            x, y = avg(1,"bright_pixels"), avg(2,"bright_pixels")
            # A single opposite slice vetoes a directional conclusion for this run.
            def sign(r):
                u,v = r[1:]
                if u["low_count"]*v["pixels"] > v["high_count"]*u["pixels"]:
                    return 1
                if v["low_count"]*u["pixels"] > u["high_count"]*v["pixels"]:
                    return -1
                return 0
            directions = [sign(r) for r in run]
            votes[a,b,side].append(sum(directions)/len(run))
            signs = set(directions)
            val = next(iter(signs)) if len(signs)==1 else 0
            outcomes[a,b].add(val)
            direction = {1:"Mismo sentido que el patrón",-1:"Sentido contrario al patrón",0:"Sin separación estable"}[val]
            words = {1:"a favor", -1:"en contra", 0:"sin separación"}
            links = " ".join(f'<span>{words[d]} · ' + jump(lab,k,str(k)) + " / " + jump(lab2,k,str(k)) + "</span>"
                             for (k,_,_),d in zip(run,directions))
            direction += (f' · {directions.count(1)} a favor, {directions.count(-1)} en contra, '
                          f'{directions.count(0)} sin separación')
            lines.append(f'<li>{SIDE_ES[side]} · {ES[a]} {x:.1f}% frente a {ES[b]} {y:.1f}% · {direction}'
                         f'<details><summary>Cortes {run[0][0]}–{run[-1][0]} · primer / segundo músculo</summary>{links}</details></li>')
    total = len(pattern_pairs(pattern))
    agree = sum(s=={1} for s in outcomes.values())
    opposite = sum(s=={-1} for s in outcomes.values())
    if counts is not None:
        counts.update(votes={k:sum(v)/len(v) for k,v in votes.items()},total=total, covered=len(outcomes), agree=agree, opposite=opposite,
                      uncertain=len(outcomes)-agree-opposite)
    missing = [f"{ES[a]} / {ES[b]}" for a,b in pattern_pairs(pattern) if (a,b) not in outcomes]
    if not lines:
        return ""
    absent = ("<p>Sin datos suficientes para comparar · " + ", ".join(missing) + "</p>") if missing else ""
    return ('<details class="md-auto"><summary>Señal T1 automática · sin revisión médica</summary>'
            '<p>Media del porcentaje de píxeles brillantes en cortes comunes. '
            'Se exige separación estable al variar el umbral en cada corte del tramo.</p><ul>'
            + "".join(lines) + "</ul>" + absent + "</details>")


def overview(records):
    rows = []
    scores = rank_scores([dict(records)])
    selected = top_k(scores, 3)
    records = sorted(records,key=lambda item: scores.get(item[0], -2),reverse=True)
    options = ", ".join(code for code,_ in records if code in selected) or "Sin evidencia neta positiva que permita priorizar"
    for code, stats in records:
        n = stats["total"]
        if not n:
            rows.append(f'<tr><th>{code}</th><td colspan="6">Solo referencia descriptiva</td></tr>')
            continue
        covered = stats["covered"]
        points = f"{scores[code]:+.4f}" if code in scores else "—"
        rows.append(f'<tr><th>{code}</th><td>{stats["agree"]}</td><td>{stats["opposite"]}</td>'
                    f'<td>{stats["uncertain"]}</td><td>{n-covered}</td><td>{covered}/{n}</td><td>{points}</td></tr>')
    return """<details class="md-matrix" open><summary>Comparación exploratoria de patrones · señal T1</summary>
    <p><b>Fichas a revisar en esta serie</b> · <span class="md-priority">""" + options + """</span></p>
    <p>Índice experimental de −1 a +1. Cada corte aporta +1 a favor, −1 en contra o 0 sin separación.
    Se promedian los cortes y tramos por lado y se divide la suma por el doble del total de parejas.
    El índice conserva coincidencias parciales incluso si la pareja queda indeterminada.
    Un lado ausente aporta cero. Solo se destacan hasta tres índices positivos, sin resolver empates en el límite.</p>
    <p>Se cuenta cada pareja muscular una vez, aunque aparezca en ambos lados.
    Se necesitan al menos dos cortes contiguos del mismo lado, sin saltos de adquisición.
    Se excluyen grados inestables. Si los lados o tramos difieren, la pareja queda indeterminada.
    La cobertura indica parejas observadas sobre las codificadas en cada ficha.</p>
    <div style="overflow:auto"><table><thead><tr><th>Grupo</th><th>Coinciden</th><th>Contradicen</th>
    <th>Indeterminadas</th><th>Sin datos</th><th>Cobertura</th><th>Índice</th></tr></thead><tbody>""" + "".join(rows) + """
    </tbody></table></div><p>Los grupos tienen distinto número de parejas y comparten músculos.
    Los recuentos no son probabilidades ni permiten ordenar diagnósticos. Consulte las fichas para revisar cada tramo.</p></details>"""


def panel(result, jump, excluded=()):
    data = observations(result, excluded)
    intro = ("Se comparan grados revisados de la misma escala, lado y corte." if data else
             "Sin grados comparables revisados. Se muestran únicamente referencias bibliográficas.")
    auto = automatic_rows(result, excluded)
    if auto and not data:
        intro = "Contrastes exploratorios de señal T1, separados de los grados revisados."
    blocks, records = [], []
    for p in PATTERNS:
        def names(key):
            return ", ".join(ES[m] for m in p[key]) or "Sin contraste individual codificado"

        refs = "<br>".join(escape(s["file"]) + " (PDF, pág. " + ", ".join(map(str, s["pages"])) + ")"
                          + (" · " + escape(s["note"]) if s.get("note") else "") for s in p["sources"])
        rows = []
        for side, k, lab, a, x, lab2, b, y, direction in contrasts(p, data):
            first = jump(lab, k, f"{ES[a]} · {x}")
            second = jump(lab2, k, f"{ES[b]} · {y}")
            rows.append(f"<li>{SIDE_ES[side]} · corte {k} · {first} frente a {second} · {direction}</li>")
        summary = ("<details><summary>Contrastes observados · Mercuri 0–4</summary><ul>"
                   + "".join(rows) + "</ul></details>" if rows else
                   "<small>Sin comparación individual disponible.</small>")
        stats = {}
        automatic = paired_signal(p, auto, jump, gaps=result["volume"].meta.get("gap_after", []), counts=stats)
        records.append((p["code"],stats))
        if automatic and not rows:
            summary = ""
        more = " · ".join(f"{ES[a]} frente a {ES[b]}" for a,b in p.get("pairs",[]))
        extra = f"<p>Contrastes adicionales · {more}</p>" if more else ""
        blocks.append(f"""<details class="md-pattern"><summary>{escape(p['code'])} · {escape(p['title'])}</summary>
        <p><b>Mayor afectación descrita</b> · {names('higher')}</p>
        <p><b>Preservación relativa</b> · {names('lower')}</p>
        {extra}<p>{escape(p['context'])}</p><p><small>{refs}</small></p>{summary}{automatic}</details>""")
    matrix = overview(records) if any("fat_infiltration" in f for f in result["findings"]) else ""
    return matrix + f"""<details class="md-literature"><summary>Patrones publicados · {len(blocks)} grupos</summary>
    <p>{intro} Los patrones se solapan. Esta selección bibliográfica no está validada como
    clasificador y no estima probabilidades. La ausencia de una medición no implica preservación.</p>
    {''.join(blocks)}</details>"""
