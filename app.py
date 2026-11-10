"""
NEURO//SIM — Simulador de Actividad Neuronal
============================================

Aplicación Streamlit que:
  1. Recibe un caso clínico / situación emocional en lenguaje natural.
  2. Usa LangChain + Gemini (langchain-google-genai) para razonar qué regiones
     cerebrales y neurotransmisores se activan, devolviendo un JSON estricto.
  3. Valida y normaliza ese JSON (Pydantic + reparaciones heurísticas).
  4. Renderiza un grafo cerebral 3D (Plotly) con estética cyberpunk, aplicando
     exactamente los colores devueltos por el modelo.
  5. Guarda un historial navegable de casos en st.session_state.

Ver README.md (ejecución) y DOCUMENTATION.md (matemática y diseño).

AVISO: herramienta educativa / de simulación. No es un dispositivo médico ni
sustituye la evaluación de un profesional de la salud mental.
"""

from __future__ import annotations

import html
import json
import os
import re
import textwrap
import unicodedata
import uuid
from datetime import datetime
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, ValidationError, field_validator, model_validator

# --- Dependencias opcionales -------------------------------------------------
try:  # Carga variables desde .env si python-dotenv está instalado.
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

try:
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI

    LANGCHAIN_OK = True
    LANGCHAIN_ERR = ""
except Exception as _exc:  # pragma: no cover
    LANGCHAIN_OK = False
    LANGCHAIN_ERR = str(_exc)

from medgemma_service import (
    generar_siguiente_pregunta_medgemma,
    generar_informe_clinico_medgemma,
    determinar_fase_actual,
    InformeMedicoCompleto,
    FASES_ENTREVISTA,
)
from gemini_validator import (
    validar_prediagnostico_con_gemini,
    DictamenValidacionGemini,
)
from report_generator import (
    generar_pdf_informe_medico,
)


st.set_page_config(
    page_title="NEURO//SIM · Simulador de Actividad Neuronal",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# 1. DICCIONARIO DE COLORES NEUROLÓGICOS
# =============================================================================
BG_COLOR = "#05060F"
INACTIVE_NODE_COLOR = "#3A5F7A"
SHELL_COLOR = "#00E5FF"

COLOR_PALETTE: Dict[str, Dict[str, str]] = {
    "estres": {
        "hex": "#FF1744",
        "nombre": "Rojo",
        "significado": "Estrés, amenaza, miedo, alarma (eje HPA / sistema simpático)",
    },
    "recompensa": {
        "hex": "#FFD600",
        "nombre": "Amarillo",
        "significado": "Recompensa, placer, motivación, anticipación (vía dopaminérgica)",
    },
    "calma": {
        "hex": "#2979FF",
        "nombre": "Azul",
        "significado": "Lógica, calma, control cognitivo y regulación top-down",
    },
    "emocion_intensa": {
        "hex": "#FF00E5",
        "nombre": "Magenta",
        "significado": "Emociones intensas: tristeza profunda, amor, ira, apego",
    },
    "memoria": {
        "hex": "#00E676",
        "nombre": "Verde",
        "significado": "Memoria, aprendizaje, recuerdo autobiográfico",
    },
    "dolor": {
        "hex": "#FF9100",
        "nombre": "Naranja",
        "significado": "Dolor físico o social, malestar visceral, interocepción",
    },
    "sensorial": {
        "hex": "#00E5FF",
        "nombre": "Cian",
        "significado": "Procesamiento sensorial, motor y de alerta perceptiva",
    },
    "inhibicion": {
        "hex": "#7C4DFF",
        "nombre": "Violeta",
        "significado": "Inhibición, supresión, fatiga o hipoactividad funcional",
    },
}

# Nombres de color en texto libre -> HEX (por si el modelo responde "rojo").
COLOR_NAME_MAP: Dict[str, str] = {
    "rojo": "#FF1744", "red": "#FF1744", "carmesi": "#FF1744",
    "amarillo": "#FFD600", "yellow": "#FFD600", "dorado": "#FFD600", "gold": "#FFD600",
    "azul": "#2979FF", "blue": "#2979FF",
    "magenta": "#FF00E5", "fucsia": "#FF00E5", "fuchsia": "#FF00E5", "rosa": "#FF00E5", "pink": "#FF00E5",
    "verde": "#00E676", "green": "#00E676",
    "naranja": "#FF9100", "orange": "#FF9100",
    "cian": "#00E5FF", "cyan": "#00E5FF", "celeste": "#00E5FF", "turquesa": "#00E5FF",
    "violeta": "#7C4DFF", "morado": "#7C4DFF", "purpura": "#7C4DFF", "purple": "#7C4DFF", "violet": "#7C4DFF",
}

# Palabras clave -> categoría del diccionario.
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "estres": ["estres", "miedo", "amenaza", "peligro", "ansiedad", "alarma", "panico", "alerta_amenaza", "stress", "fear", "threat"],
    "recompensa": ["recompensa", "placer", "motivacion", "euforia", "deseo", "craving", "anticipacion", "reward", "pleasure"],
    "calma": ["calma", "logica", "control", "regulacion", "cognitiv", "razonamiento", "ejecutiv", "calm", "logic"],
    "emocion_intensa": ["emocion_intensa", "emocion", "tristeza", "amor", "ira", "apego", "rabia", "sadness", "love", "anger"],
    "memoria": ["memoria", "aprendizaje", "recuerdo", "memory", "learning"],
    "dolor": ["dolor", "malestar", "interocep", "visceral", "pain", "nausea"],
    "sensorial": ["sensorial", "motor", "percep", "sensory", "vigilancia"],
    "inhibicion": ["inhibicion", "supresion", "fatiga", "hipoactiv", "depresion_actividad", "inhibition", "apatia"],
}

SEVERITY_COLORS = {"leve": "#00E676", "moderado": "#FFD600", "severo": "#FF1744"}
SEVERITY_EMOJI = {"leve": "🟢", "moderado": "🟡", "severo": "🔴"}


# =============================================================================
# 2. MAPA CEREBRAL BASE (coordenadas MNI aproximadas, en milímetros)
#    x: izquierda(-) / derecha(+) · y: posterior(-) / anterior(+) · z: inferior(-) / superior(+)
# =============================================================================
BRAIN_REGIONS: Dict[str, Dict[str, Any]] = {
    "corteza_prefrontal_dorsolateral": {
        "nombre": "Corteza Prefrontal Dorsolateral", "abrev": "CPFdl", "mni": (40, 35, 30), "bilateral": True,
        "funcion": "Control ejecutivo, memoria de trabajo, regulación cognitiva de la emoción.",
        "aliases": ["corteza prefrontal", "prefrontal", "cpf", "dlpfc", "pfc", "corteza frontal", "lobulo frontal", "prefrontal dorsolateral"],
    },
    "corteza_prefrontal_ventromedial": {
        "nombre": "Corteza Prefrontal Ventromedial", "abrev": "CPFvm", "mni": (0, 45, -12), "bilateral": False,
        "funcion": "Valoración emocional, extinción del miedo, toma de decisiones con carga afectiva.",
        "aliases": ["vmpfc", "prefrontal ventromedial", "corteza prefrontal medial", "mpfc", "cpfvm"],
    },
    "corteza_orbitofrontal": {
        "nombre": "Corteza Orbitofrontal", "abrev": "COF", "mni": (26, 40, -18), "bilateral": True,
        "funcion": "Valor subjetivo de recompensas y castigos, conducta social.",
        "aliases": ["orbitofrontal", "ofc", "cof"],
    },
    "corteza_cingulada_anterior": {
        "nombre": "Corteza Cingulada Anterior", "abrev": "CCA", "mni": (0, 30, 22), "bilateral": False,
        "funcion": "Detección de conflicto, dolor social, monitorización del error, red de saliencia.",
        "aliases": ["cingulada anterior", "cingulo anterior", "acc", "cca", "giro cingulado", "cingulado"],
    },
    "corteza_cingulada_posterior": {
        "nombre": "Corteza Cingulada Posterior", "abrev": "CCP", "mni": (0, -52, 28), "bilateral": False,
        "funcion": "Red neuronal por defecto, pensamiento autorreferencial, rumiación.",
        "aliases": ["cingulada posterior", "pcc", "ccp", "red por defecto", "default mode", "precuneo"],
    },
    "insula": {
        "nombre": "Ínsula", "abrev": "INS", "mni": (38, 6, 2), "bilateral": True,
        "funcion": "Interocepción, conciencia corporal, asco, empatía con el dolor.",
        "aliases": ["insula", "corteza insular", "ins"],
    },
    "amigdala": {
        "nombre": "Amígdala", "abrev": "AMG", "mni": (22, -4, -18), "bilateral": True,
        "funcion": "Detección de amenazas, miedo, saliencia emocional y memoria emocional.",
        "aliases": ["amigdala", "amygdala", "complejo amigdalino", "amg"],
    },
    "hipocampo": {
        "nombre": "Hipocampo", "abrev": "HIP", "mni": (28, -24, -12), "bilateral": True,
        "funcion": "Memoria episódica y contextual; regulación del eje HPA.",
        "aliases": ["hipocampo", "hippocampus", "formacion hipocampal", "hip"],
    },
    "hipotalamo": {
        "nombre": "Hipotálamo", "abrev": "HTL", "mni": (0, -4, -10), "bilateral": False,
        "funcion": "Homeostasis, eje HPA (CRH→ACTH→cortisol), sueño, apetito, sistema autónomo.",
        "aliases": ["hipotalamo", "hypothalamus", "eje hpa", "htl"],
    },
    "talamo": {
        "nombre": "Tálamo", "abrev": "TAL", "mni": (10, -18, 8), "bilateral": True,
        "funcion": "Relevo sensorial hacia la corteza; vía rápida de amenaza hacia la amígdala.",
        "aliases": ["talamo", "thalamus", "tal"],
    },
    "nucleo_accumbens": {
        "nombre": "Núcleo Accumbens (Sistema de Recompensa)", "abrev": "NAc", "mni": (10, 12, -8), "bilateral": True,
        "funcion": "Núcleo del sistema de recompensa: placer, motivación, refuerzo y craving.",
        "aliases": ["accumbens", "nucleo accumbens", "nac", "sistema de recompensa", "estriado ventral", "ventral striatum", "recompensa", "circuito de recompensa"],
    },
    "area_tegmental_ventral": {
        "nombre": "Área Tegmental Ventral", "abrev": "ATV", "mni": (0, -16, -14), "bilateral": False,
        "funcion": "Origen de las vías dopaminérgicas mesolímbica y mesocortical.",
        "aliases": ["tegmental ventral", "vta", "atv", "area tegmental"],
    },
    "sustancia_gris_periacueductal": {
        "nombre": "Sustancia Gris Periacueductal", "abrev": "SGP", "mni": (0, -30, -8), "bilateral": False,
        "funcion": "Respuestas defensivas (lucha, huida, congelamiento) y modulación del dolor.",
        "aliases": ["periacueductal", "pag", "sgp", "gris periacueductal"],
    },
    "locus_coeruleus": {
        "nombre": "Locus Coeruleus", "abrev": "LC", "mni": (0, -37, -24), "bilateral": False,
        "funcion": "Principal fuente de noradrenalina: vigilancia, alerta y respuesta al estrés.",
        "aliases": ["locus coeruleus", "locus ceruleus", "lc", "nucleo noradrenergico"],
    },
    "nucleos_rafe": {
        "nombre": "Núcleos del Rafe", "abrev": "RAF", "mni": (0, -27, -20), "bilateral": False,
        "funcion": "Principal fuente de serotonina: estado de ánimo, sueño, impulsividad.",
        "aliases": ["rafe", "raphe", "nucleos del rafe", "nucleo del rafe", "raf"],
    },
    "tronco_encefalico": {
        "nombre": "Tronco Encefálico / Bulbo", "abrev": "TE", "mni": (0, -30, -42), "bilateral": False,
        "funcion": "Control autonómico vital: frecuencia cardíaca, respiración, tono vagal.",
        "aliases": ["tronco encefalico", "tronco cerebral", "bulbo", "bulbo raquideo", "brainstem", "medula oblonga", "nucleo del tracto solitario", "te"],
    },
    "cerebelo": {
        "nombre": "Cerebelo", "abrev": "CRB", "mni": (22, -62, -34), "bilateral": True,
        "funcion": "Coordinación motora, tono postural, modulación afectiva (vermis).",
        "aliases": ["cerebelo", "cerebellum", "vermis", "crb"],
    },
    "corteza_motora": {
        "nombre": "Corteza Motora", "abrev": "M1", "mni": (36, -18, 58), "bilateral": True,
        "funcion": "Planificación y ejecución del movimiento voluntario; tensión muscular.",
        "aliases": ["corteza motora", "motora", "motor", "m1", "corteza premotora", "area motora suplementaria"],
    },
    "corteza_somatosensorial": {
        "nombre": "Corteza Somatosensorial", "abrev": "S1", "mni": (42, -32, 52), "bilateral": True,
        "funcion": "Procesamiento del tacto, dolor y sensaciones corporales.",
        "aliases": ["somatosensorial", "s1", "corteza sensorial", "lobulo parietal", "parietal"],
    },
    "corteza_visual": {
        "nombre": "Corteza Visual (Occipital)", "abrev": "V1", "mni": (12, -90, 4), "bilateral": True,
        "funcion": "Procesamiento visual; hiperactivación en estados de hipervigilancia.",
        "aliases": ["visual", "occipital", "v1", "corteza occipital", "lobulo occipital"],
    },
}

# (región A, región B, nombre de la vía)
CONNECTIONS: List[Tuple[str, str, str]] = [
    ("amigdala", "hipotalamo", "Estría terminal / vía amigdalofugal ventral"),
    ("amigdala", "hipocampo", "Circuito amígdala-hipocampo (memoria emocional)"),
    ("amigdala", "corteza_prefrontal_ventromedial", "Circuito de regulación emocional CPFvm-amígdala"),
    ("amigdala", "corteza_orbitofrontal", "Fascículo uncinado"),
    ("amigdala", "talamo", "Vía rápida tálamo-amigdalina (LeDoux)"),
    ("amigdala", "insula", "Conexión amígdala-ínsula (saliencia interoceptiva)"),
    ("amigdala", "sustancia_gris_periacueductal", "Vía defensiva amígdala-SGP"),
    ("amigdala", "locus_coeruleus", "Proyección amígdala-LC (alerta noradrenérgica)"),
    ("amigdala", "nucleo_accumbens", "Conexión amígdala-estriado ventral"),
    ("amigdala", "corteza_cingulada_anterior", "Conexión amígdala-CCA"),
    ("hipocampo", "corteza_prefrontal_ventromedial", "Vía hipocampo-prefrontal"),
    ("hipocampo", "hipotalamo", "Fórnix"),
    ("hipocampo", "corteza_cingulada_posterior", "Conexión hipocampo-red por defecto"),
    ("hipocampo", "nucleo_accumbens", "Proyección hipocampo-accumbens (contexto de recompensa)"),
    ("area_tegmental_ventral", "nucleo_accumbens", "Vía dopaminérgica mesolímbica"),
    ("area_tegmental_ventral", "corteza_prefrontal_dorsolateral", "Vía dopaminérgica mesocortical"),
    ("area_tegmental_ventral", "corteza_prefrontal_ventromedial", "Vía mesocortical medial"),
    ("nucleo_accumbens", "corteza_orbitofrontal", "Bucle orbitofronto-estriatal"),
    ("nucleo_accumbens", "corteza_prefrontal_ventromedial", "Bucle prefronto-estriatal ventral"),
    ("talamo", "corteza_prefrontal_dorsolateral", "Radiación talámica anterior"),
    ("talamo", "corteza_motora", "Proyección tálamo-cortical motora"),
    ("talamo", "corteza_somatosensorial", "Radiación talámica somatosensorial"),
    ("talamo", "corteza_visual", "Radiación óptica"),
    ("talamo", "insula", "Proyección tálamo-insular (interocepción)"),
    ("talamo", "corteza_cingulada_anterior", "Proyección tálamo-cingulada"),
    ("corteza_cingulada_anterior", "corteza_prefrontal_dorsolateral", "Red de control cognitivo"),
    ("corteza_cingulada_anterior", "insula", "Red de saliencia"),
    ("corteza_cingulada_anterior", "corteza_cingulada_posterior", "Haz del cíngulo"),
    ("corteza_prefrontal_ventromedial", "corteza_cingulada_posterior", "Red neuronal por defecto"),
    ("corteza_prefrontal_dorsolateral", "corteza_motora", "Conexión prefronto-motora"),
    ("hipotalamo", "tronco_encefalico", "Eje hipotálamo-autonómico"),
    ("hipotalamo", "sustancia_gris_periacueductal", "Conexión hipotálamo-SGP"),
    ("locus_coeruleus", "corteza_prefrontal_dorsolateral", "Proyección noradrenérgica cortical"),
    ("locus_coeruleus", "tronco_encefalico", "Integración autonómica pontina"),
    ("nucleos_rafe", "corteza_prefrontal_ventromedial", "Proyección serotoninérgica prefrontal"),
    ("nucleos_rafe", "hipocampo", "Proyección serotoninérgica hipocampal"),
    ("nucleos_rafe", "amigdala", "Proyección serotoninérgica amigdalina"),
    ("sustancia_gris_periacueductal", "tronco_encefalico", "Vía descendente SGP-bulbo"),
    ("cerebelo", "talamo", "Vía cerebelo-talámica"),
    ("cerebelo", "tronco_encefalico", "Pedúnculos cerebelosos"),
    ("corteza_motora", "corteza_somatosensorial", "Conexión sensoriomotora"),
    ("insula", "corteza_somatosensorial", "Conexión ínsulo-parietal"),
    ("insula", "corteza_orbitofrontal", "Conexión ínsulo-orbitofrontal"),
]

# Regiones bilaterales unidas entre hemisferios (cuerpo calloso / comisura anterior).
COMMISSURAL: List[str] = [
    "corteza_prefrontal_dorsolateral", "amigdala", "hipocampo", "corteza_motora",
    "corteza_somatosensorial", "corteza_visual", "talamo",
]

NEUROTRANSMITTERS: Dict[str, str] = {
    "Dopamina": "Recompensa, motivación, placer anticipatorio.",
    "Serotonina": "Estado de ánimo, saciedad, sueño, control de impulsos.",
    "Noradrenalina": "Alerta, vigilancia, atención focal.",
    "Adrenalina": "Respuesta periférica de lucha o huida.",
    "Cortisol": "Hormona del estrés (eje HPA); moviliza energía.",
    "GABA": "Principal inhibidor: calma, freno neuronal.",
    "Glutamato": "Principal excitador: plasticidad y activación.",
    "Oxitocina": "Vínculo, apego, confianza social.",
    "Endorfinas": "Analgesia endógena, bienestar.",
    "Acetilcolina": "Atención, memoria, tono parasimpático.",
}
NT_ICONS = {
    "Dopamina": "⚡", "Serotonina": "🌙", "Noradrenalina": "🎯", "Adrenalina": "🔥", "Cortisol": "⚠️",
    "GABA": "🛡️", "Glutamato": "💥", "Oxitocina": "💞", "Endorfinas": "✨", "Acetilcolina": "🧩",
}

SYSTEM_ICONS = [
    (("cardio", "corazon", "card", "circula", "vascular"), "❤️"),
    (("respir", "pulmon"), "🫁"),
    (("muscul", "motor", "locomot"), "💪"),
    (("digest", "gastro", "estomag", "intestin"), "🍽️"),
    (("endocr", "hormon"), "🧬"),
    (("piel", "termo", "sudor", "cutan", "dermat"), "💧"),
    (("ocul", "visual", "ojo", "pupil", "lagrim"), "👁️"),
    (("inmun",), "🛡️"),
    (("sueno", "circad"), "🌙"),
    (("nervio", "autonom", "neuro", "snc"), "⚡"),
]


# =============================================================================
# 3. UTILIDADES DE TEXTO Y COLOR
# =============================================================================
def norm_text(value: Any) -> str:
    """Minúsculas, sin acentos, separadores -> '_'."""
    s = unicodedata.normalize("NFKD", str(value or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def wrap_html(text: str, width: int = 48) -> str:
    return "<br>".join(textwrap.wrap(str(text or ""), width)) or "—"


def esc(text: Any) -> str:
    """Escapa texto generado por el LLM antes de inyectarlo en HTML."""
    return html.escape(str(text if text is not None else ""))


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rgba(hex_color: str, alpha: float) -> str:
    r, g, b = hex_to_rgb(hex_color)
    return f"rgba({r},{g},{b},{alpha:.3f})"


def normalize_color(value: Any, categoria: Optional[str] = None) -> str:
    """Convierte cualquier representación de color devuelta por el LLM a #RRGGBB.

    Prioridad: HEX válido > rgb(r,g,b) > nombre de color > categoría > magenta.
    """
    raw = str(value or "").strip()
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", raw)
    if m:
        return "#" + m.group(1).upper()
    m = re.fullmatch(r"#?([0-9a-fA-F]{3})", raw)
    if m:
        return "#" + "".join(c * 2 for c in m.group(1)).upper()
    m = re.match(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", raw, re.I)
    if m:
        r, g, b = (max(0, min(255, int(x))) for x in m.groups())
        return f"#{r:02X}{g:02X}{b:02X}"
    key = norm_text(raw)
    for name, hx in COLOR_NAME_MAP.items():
        if name in key.split("_"):
            return hx
    cat = category_from_text(categoria)
    if cat:
        return COLOR_PALETTE[cat]["hex"]
    return COLOR_PALETTE["emocion_intensa"]["hex"]


def category_from_text(text: Optional[str]) -> Optional[str]:
    key = norm_text(text)
    if not key:
        return None
    if key in COLOR_PALETTE:
        return key
    for cat, words in CATEGORY_KEYWORDS.items():
        if any(w in key for w in words):
            return cat
    return None


def nearest_category(hex_color: str) -> str:
    """Categoría cuyo color es el más cercano (distancia euclídea en RGB)."""
    r, g, b = hex_to_rgb(hex_color)
    best, best_d = "emocion_intensa", float("inf")
    for cat, info in COLOR_PALETTE.items():
        r2, g2, b2 = hex_to_rgb(info["hex"])
        d = (r - r2) ** 2 + (g - g2) ** 2 + (b - b2) ** 2
        if d < best_d:
            best, best_d = cat, d
    return best


def resolve_category(categoria: Optional[str], hex_color: str) -> str:
    """El color manda: si el HEX coincide con la paleta se usa esa categoría;
    si no, se usa el texto de categoría; si tampoco, el color más cercano."""
    for cat, info in COLOR_PALETTE.items():
        if info["hex"] == hex_color:
            return cat
    return category_from_text(categoria) or nearest_category(hex_color)


@lru_cache(maxsize=1)
def _region_lookup() -> Dict[str, str]:
    lookup: Dict[str, str] = {}
    for rid, reg in BRAIN_REGIONS.items():
        for alias in [rid, reg["nombre"], reg["abrev"], *reg["aliases"]]:
            lookup.setdefault(norm_text(alias), rid)
    return lookup


_LATERAL_TOKENS = {
    "izquierda", "izquierdo", "izq", "derecha", "derecho", "der", "bilateral", "left", "right",
    "l", "r", "lateral", "hemisferio", "hemisferica", "de", "del", "la", "el", "los", "las",
}


def resolve_region(*candidates: Optional[str]) -> Optional[str]:
    """Mapea un nombre libre ('Amígdala izquierda', 'PFC', 'Sistema de recompensa')
    a un ID del mapa cerebral. Devuelve None si no hay coincidencia."""
    lookup = _region_lookup()
    for cand in candidates:
        key = norm_text(cand)
        if not key:
            continue
        if key in lookup:
            return lookup[key]
        clean = "_".join(t for t in key.split("_") if t not in _LATERAL_TOKENS)
        if clean in lookup:
            return lookup[clean]
        # Coincidencia por subcadena: el alias más largo contenido en el texto.
        best, best_len = None, 0
        for alias, rid in lookup.items():
            if len(alias) >= 3 and (alias in clean) and len(alias) > best_len:
                best, best_len = rid, len(alias)
        if best:
            return best
    return None


def resolve_sides(region_id: str, *texts: Optional[str]) -> List[str]:
    if not BRAIN_REGIONS[region_id]["bilateral"]:
        return ["M"]
    blob = " ".join(norm_text(t) for t in texts if t)
    left = bool(re.search(r"izquierd|left|_izq\b|\bizq\b", blob))
    right = bool(re.search(r"derech|right|_der\b|\bder\b", blob))
    if left and not right:
        return ["L"]
    if right and not left:
        return ["R"]
    return ["L", "R"]


# =============================================================================
# 4. GEOMETRÍA 3D
# =============================================================================
SCALE = 0.1  # mm -> unidades de escena (1 unidad = 1 cm)
BRAIN_CENTER = np.array([0.0, -1.7, 1.2])
SCENE_RANGES = {"x": [-8.5, 8.5], "y": [-11.5, 8.5], "z": [-7.0, 8.5]}


@lru_cache(maxsize=1)
def build_nodes() -> Dict[str, Dict[str, Any]]:
    """Expande cada región en 1 nodo (línea media) o 2 nodos espejo (bilateral)."""
    nodes: Dict[str, Dict[str, Any]] = {}
    for rid, reg in BRAIN_REGIONS.items():
        x, y, z = reg["mni"]
        if reg["bilateral"]:
            for side, sign, tag in (("L", -1, "I"), ("R", 1, "D")):
                nodes[f"{rid}_{side}"] = {
                    "region": rid, "side": side, "label": f"{reg['abrev']}·{tag}",
                    "pos": np.array([sign * abs(x), y, z], dtype=float) * SCALE,
                }
        else:
            nodes[f"{rid}_M"] = {
                "region": rid, "side": "M", "label": reg["abrev"],
                "pos": np.array([x, y, z], dtype=float) * SCALE,
            }
    return nodes


def region_node_ids(region_id: str) -> List[str]:
    return [nid for nid, n in build_nodes().items() if n["region"] == region_id]


def bezier_curve(p0: np.ndarray, p1: np.ndarray, bend: float = 0.22, n: int = 18, up: bool = False) -> np.ndarray:
    """Curva de Bézier cuadrática B(t) = (1-t)²P0 + 2(1-t)t·C + t²P1.
    El punto de control C se desplaza hacia fuera del centro del cerebro para
    simular haces de fibras arqueados."""
    mid = (p0 + p1) / 2.0
    if up:
        d = np.array([0.0, 0.0, 1.0])
    else:
        d = mid - BRAIN_CENTER
        norm = np.linalg.norm(d)
        d = d / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    c = mid + bend * np.linalg.norm(p1 - p0) * d
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1


@lru_cache(maxsize=1)
def build_edges() -> Tuple[Dict[str, Any], ...]:
    nodes = build_nodes()
    edges: List[Dict[str, Any]] = []
    for a, b, nombre in CONNECTIONS:
        for ia in region_node_ids(a):
            for ib in region_node_ids(b):
                sa, sb = nodes[ia]["side"], nodes[ib]["side"]
                if sa != "M" and sb != "M" and sa != sb:
                    continue  # sólo conexiones ipsilaterales entre regiones bilaterales
                edges.append({
                    "a": ia, "b": ib, "nombre": nombre, "tipo": "ipsilateral",
                    "curve": bezier_curve(nodes[ia]["pos"], nodes[ib]["pos"]),
                })
    for rid in COMMISSURAL:
        ids = region_node_ids(rid)
        if len(ids) == 2:
            edges.append({
                "a": ids[0], "b": ids[1], "tipo": "comisural",
                "nombre": f"Conexión interhemisférica ({BRAIN_REGIONS[rid]['abrev']})",
                "curve": bezier_curve(nodes[ids[0]]["pos"], nodes[ids[1]]["pos"], bend=0.35, up=True),
            })
    return tuple(edges)


def _hemisphere(side: int, nu: int = 34, nv: int = 22):
    """Semi-elipsoide con ondulación tipo circunvoluciones y base aplanada."""
    cx, cy, cz = BRAIN_CENTER
    a, b, c = 6.6, 8.6, 6.4
    u = np.linspace(-np.pi / 2, np.pi / 2, nu) if side > 0 else np.linspace(np.pi / 2, 3 * np.pi / 2, nu)
    v = np.linspace(0.02, np.pi - 0.02, nv)
    U, V = np.meshgrid(u, v)
    ripple = 1.0 + 0.03 * np.sin(9 * U) * np.sin(11 * V)
    x = a * np.sin(V) * np.cos(U) * ripple
    y = b * np.sin(V) * np.sin(U) * ripple
    z = c * np.cos(V) * ripple
    z = np.where(z < 0, z * 0.62, z)  # aplanamiento de la base del cerebro
    x = x + side * 0.15  # fisura interhemisférica
    return x + cx, y + cy, z + cz


def _ellipsoid(center, axes, nu: int = 26, nv: int = 14):
    u = np.linspace(0, 2 * np.pi, nu)
    v = np.linspace(0.02, np.pi - 0.02, nv)
    U, V = np.meshgrid(u, v)
    ripple = 1.0 + 0.04 * np.sin(14 * V)  # láminas cerebelosas
    x = axes[0] * np.sin(V) * np.cos(U) * ripple
    y = axes[1] * np.sin(V) * np.sin(U) * ripple
    z = axes[2] * np.cos(V) * ripple
    return x + center[0], y + center[1], z + center[2]


def _tube(p0, p1, radius: float, nu: int = 20, nv: int = 8):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = p1 - p0
    w = axis / np.linalg.norm(axis)
    u1 = np.cross(w, np.array([1.0, 0.0, 0.0]))
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(w, u1)
    th = np.linspace(0, 2 * np.pi, nu)
    s = np.linspace(0, 1, nv)
    TH, S = np.meshgrid(th, s)
    rr = radius * (1 - 0.25 * S)
    pts = (p0[None, None, :] + S[..., None] * axis[None, None, :]
           + rr[..., None] * (np.cos(TH)[..., None] * u1 + np.sin(TH)[..., None] * u2))
    return pts[..., 0], pts[..., 1], pts[..., 2]


@lru_cache(maxsize=1)
def build_shell() -> Dict[str, Any]:
    """Malla holográfica (Mesh3d) + wireframe del cerebro, cerebelo y tronco."""
    parts = [
        _hemisphere(-1), _hemisphere(1),
        _ellipsoid((0.0, -6.2, -3.0), (4.6, 2.6, 1.9)),
        _tube((0.0, -1.4, -1.2), (0.0, -3.4, -6.2), 1.0),
    ]
    xs, ys, zs, I, J, K = [], [], [], [], [], []
    wx: List[Optional[float]] = []
    wy: List[Optional[float]] = []
    wz: List[Optional[float]] = []
    offset = 0
    for X, Y, Z in parts:
        nv, nu = X.shape
        xs.append(X.ravel()); ys.append(Y.ravel()); zs.append(Z.ravel())
        for r in range(nv - 1):
            for c in range(nu - 1):
                p = offset + r * nu + c
                I += [p, p + 1]
                J += [p + 1, p + nu + 1]
                K += [p + nu, p + nu]
        offset += nv * nu
        for r in range(0, nv, 2):
            wx += list(X[r, :]) + [None]; wy += list(Y[r, :]) + [None]; wz += list(Z[r, :]) + [None]
        for c in range(0, nu, 2):
            wx += list(X[:, c]) + [None]; wy += list(Y[:, c]) + [None]; wz += list(Z[:, c]) + [None]
    return {
        "x": np.concatenate(xs), "y": np.concatenate(ys), "z": np.concatenate(zs),
        "i": I, "j": J, "k": K, "wx": wx, "wy": wy, "wz": wz,
    }


# =============================================================================
# 5. MODELOS DE DATOS (validación del JSON de Gemini)
# =============================================================================
def _to_number(v: Any, default: float) -> float:
    if isinstance(v, bool) or v is None:
        return default
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(v))
    return float(m.group().replace(",", ".")) if m else default


def _percent(v: Any, default: float = 50.0) -> float:
    x = _to_number(v, default)
    if isinstance(v, float) and 0 < x <= 1:  # 0.85 -> 85 %
        x *= 100
    return max(0.0, min(100.0, x))


def _as_text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return str(v)


class RegionActiva(BaseModel):
    region: str
    nombre: Optional[str] = None
    intensidad: float = 50.0
    color: str = "#FF00E5"
    categoria: Optional[str] = None
    lateralidad: str = "bilateral"
    rol: str = ""

    @model_validator(mode="before")
    @classmethod
    def coerce_aliases(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"region": data}
        if isinstance(data, dict) and not data.get("region"):
            data = dict(data)
            data["region"] = data.get("id") or data.get("area") or data.get("nombre") or "desconocida"
        return data

    @field_validator("intensidad", mode="before")
    @classmethod
    def coerce_intensidad(cls, v: Any) -> float:
        return _percent(v)

    @field_validator("rol", "lateralidad", mode="before")
    @classmethod
    def coerce_text(cls, v: Any) -> str:
        return _as_text(v)


class Neurotransmisor(BaseModel):
    nombre: str
    nivel: float = 50.0
    tendencia: str = ""
    efecto: str = ""

    @field_validator("nivel", mode="before")
    @classmethod
    def coerce_nivel(cls, v: Any) -> float:
        return _percent(v)

    @field_validator("tendencia", "efecto", mode="before")
    @classmethod
    def coerce_text(cls, v: Any) -> str:
        return _as_text(v)

    @model_validator(mode="after")
    def infer_tendencia(self) -> "Neurotransmisor":
        if not self.tendencia:
            self.tendencia = "elevado" if self.nivel > 60 else "reducido" if self.nivel < 40 else "normal"
        return self


class ReaccionFisiologica(BaseModel):
    sintoma: str
    sistema: str = "General"
    intensidad: float = 50.0
    mecanismo: str = ""

    @model_validator(mode="before")
    @classmethod
    def coerce_str(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"sintoma": data}
        return data

    @field_validator("intensidad", mode="before")
    @classmethod
    def coerce_intensidad(cls, v: Any) -> float:
        return _percent(v)

    @field_validator("sistema", "mecanismo", mode="before")
    @classmethod
    def coerce_text(cls, v: Any) -> str:
        return _as_text(v)


class Diagnostico(BaseModel):
    titulo: str = "Evaluación preliminar"
    resumen: str = ""
    severidad: str = "moderado"
    valencia: Optional[float] = None    # -100 (muy negativa) .. +100 (muy positiva)
    activacion: Optional[float] = None  # 0 .. 100 (arousal)

    @model_validator(mode="before")
    @classmethod
    def coerce_str(cls, data: Any) -> Any:
        if isinstance(data, str):
            return {"resumen": data}
        return data

    @field_validator("titulo", "resumen", mode="before")
    @classmethod
    def coerce_text(cls, v: Any) -> str:
        return _as_text(v)

    @field_validator("severidad", mode="before")
    @classmethod
    def coerce_severidad(cls, v: Any) -> str:
        k = norm_text(v)
        if any(w in k for w in ("sever", "grave", "alto", "high", "critic")):
            return "severo"
        if any(w in k for w in ("leve", "bajo", "low", "mild", "minim")):
            return "leve"
        return "moderado"

    @field_validator("valencia", mode="before")
    @classmethod
    def coerce_valencia(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        x = _to_number(v, 0.0)
        if isinstance(v, float) and -1 <= x <= 1:
            x *= 100
        return max(-100.0, min(100.0, x))

    @field_validator("activacion", mode="before")
    @classmethod
    def coerce_activacion(cls, v: Any) -> Optional[float]:
        return None if v is None else _percent(v)


class AnalisisNeuronal(BaseModel):
    regiones_activas: List[RegionActiva]
    neurotransmisores: List[Neurotransmisor] = []
    reacciones_fisiologicas: List[ReaccionFisiologica] = []
    diagnostico_preliminar: Diagnostico = Diagnostico()
    explicacion_clinica: str = ""

    @field_validator("neurotransmisores", mode="before")
    @classmethod
    def coerce_nt_dict(cls, v: Any) -> Any:
        # Acepta {"Dopamina": 30, ...} además de la lista de objetos.
        if isinstance(v, dict):
            return [
                {"nombre": k, **val} if isinstance(val, dict) else {"nombre": k, "nivel": val}
                for k, val in v.items()
            ]
        return v

    @field_validator("explicacion_clinica", mode="before")
    @classmethod
    def coerce_text(cls, v: Any) -> str:
        return _as_text(v)


# =============================================================================
# 6. PARSEO DEL JSON
# =============================================================================
def extract_json_block(text: str) -> str:
    t = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S | re.I)
    if fence:
        t = fence.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No se encontró un objeto JSON en la respuesta del modelo.")
    return t[start:end + 1]


def parse_llm_json(text: str) -> Dict[str, Any]:
    block = extract_json_block(text)
    try:
        return json.loads(block)
    except json.JSONDecodeError:
        repaired = block.replace("“", '"').replace("”", '"').replace("’", "'")
        repaired = re.sub(r",\s*([}\]])", r"\1", repaired)  # comas finales
        return json.loads(repaired)


def postprocess(analysis: AnalisisNeuronal) -> Dict[str, Any]:
    """Valida contra el mapa cerebral y resuelve colores/categorías/lateralidad."""
    data = analysis.model_dump()
    regiones, no_mapeadas = [], []
    for reg in data["regiones_activas"]:
        rid = resolve_region(reg["region"], reg.get("nombre"))
        reg["color"] = normalize_color(reg.get("color"), reg.get("categoria"))
        reg["categoria_key"] = resolve_category(reg.get("categoria"), reg["color"])
        if rid is None:
            reg["region_id"], reg["lados"] = None, []
            no_mapeadas.append(reg.get("nombre") or reg["region"])
        else:
            reg["region_id"] = rid
            reg["nombre"] = reg.get("nombre") or BRAIN_REGIONS[rid]["nombre"]
            reg["lados"] = resolve_sides(rid, reg.get("lateralidad"), reg["region"], reg.get("nombre"))
        regiones.append(reg)
    regiones.sort(key=lambda r: r["intensidad"], reverse=True)
    data["regiones_activas"] = regiones
    data["regiones_no_mapeadas"] = no_mapeadas
    data["neurotransmisores"].sort(key=lambda n: abs(n["nivel"] - 50), reverse=True)
    data["reacciones_fisiologicas"].sort(key=lambda r: r["intensidad"], reverse=True)
    return data


def validate_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    return postprocess(AnalisisNeuronal.model_validate(payload))


# =============================================================================
# 7. MOTOR DE RAZONAMIENTO (LangChain + Gemini)
# =============================================================================
JSON_EXAMPLE = {
    "regiones_activas": [
        {"region": "amigdala", "nombre": "Amígdala", "intensidad": 85, "color": "#FF1744",
         "categoria": "estres", "lateralidad": "bilateral",
         "rol": "Detecta la pérdida como amenaza al vínculo y dispara la respuesta de estrés."}
    ],
    "neurotransmisores": [
        {"nombre": "Cortisol", "nivel": 80, "tendencia": "elevado",
         "efecto": "Activación sostenida del eje HPA."}
    ],
    "reacciones_fisiologicas": [
        {"sintoma": "Taquicardia", "sistema": "Cardiovascular", "intensidad": 60,
         "mecanismo": "Descarga simpática y adrenalina."}
    ],
    "diagnostico_preliminar": {
        "titulo": "Reacción aguda de estrés", "resumen": "Evaluación clínica breve...",
        "severidad": "moderado", "valencia": -70, "activacion": 75
    },
    "explicacion_clinica": "Razonamiento neurológico paso a paso...",
}


def build_system_prompt() -> str:
    regiones = "\n".join(
        f'- "{rid}": {r["nombre"]} — {r["funcion"]}' for rid, r in BRAIN_REGIONS.items()
    )
    colores = "\n".join(
        f'- categoria "{k}" → color "{v["hex"]}" ({v["nombre"]}): {v["significado"]}'
        for k, v in COLOR_PALETTE.items()
    )
    nts = "\n".join(f"- {k}: {v}" for k, v in NEUROTRANSMITTERS.items())
    return f"""Eres NEURO-SIM, un motor experto en neurociencia afectiva, neuroendocrinología y \
psicología clínica. Recibes un caso clínico o una situación emocional en lenguaje natural y \
simulas la actividad cerebral más probable según la evidencia científica actual.

REGIONES PERMITIDAS (el campo "region" debe ser EXACTAMENTE uno de estos IDs):
{regiones}

DICCIONARIO DE COLORES NEUROLÓGICOS (asigna a cada región el color de la categoría que mejor \
describa SU ROL en este caso concreto; usa el HEX exacto):
{colores}

NEUROTRANSMISORES / NEUROMODULADORES A ESTIMAR (incluye TODOS; nivel 0-100 donde 50 = línea \
base fisiológica, >60 elevado, <40 reducido):
{nts}

FORMATO DE SALIDA: responde ÚNICAMENTE con un objeto JSON válido (sin markdown, sin ```, sin \
texto antes ni después) con esta estructura exacta:
{json.dumps(JSON_EXAMPLE, ensure_ascii=False, indent=2)}

REGLAS:
1. "regiones_activas": entre 4 y 10 regiones relevantes; "intensidad" entero 0-100.
2. "lateralidad": "bilateral", "izquierda" o "derecha" (usa lateralidad sólo si hay evidencia).
3. "categoria" debe ser una de: {", ".join(COLOR_PALETTE)}; "color" su HEX correspondiente.
4. "reacciones_fisiologicas": 4 a 8 síntomas corporales con su sistema (Cardiovascular, \
Respiratorio, Muscular, Digestivo, Endocrino, Piel/Termorregulación, Ocular, Sueño, Nervioso \
autónomo) y el mecanismo (simpático, vagal, eje HPA...).
5. "diagnostico_preliminar": lenguaje clínico prudente; puedes citar categorías DSM-5-TR / CIE-11 \
sólo como hipótesis orientativa, nunca como diagnóstico definitivo. "severidad": "leve", \
"moderado" o "severo". "valencia": -100 a 100. "activacion": 0 a 100.
6. Si el caso sugiere riesgo para la vida (ideación suicida, autolesión, violencia), usa \
severidad "severo" y recomienda en el resumen buscar ayuda profesional inmediata.
7. "explicacion_clinica": 1-3 párrafos que conecten regiones, vías y neurotransmisores.
8. Si el texto no describe un estado humano, devuelve igualmente el JSON con un estado basal.
9. Todo el contenido textual en español."""


HUMAN_TEMPLATE = "CASO CLÍNICO A ANALIZAR:\n{caso}\n\n{extra}"


def _message_text(content: Any) -> str:
    """Extrae texto de AIMessage.content (str o lista de partes)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                out.append(str(part.get("text", "")))
        return "".join(out)
    return str(content)


def build_llm(api_key: str, model: str, temperature: float):
    kwargs = dict(model=model, google_api_key=api_key, temperature=temperature, max_retries=2)
    try:  # Modo JSON nativo de Gemini (si la versión de la librería lo soporta).
        return ChatGoogleGenerativeAI(**kwargs, response_mime_type="application/json")
    except Exception:
        return ChatGoogleGenerativeAI(**kwargs)


def run_analysis(caso: str, api_key: str, model: str, temperature: float) -> Tuple[Dict[str, Any], str]:
    """Cadena LCEL: ChatPromptTemplate | ChatGoogleGenerativeAI -> parseo + validación.
    Reintenta una vez si el JSON es inválido, informando al modelo del error."""
    prompt = ChatPromptTemplate.from_messages([("system", "{system_prompt}"), ("human", HUMAN_TEMPLATE)])
    chain = prompt | build_llm(api_key, model, temperature)
    extra, last_err, raw = "", None, ""
    for _ in range(2):
        msg = chain.invoke({"system_prompt": build_system_prompt(), "caso": caso, "extra": extra})
        raw = _message_text(msg.content)
        try:
            return validate_payload(parse_llm_json(raw)), raw
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            last_err = exc
            extra = (f"IMPORTANTE: tu respuesta anterior no era un JSON válido ({str(exc)[:300]}). "
                     "Devuelve SOLO el objeto JSON con la estructura indicada.")
    raise RuntimeError(f"El modelo no devolvió un JSON válido tras 2 intentos: {last_err}\n\nRespuesta:\n{raw[:1500]}")


# =============================================================================
# 8. CASOS DEMO (sin API key)
# =============================================================================
DEMO_CASES: List[Dict[str, Any]] = [
    {
        "caso": "El paciente cortó con su novia hace dos días, llora mucho, no puede dormir y ha perdido el apetito.",
        "payload": {
            "regiones_activas": [
                {"region": "corteza_cingulada_anterior", "intensidad": 88, "color": "#FF9100", "categoria": "dolor",
                 "rol": "Procesa el rechazo como dolor social, compartiendo sustrato con el dolor físico."},
                {"region": "amigdala", "intensidad": 78, "color": "#FF00E5", "categoria": "emocion_intensa",
                 "rol": "Amplifica la saliencia emocional de la pérdida del vínculo."},
                {"region": "insula", "intensidad": 72, "color": "#FF9100", "categoria": "dolor",
                 "rol": "Traduce la angustia en sensaciones corporales (opresión en el pecho, nudo en la garganta)."},
                {"region": "hipocampo", "intensidad": 70, "color": "#00E676", "categoria": "memoria",
                 "rol": "Reactiva recuerdos autobiográficos de la relación."},
                {"region": "hipotalamo", "intensidad": 66, "color": "#FF1744", "categoria": "estres",
                 "rol": "Activa el eje HPA y altera sueño y apetito."},
                {"region": "nucleo_accumbens", "intensidad": 58, "color": "#FFD600", "categoria": "recompensa",
                 "rol": "Craving por la expareja: el sistema de recompensa busca la fuente de apego perdida."},
                {"region": "corteza_cingulada_posterior", "intensidad": 60, "color": "#7C4DFF", "categoria": "inhibicion",
                 "rol": "Red por defecto hiperactiva: rumiación autorreferencial."},
                {"region": "corteza_prefrontal_dorsolateral", "intensidad": 32, "color": "#2979FF", "categoria": "calma",
                 "rol": "Control cognitivo reducido; dificultad para regular la tristeza."},
            ],
            "neurotransmisores": [
                {"nombre": "Cortisol", "nivel": 78, "efecto": "Estrés sostenido por la ruptura."},
                {"nombre": "Serotonina", "nivel": 30, "efecto": "Ánimo bajo, alteración del sueño."},
                {"nombre": "Oxitocina", "nivel": 25, "efecto": "Pérdida abrupta de la fuente de apego."},
                {"nombre": "Dopamina", "nivel": 36, "efecto": "Anhedonia con picos de craving."},
                {"nombre": "Noradrenalina", "nivel": 62, "efecto": "Hiperalerta e insomnio."},
                {"nombre": "Endorfinas", "nivel": 32, "efecto": "Menor analgesia endógena ante el dolor social."},
                {"nombre": "GABA", "nivel": 40, "efecto": "Freno inhibitorio disminuido."},
                {"nombre": "Glutamato", "nivel": 60, "efecto": "Excitación límbica."},
                {"nombre": "Adrenalina", "nivel": 55, "efecto": "Activación periférica moderada."},
                {"nombre": "Acetilcolina", "nivel": 50, "efecto": "Sin cambios relevantes."},
            ],
            "reacciones_fisiologicas": [
                {"sintoma": "Llanto frecuente", "sistema": "Ocular", "intensidad": 85, "mecanismo": "Activación parasimpática de glándulas lagrimales tras picos emocionales."},
                {"sintoma": "Insomnio", "sistema": "Sueño", "intensidad": 75, "mecanismo": "Cortisol y noradrenalina elevados en la noche."},
                {"sintoma": "Pérdida de apetito", "sistema": "Digestivo", "intensidad": 70, "mecanismo": "CRH hipotalámica suprime el apetito."},
                {"sintoma": "Opresión torácica", "sistema": "Cardiovascular", "intensidad": 60, "mecanismo": "Representación insular de la angustia + tono simpático."},
                {"sintoma": "Nudo en la garganta", "sistema": "Muscular", "intensidad": 55, "mecanismo": "Tensión de la musculatura laríngea por activación vagal/simpática."},
                {"sintoma": "Fatiga", "sistema": "Muscular", "intensidad": 50, "mecanismo": "Deuda de sueño y desregulación del eje HPA."},
            ],
            "diagnostico_preliminar": {
                "titulo": "Duelo afectivo agudo (estrés psicosocial)",
                "resumen": "Reacción emocional esperable ante una ruptura sentimental, con tristeza intensa, alteración del sueño y del apetito. Compatible con una reacción adaptativa; vigilar si los síntomas persisten más de 2-4 semanas o interfieren de forma marcada en la funcionalidad.",
                "severidad": "moderado", "valencia": -75, "activacion": 66,
            },
            "explicacion_clinica": "La ruptura activa la corteza cingulada anterior y la ínsula, el mismo circuito que procesa el dolor físico (dolor social). La amígdala amplifica la saliencia de la pérdida y el hipocampo reactiva recuerdos de la relación, alimentando la rumiación sostenida por la red por defecto (CCP).\n\nParadójicamente, el núcleo accumbens mantiene actividad dopaminérgica de 'búsqueda' (craving), similar a la abstinencia. El hipotálamo eleva el cortisol vía eje HPA, alterando sueño y apetito, mientras la CPF dorsolateral pierde capacidad de regulación top-down.",
        },
    },
    {
        "caso": "Estudiante a minutos de su examen final: el corazón se le acelera, le sudan las manos, siente falta de aire y que se va a desmayar.",
        "payload": {
            "regiones_activas": [
                {"region": "amigdala", "intensidad": 93, "color": "#FF1744", "categoria": "estres", "rol": "Interpreta el examen como amenaza y dispara la alarma."},
                {"region": "locus_coeruleus", "intensidad": 88, "color": "#FF1744", "categoria": "estres", "rol": "Descarga masiva de noradrenalina."},
                {"region": "hipotalamo", "intensidad": 85, "color": "#FF1744", "categoria": "estres", "rol": "Activa simpático y eje HPA."},
                {"region": "tronco_encefalico", "intensidad": 74, "color": "#FF1744", "categoria": "estres", "rol": "Acelera frecuencia cardíaca y respiratoria."},
                {"region": "insula", "intensidad": 76, "color": "#FF9100", "categoria": "dolor", "rol": "Hiperconciencia de las sensaciones corporales (palpitaciones, disnea)."},
                {"region": "sustancia_gris_periacueductal", "intensidad": 64, "color": "#FF1744", "categoria": "estres", "rol": "Prepara respuestas defensivas de huida/congelamiento."},
                {"region": "talamo", "intensidad": 60, "color": "#00E5FF", "categoria": "sensorial", "rol": "Hipervigilancia sensorial."},
                {"region": "hipocampo", "intensidad": 42, "color": "#7C4DFF", "categoria": "inhibicion", "rol": "Recuperación de memoria interferida por el cortisol ('quedarse en blanco')."},
                {"region": "corteza_prefrontal_dorsolateral", "intensidad": 38, "color": "#2979FF", "categoria": "calma", "rol": "Control ejecutivo secuestrado por la respuesta límbica."},
            ],
            "neurotransmisores": [
                {"nombre": "Adrenalina", "nivel": 90}, {"nombre": "Noradrenalina", "nivel": 88},
                {"nombre": "Cortisol", "nivel": 84}, {"nombre": "GABA", "nivel": 28},
                {"nombre": "Glutamato", "nivel": 75}, {"nombre": "Serotonina", "nivel": 40},
                {"nombre": "Dopamina", "nivel": 46}, {"nombre": "Acetilcolina", "nivel": 55},
                {"nombre": "Oxitocina", "nivel": 38}, {"nombre": "Endorfinas", "nivel": 42},
            ],
            "reacciones_fisiologicas": [
                {"sintoma": "Taquicardia", "sistema": "Cardiovascular", "intensidad": 90, "mecanismo": "Adrenalina sobre receptores β1 cardíacos."},
                {"sintoma": "Hiperventilación / disnea", "sistema": "Respiratorio", "intensidad": 80, "mecanismo": "Activación del centro respiratorio bulbar; hipocapnia."},
                {"sintoma": "Sudoración palmar", "sistema": "Piel/Termorregulación", "intensidad": 78, "mecanismo": "Fibras simpáticas colinérgicas en glándulas ecrinas."},
                {"sintoma": "Mareo / sensación de desmayo", "sistema": "Nervioso autónomo", "intensidad": 65, "mecanismo": "Vasoconstricción cerebral por hipocapnia."},
                {"sintoma": "Temblor y tensión muscular", "sistema": "Muscular", "intensidad": 60, "mecanismo": "Noradrenalina y aumento del tono motor."},
                {"sintoma": "Midriasis", "sistema": "Ocular", "intensidad": 50, "mecanismo": "Activación simpática del dilatador pupilar."},
            ],
            "diagnostico_preliminar": {
                "titulo": "Crisis de ansiedad situacional (respuesta de lucha-huida)",
                "resumen": "Episodio agudo de ansiedad de evaluación con síntomas autonómicos intensos, compatible con un ataque de pánico situacional. Suele remitir en 10-20 minutos; la respiración diafragmática lenta ayuda a revertir la hipocapnia.",
                "severidad": "moderado", "valencia": -80, "activacion": 92,
            },
            "explicacion_clinica": "La amígdala detecta el examen como amenaza y, junto con el locus coeruleus, desencadena una cascada noradrenérgica. El hipotálamo activa la médula suprarrenal (adrenalina) y el eje HPA (cortisol), mientras el tronco encefálico acelera corazón y respiración.\n\nLa ínsula amplifica la percepción interoceptiva, generando un bucle de retroalimentación ('me voy a desmayar'). La CPF dorsolateral y el hipocampo quedan inhibidos por el exceso de catecolaminas y cortisol, explicando el 'bloqueo mental'.",
        },
    },
    {
        "caso": "Una persona acaba de enterarse de que ganó la lotería: grita, ríe y no puede quedarse quieta.",
        "payload": {
            "regiones_activas": [
                {"region": "nucleo_accumbens", "intensidad": 96, "color": "#FFD600", "categoria": "recompensa", "rol": "Pico máximo de recompensa inesperada."},
                {"region": "area_tegmental_ventral", "intensidad": 92, "color": "#FFD600", "categoria": "recompensa", "rol": "Error de predicción positivo: ráfaga dopaminérgica."},
                {"region": "corteza_orbitofrontal", "intensidad": 80, "color": "#FFD600", "categoria": "recompensa", "rol": "Codifica el enorme valor subjetivo del premio."},
                {"region": "amigdala", "intensidad": 66, "color": "#FF00E5", "categoria": "emocion_intensa", "rol": "Saliencia emocional intensa de valencia positiva."},
                {"region": "corteza_prefrontal_ventromedial", "intensidad": 70, "color": "#FFD600", "categoria": "recompensa", "rol": "Proyección de planes y valor futuro."},
                {"region": "hipocampo", "intensidad": 62, "color": "#00E676", "categoria": "memoria", "rol": "Consolida un recuerdo 'flash' de alta carga emocional."},
                {"region": "corteza_motora", "intensidad": 58, "color": "#00E5FF", "categoria": "sensorial", "rol": "Inquietud motora, gestos y saltos."},
                {"region": "corteza_prefrontal_dorsolateral", "intensidad": 35, "color": "#2979FF", "categoria": "calma", "rol": "Juicio racional temporalmente atenuado por la euforia."},
            ],
            "neurotransmisores": [
                {"nombre": "Dopamina", "nivel": 96}, {"nombre": "Endorfinas", "nivel": 80},
                {"nombre": "Noradrenalina", "nivel": 74}, {"nombre": "Adrenalina", "nivel": 70},
                {"nombre": "Serotonina", "nivel": 68}, {"nombre": "Oxitocina", "nivel": 62},
                {"nombre": "Glutamato", "nivel": 70}, {"nombre": "Cortisol", "nivel": 55},
                {"nombre": "GABA", "nivel": 42}, {"nombre": "Acetilcolina", "nivel": 60},
            ],
            "reacciones_fisiologicas": [
                {"sintoma": "Taquicardia", "sistema": "Cardiovascular", "intensidad": 70, "mecanismo": "Activación simpática por excitación positiva."},
                {"sintoma": "Risa y vocalizaciones", "sistema": "Respiratorio", "intensidad": 80, "mecanismo": "Patrones motores emocionales del tronco encefálico."},
                {"sintoma": "Inquietud motora", "sistema": "Muscular", "intensidad": 65, "mecanismo": "Dopamina estriatal facilita la acción."},
                {"sintoma": "Piloerección / escalofríos", "sistema": "Piel/Termorregulación", "intensidad": 55, "mecanismo": "Descarga simpática en músculos erectores del pelo."},
                {"sintoma": "Pupilas dilatadas", "sistema": "Ocular", "intensidad": 50, "mecanismo": "Noradrenalina sobre el dilatador del iris."},
            ],
            "diagnostico_preliminar": {
                "titulo": "Euforia aguda por recompensa inesperada",
                "resumen": "Estado de alta activación con valencia muy positiva, fisiológicamente normal y transitorio. No sugiere patología; conviene posponer decisiones importantes hasta que el estado se estabilice.",
                "severidad": "leve", "valencia": 92, "activacion": 88,
            },
            "explicacion_clinica": "Una recompensa enorme e inesperada genera un error de predicción positivo masivo en el área tegmental ventral, que inunda de dopamina el núcleo accumbens y la corteza orbitofrontal (vía mesolímbica-mesocortical). Las endorfinas potencian el placer y la amígdala etiqueta el evento como altamente saliente, facilitando su consolidación hipocampal.\n\nLa activación simpática explica la taquicardia y la piloerección, mientras la CPF dorsolateral reduce temporalmente su control, por lo que se tiende a la impulsividad.",
        },
    },
]

EXAMPLE_PROMPTS = [
    "— Selecciona un ejemplo —",
    "El paciente cortó con su novia y llora mucho.",
    "Mujer de 35 años que acaba de ser despedida, siente rabia, aprieta los puños y tiene la cara roja.",
    "Un soldado que regresó de combate escucha fuegos artificiales y se tira al suelo temblando.",
    "Madre que sostiene por primera vez a su bebé recién nacido.",
    "Estudiante meditando en silencio total durante 30 minutos.",
    "Persona que lleva tres meses sin ganas de salir de la cama ni disfrutar nada.",
]


# =============================================================================
# 9. FIGURA 3D (Plotly)
# =============================================================================
AXIS_OFF = dict(visible=False, showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title="")


def compute_node_states(result: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    states: Dict[str, Dict[str, Any]] = {}
    if not result:
        return states
    nodes = build_nodes()
    for reg in result.get("regiones_activas", []):
        rid = reg.get("region_id")
        if not rid:
            continue
        for side in reg.get("lados", []):
            nid = f"{rid}_{side}"
            if nid in nodes and (nid not in states or reg["intensidad"] > states[nid]["intensidad"]):
                states[nid] = reg
    return states


def _particles_at(paths, phase: float):
    xs, ys, zs, cs, ss = [], [], [], [], []
    for curve, color, act in paths:
        n = len(curve)
        k = 1 + int(round(act * 3))
        for i in range(k):
            t = (phase + i / k) % 1.0
            f = t * (n - 1)
            i0 = int(np.floor(f)); i1 = min(i0 + 1, n - 1); w = f - i0
            p = curve[i0] * (1 - w) + curve[i1] * w
            xs.append(p[0]); ys.append(p[1]); zs.append(p[2])
            cs.append(color); ss.append(3 + 4 * act)
    return xs, ys, zs, cs, ss


def _lines_xyz(curves) -> Tuple[List, List, List]:
    xs, ys, zs = [], [], []
    for c in curves:
        xs += list(c[:, 0]) + [None]; ys += list(c[:, 1]) + [None]; zs += list(c[:, 2]) + [None]
    return xs, ys, zs


def build_brain_figure(result: Optional[Dict[str, Any]], show_labels: bool = True,
                       animate: bool = True, height: int = 680) -> go.Figure:
    nodes = build_nodes()
    states = compute_node_states(result)
    shell = build_shell()
    fig = go.Figure()

    # --- Carcasa holográfica ------------------------------------------------
    fig.add_trace(go.Mesh3d(
        x=shell["x"], y=shell["y"], z=shell["z"], i=shell["i"], j=shell["j"], k=shell["k"],
        color=SHELL_COLOR, opacity=0.055, hoverinfo="skip", showscale=False, flatshading=False,
        lighting=dict(ambient=0.55, diffuse=0.5, specular=0.9, roughness=0.25, fresnel=3.0),
        lightposition=dict(x=100, y=200, z=150), name="corteza",
    ))
    fig.add_trace(go.Scatter3d(
        x=shell["wx"], y=shell["wy"], z=shell["wz"], mode="lines",
        line=dict(color=SHELL_COLOR, width=1), opacity=0.10, hoverinfo="skip", name="wireframe",
    ))

    # --- Sinapsis (aristas) -------------------------------------------------
    inactive_curves, semi_by_color, particle_paths = [], {}, []
    for e in build_edges():
        sa, sb = states.get(e["a"]), states.get(e["b"])
        if sa and sb:
            act = min(sa["intensidad"], sb["intensidad"]) / 100.0
            dom, curve = (sa, e["curve"]) if sa["intensidad"] >= sb["intensidad"] else (sb, e["curve"][::-1])
            color = dom["color"]
            xs, ys, zs = _lines_xyz([curve])
            fig.add_trace(go.Scatter3d(  # halo
                x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=6 + 10 * act),
                opacity=0.13, hoverinfo="skip", showlegend=False,
            ))
            label = f"<b>{esc(e['nombre'])}</b><br>Sinapsis activa: {act * 100:.0f}%"
            fig.add_trace(go.Scatter3d(  # núcleo
                x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=1.5 + 3.5 * act),
                opacity=min(1.0, 0.55 + 0.45 * act), hoverinfo="text", text=[label] * len(xs),
                showlegend=False,
            ))
            particle_paths.append((curve, color, act))
        elif sa or sb:
            semi_by_color.setdefault((sa or sb)["color"], []).append(e["curve"])
        else:
            inactive_curves.append(e["curve"])

    if inactive_curves:
        xs, ys, zs = _lines_xyz(inactive_curves)
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines", line=dict(color="#4FC3F7", width=1.4),
            opacity=0.16 if states else 0.32, hoverinfo="skip", showlegend=False,
        ))
    for color, curves in semi_by_color.items():
        xs, ys, zs = _lines_xyz(curves)
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=1.6),
            opacity=0.30, hoverinfo="skip", showlegend=False,
        ))

    # --- Nodos inactivos ----------------------------------------------------
    inactive = [nid for nid in nodes if nid not in states]
    if inactive:
        pos = np.array([nodes[n]["pos"] for n in inactive])
        hover = []
        for n in inactive:
            reg = BRAIN_REGIONS[nodes[n]["region"]]
            hover.append(f"<b>{reg['nombre']}</b> [{nodes[n]['label']}]<br>Actividad basal"
                         f"<br><i>{wrap_html(reg['funcion'])}</i>")
        fig.add_trace(go.Scatter3d(
            x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers",
            marker=dict(size=6, color=INACTIVE_NODE_COLOR, opacity=0.85,
                        line=dict(color="#7FDBFF", width=0.5)),
            hoverinfo="text", text=hover, showlegend=False,
        ))
        if show_labels:
            fig.add_trace(go.Scatter3d(
                x=pos[:, 0], y=pos[:, 1], z=pos[:, 2] + 0.35, mode="text",
                text=[nodes[n]["label"] for n in inactive],
                textfont=dict(color="#5C7A8C", size=9, family="Share Tech Mono, monospace"),
                hoverinfo="skip", showlegend=False,
            ))

    # --- Nodos activos con resplandor (glow) --------------------------------
    active = list(states)
    if active:
        pos = np.array([nodes[n]["pos"] for n in active])
        colors = [states[n]["color"] for n in active]
        sizes = np.array([9 + 0.22 * states[n]["intensidad"] for n in active])
        for mult, op in ((3.4, 0.06), (2.3, 0.12), (1.55, 0.26)):
            fig.add_trace(go.Scatter3d(
                x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers",
                marker=dict(size=sizes * mult, color=colors, opacity=op, line=dict(width=0)),
                hoverinfo="skip", showlegend=False,
            ))
        hover = []
        for n in active:
            s = states[n]
            side = {"L": "Izquierda", "R": "Derecha", "M": "Línea media"}[nodes[n]["side"]]
            cat = COLOR_PALETTE[s["categoria_key"]]
            hover.append(
                f"<b>{esc(BRAIN_REGIONS[nodes[n]['region']]['nombre'])}</b> · {side}"
                f"<br>Intensidad: <b>{s['intensidad']:.0f}%</b>"
                f"<br>Color: {cat['nombre']} ({esc(s['color'])}) — {cat['significado'].split(',')[0]}"
                f"<br><i>{wrap_html(esc(s.get('rol', '')))}</i>"
            )
        fig.add_trace(go.Scatter3d(
            x=pos[:, 0], y=pos[:, 1], z=pos[:, 2], mode="markers",
            marker=dict(size=sizes, color=colors, opacity=1.0, line=dict(color="#FFFFFF", width=1.2)),
            hoverinfo="text", text=hover, showlegend=False,
        ))
        if show_labels:
            fig.add_trace(go.Scatter3d(
                x=pos[:, 0], y=pos[:, 1], z=pos[:, 2] + 0.55, mode="text",
                text=[f"{nodes[n]['label']} {states[n]['intensidad']:.0f}%" for n in active],
                textfont=dict(color="#E8F7FF", size=11, family="Share Tech Mono, monospace"),
                hoverinfo="skip", showlegend=False,
            ))

    # --- Impulsos sinápticos (partículas) + animación ----------------------
    frames = []
    if particle_paths:
        xs, ys, zs, cs, ss = _particles_at(particle_paths, 0.0)
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="markers", marker=dict(size=ss, color=cs, opacity=0.95),
            hoverinfo="skip", showlegend=False, name="impulsos",
        ))
        if animate:
            p_idx = len(fig.data) - 1
            n_frames, cycles = 48, 2
            for f in range(n_frames):
                xs, ys, zs, cs, ss = _particles_at(particle_paths, (f / n_frames * cycles) % 1.0)
                frames.append(go.Frame(
                    data=[go.Scatter3d(x=xs, y=ys, z=zs, mode="markers",
                                       marker=dict(size=ss, color=cs, opacity=0.95))],
                    traces=[p_idx], name=str(f),
                ))
            fig.frames = frames

    title = "ACTIVIDAD NEURONAL SIMULADA" if states else "ESTADO BASAL · RED EN REPOSO"
    fig.update_layout(
        height=height, paper_bgcolor=BG_COLOR, plot_bgcolor=BG_COLOR, showlegend=False,
        margin=dict(l=0, r=0, t=40, b=0), uirevision="neurosim",
        title=dict(text=title, x=0.02, y=0.98, font=dict(family="Orbitron, sans-serif", size=14, color="#00E5FF")),
        font=dict(family="Share Tech Mono, monospace", color="#B3E5FC"),
        hoverlabel=dict(bgcolor="#0B0F1F", bordercolor="#00E5FF",
                        font=dict(family="Share Tech Mono, monospace", color="#E0F7FF", size=12)),
        scene=dict(
            bgcolor=BG_COLOR,
            xaxis=dict(AXIS_OFF, range=SCENE_RANGES["x"]),
            yaxis=dict(AXIS_OFF, range=SCENE_RANGES["y"]),
            zaxis=dict(AXIS_OFF, range=SCENE_RANGES["z"]),
            aspectmode="manual",
            aspectratio=dict(x=0.85, y=1.0, z=0.775),
            camera=dict(eye=dict(x=1.45, y=0.9, z=0.55), up=dict(x=0, y=0, z=1)),
            dragmode="orbit",
        ),
    )
    if frames:
        fig.update_layout(updatemenus=[dict(
            type="buttons", direction="left", x=0.02, y=0.02, xanchor="left", yanchor="bottom",
            bgcolor="#0B0F1F", bordercolor="#00E5FF", font=dict(color="#00E5FF", family="Orbitron"),
            pad=dict(r=6, t=6),
            buttons=[
                dict(label="▶ SINAPSIS", method="animate",
                     args=[None, dict(frame=dict(duration=70, redraw=True), fromcurrent=True,
                                      transition=dict(duration=0), mode="immediate")]),
                dict(label="❚❚", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
            ],
        )])
    return fig


# =============================================================================
# 10. INTERFAZ (Streamlit)
# =============================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600;700&family=Share+Tech+Mono&display=swap');
.stApp { background: radial-gradient(ellipse at top, #0b1033 0%, #05060f 55%, #020208 100%); }
html, body, .stMarkdown, p, li, label { font-family: 'Rajdhani', sans-serif; }
h1, h2, h3, h4 { font-family: 'Orbitron', sans-serif !important; letter-spacing: 1.5px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #070a1c 0%, #04050d 100%);
  border-right: 1px solid rgba(0,229,255,.18); }
.neo-title { font-family: 'Orbitron', sans-serif; font-weight: 900; font-size: 2.35rem; letter-spacing: 4px;
  background: linear-gradient(90deg, #00E5FF 0%, #7C4DFF 50%, #FF00E5 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  filter: drop-shadow(0 0 14px rgba(0,229,255,.35)); margin-bottom: 0; }
.neo-sub { font-family: 'Share Tech Mono', monospace; color: #7FDBFF; letter-spacing: 2px; font-size: .9rem;
  margin-top: -4px; opacity: .85; }
.neo-section { font-family: 'Orbitron', sans-serif; color: #00E5FF; font-size: .95rem; letter-spacing: 3px;
  border-bottom: 1px solid rgba(0,229,255,.25); padding-bottom: 6px; margin: 18px 0 12px 0;
  text-shadow: 0 0 10px rgba(0,229,255,.5); }
.neo-card { background: linear-gradient(145deg, rgba(13,18,42,.92), rgba(7,9,24,.92));
  border: 1px solid rgba(0,229,255,.22); border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
  box-shadow: 0 0 24px rgba(0,229,255,.07), inset 0 0 20px rgba(255,0,229,.035); }
.diag-card { border: 1px solid var(--c); box-shadow: 0 0 28px var(--g), inset 0 0 26px var(--g); }
.diag-title { font-family: 'Orbitron', sans-serif; font-size: 1.25rem; color: #fff; margin: 4px 0 8px 0;
  text-shadow: 0 0 12px var(--c); }
.badge { display: inline-block; padding: 2px 10px; border-radius: 999px; font-family: 'Share Tech Mono', monospace;
  font-size: .78rem; letter-spacing: 1px; border: 1px solid var(--c); color: var(--c); background: var(--g); }
.legend-item { display: flex; align-items: center; gap: 10px; padding: 7px 10px; margin-bottom: 6px;
  border-radius: 10px; border: 1px solid rgba(255,255,255,.06); opacity: .5; transition: all .2s; }
.legend-item.on { opacity: 1; border-color: var(--c); background: var(--g); }
.legend-dot { flex: 0 0 14px; height: 14px; border-radius: 50%; background: var(--c);
  box-shadow: 0 0 8px var(--c), 0 0 18px var(--c); }
.legend-txt { font-size: .86rem; line-height: 1.15; color: #CFE8F5; }
.legend-txt b { font-family: 'Orbitron', sans-serif; font-size: .74rem; letter-spacing: 1px; color: var(--c); }
.legend-count { margin-left: auto; font-family: 'Share Tech Mono', monospace; color: var(--c); font-size: .8rem; }
.reg-row { margin-bottom: 9px; }
.reg-head { display: flex; justify-content: space-between; font-size: .9rem; color: #E0F2FF; }
.reg-head span:last-child { font-family: 'Share Tech Mono', monospace; color: var(--c); }
.reg-bar { height: 7px; border-radius: 6px; background: rgba(255,255,255,.06); overflow: hidden; }
.reg-bar > div { height: 100%; border-radius: 6px; background: linear-gradient(90deg, rgba(255,255,255,.15), var(--c));
  box-shadow: 0 0 10px var(--c); }
.symptom-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
.symptom-card { background: linear-gradient(160deg, rgba(20,10,35,.95), rgba(8,8,22,.95));
  border: 1px solid rgba(255,255,255,.07); border-left: 3px solid var(--c); border-radius: 12px; padding: 12px 14px;
  box-shadow: 0 0 16px var(--g); }
.symptom-card .ico { font-size: 1.5rem; }
.symptom-card .name { font-family: 'Orbitron', sans-serif; font-size: .85rem; color: #fff; margin: 4px 0 2px 0; }
.symptom-card .sys { font-family: 'Share Tech Mono', monospace; font-size: .74rem; color: var(--c); letter-spacing: 1px; }
.symptom-card .mech { font-size: .84rem; color: #B9CCE0; margin-top: 6px; line-height: 1.2; }
.nt-head { display: flex; justify-content: space-between; align-items: baseline; margin-top: 8px; }
.nt-name { font-family: 'Orbitron', sans-serif; font-size: .8rem; color: #E8F7FF; letter-spacing: 1px; }
.nt-val { font-family: 'Share Tech Mono', monospace; font-size: .85rem; color: var(--c); }
.nt-eff { font-size: .8rem; color: #8FA9BF; margin: -6px 0 4px 0; }
div[data-testid="stMetric"] { background: linear-gradient(145deg, rgba(13,18,42,.92), rgba(7,9,24,.92));
  border: 1px solid rgba(0,229,255,.22); border-radius: 12px; padding: 12px 14px;
  box-shadow: 0 0 18px rgba(0,229,255,.08); }
div[data-testid="stMetricValue"] { font-family: 'Orbitron', sans-serif; color: #00E5FF;
  text-shadow: 0 0 10px rgba(0,229,255,.45); font-size: 1.35rem; }
div[data-testid="stMetricLabel"] p { font-family: 'Share Tech Mono', monospace; letter-spacing: 1px; color: #7FDBFF; }
.stProgress > div > div > div > div { background: linear-gradient(90deg, #2979FF, #00E5FF, #FF00E5) !important;
  box-shadow: 0 0 10px rgba(0,229,255,.6); }
.stButton > button { font-family: 'Rajdhani', sans-serif; font-weight: 600; letter-spacing: .5px;
  border: 1px solid rgba(0,229,255,.35); }
.stButton > button:hover { border-color: #FF00E5; color: #FF00E5; box-shadow: 0 0 12px rgba(255,0,229,.35); }
.disclaimer { font-family: 'Share Tech Mono', monospace; font-size: .78rem; color: #6C8396; text-align: center;
  margin-top: 26px; opacity: .8; }
.phase-pill {
  display: inline-block; padding: 5px 12px; border-radius: 999px;
  font-family: 'Share Tech Mono', monospace; font-size: 0.78rem; letter-spacing: 1px;
  margin-right: 6px; margin-bottom: 6px; border: 1px solid rgba(0, 229, 255, 0.25);
  color: #7FDBFF; background: rgba(0, 229, 255, 0.05);
}
.phase-pill.active {
  border-color: #00E5FF; background: rgba(0, 229, 255, 0.22); color: #FFFFFF;
  box-shadow: 0 0 12px rgba(0, 229, 255, 0.45); font-weight: bold;
}
.clinical-card {
  background: linear-gradient(145deg, rgba(12, 18, 38, 0.95), rgba(7, 11, 24, 0.95));
  border: 1px solid rgba(13, 148, 136, 0.35); border-radius: 12px;
  padding: 16px 18px; margin-bottom: 14px; box-shadow: 0 0 18px rgba(0, 229, 255, 0.06);
}
.validation-seal-box {
  background: linear-gradient(135deg, rgba(22, 163, 74, 0.14) 0%, rgba(13, 148, 136, 0.14) 100%);
  border: 1.5px solid #16A34A; border-radius: 14px;
  padding: 16px 20px; margin: 14px 0; box-shadow: 0 0 20px rgba(22, 163, 74, 0.18);
}
</style>
"""


def _st_version() -> Tuple[int, int]:
    try:
        major, minor = st.__version__.split(".")[:2]
        return int(major), int(minor)
    except Exception:
        return (0, 0)


_NEW_WIDTH_API = _st_version() >= (1, 50)


def show_plotly(fig: go.Figure, key: str) -> None:
    config = {"displaylogo": False, "scrollZoom": True,
              "modeBarButtonsToRemove": ["toImage"] if False else []}
    if _NEW_WIDTH_API:
        st.plotly_chart(fig, width="stretch", config=config, key=key)
    else:
        st.plotly_chart(fig, use_container_width=True, config=config, key=key)


def full_width_button(container, label: str, key: str, **kw) -> bool:
    if _NEW_WIDTH_API:
        return container.button(label, key=key, width="stretch", **kw)
    return container.button(label, key=key, use_container_width=True, **kw)


def section(title: str) -> None:
    st.markdown(f'<div class="neo-section">{title}</div>', unsafe_allow_html=True)


def render_color_legend(result: Optional[Dict[str, Any]]) -> None:
    counts: Dict[str, int] = {}
    custom: Dict[str, str] = {}
    if result:
        for r in result["regiones_activas"]:
            counts[r["categoria_key"]] = counts.get(r["categoria_key"], 0) + 1
            if r["color"] != COLOR_PALETTE[r["categoria_key"]]["hex"]:
                custom[r["color"]] = r["categoria_key"]
    items = []
    for key, info in COLOR_PALETTE.items():
        n = counts.get(key, 0)
        on = "on" if (n or not result) else ""
        items.append(
            f'<div class="legend-item {on}" style="--c:{info["hex"]};--g:{rgba(info["hex"], .08)}">'
            f'<div class="legend-dot"></div><div class="legend-txt"><b>{info["nombre"].upper()}</b><br>'
            f'{info["significado"]}</div>'
            f'<div class="legend-count">{"×" + str(n) if n else ""}</div></div>'
        )
    for hx, key in custom.items():
        items.append(
            f'<div class="legend-item on" style="--c:{hx};--g:{rgba(hx, .08)}"><div class="legend-dot"></div>'
            f'<div class="legend-txt"><b>{hx} (PERSONALIZADO)</b><br>Más próximo a: '
            f'{COLOR_PALETTE[key]["nombre"]}</div></div>'
        )
    items.append(
        f'<div class="legend-item on" style="--c:{INACTIVE_NODE_COLOR};--g:rgba(58,95,122,.08)">'
        f'<div class="legend-dot"></div><div class="legend-txt"><b>GRIS AZULADO</b><br>'
        f'Región en actividad basal (no implicada)</div></div>'
    )
    st.markdown("".join(items), unsafe_allow_html=True)
    st.caption("Tamaño y brillo del nodo ∝ intensidad. Grosor de la sinapsis ∝ min(intensidad A, B).")


def render_region_bars(result: Dict[str, Any]) -> None:
    rows = []
    for r in result["regiones_activas"]:
        lado = {("L",): " · Izq", ("R",): " · Der"}.get(tuple(r.get("lados", [])), "")
        rows.append(
            f'<div class="reg-row" style="--c:{r["color"]}"><div class="reg-head">'
            f'<span>{esc(r.get("nombre") or r["region"])}{lado}</span><span>{r["intensidad"]:.0f}%</span></div>'
            f'<div class="reg-bar"><div style="width:{r["intensidad"]:.0f}%"></div></div></div>'
        )
    st.markdown(f'<div class="neo-card">{"".join(rows)}</div>', unsafe_allow_html=True)


def _system_icon(sistema: str) -> str:
    k = norm_text(sistema)
    for keys, icon in SYSTEM_ICONS:
        if any(w in k for w in keys):
            return icon
    return "🩺"


def _intensity_color(v: float) -> str:
    return "#FF1744" if v >= 75 else "#FF9100" if v >= 55 else "#FFD600" if v >= 35 else "#00E676"


def render_symptoms(result: Dict[str, Any]) -> None:
    cards = []
    for r in result["reacciones_fisiologicas"]:
        c = _intensity_color(r["intensidad"])
        cards.append(
            f'<div class="symptom-card" style="--c:{c};--g:{rgba(c, .10)}">'
            f'<div class="ico">{_system_icon(r["sistema"])}</div>'
            f'<div class="name">{esc(r["sintoma"])}</div>'
            f'<div class="sys">{esc(r["sistema"]).upper()} · {r["intensidad"]:.0f}%</div>'
            f'<div class="mech">{esc(r.get("mecanismo", ""))}</div></div>'
        )
    if cards:
        st.markdown(f'<div class="symptom-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
    else:
        st.info("El modelo no reportó reacciones fisiológicas.")


def render_neurotransmitters(result: Dict[str, Any]) -> None:
    if not result["neurotransmisores"]:
        st.info("El modelo no reportó niveles de neurotransmisores.")
        return
    for nt in result["neurotransmisores"]:
        lvl = nt["nivel"]
        delta = lvl - 50
        trend = nt.get("tendencia", "").lower()
        arrow = "▲" if delta > 10 else "▼" if delta < -10 else "◆"
        c = "#FF1744" if delta > 25 else "#FF9100" if delta > 10 else "#2979FF" if delta < -10 else "#00E676"
        icon = NT_ICONS.get(nt["nombre"].strip().capitalize(), NT_ICONS.get(nt["nombre"], "🧪"))
        st.markdown(
            f'<div class="nt-head" style="--c:{c}"><span class="nt-name">{icon} {esc(nt["nombre"]).upper()}</span>'
            f'<span class="nt-val">{arrow} {lvl:.0f}% · {esc(trend)} ({delta:+.0f})</span></div>',
            unsafe_allow_html=True,
        )
        st.progress(int(round(lvl)) / 100)
        if nt.get("efecto"):
            st.markdown(f'<div class="nt-eff">{esc(nt["efecto"])}</div>', unsafe_allow_html=True)


def render_metrics(result: Dict[str, Any]) -> None:
    regs = [r for r in result["regiones_activas"]]
    diag = result["diagnostico_preliminar"]
    activ = diag.get("activacion")
    if activ is None:
        activ = float(np.mean([r["intensidad"] for r in regs])) if regs else 0.0
    top = regs[0] if regs else None
    nts = result["neurotransmisores"]
    nt_top = nts[0] if nts else None
    val = diag.get("valencia")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("⚡ ACTIVACIÓN GLOBAL", f"{activ:.0f}%", f"{len(regs)} regiones activas", delta_color="off")
    if top:
        short = BRAIN_REGIONS[top["region_id"]]["abrev"] if top.get("region_id") else top["region"][:10]
        c2.metric("🧠 REGIÓN DOMINANTE", short, f"{top['intensidad']:.0f}% · {top.get('nombre') or ''}"[:40],
                  delta_color="off", help=top.get("rol"))
    if nt_top:
        c3.metric("🧪 NT MÁS ALTERADO", nt_top["nombre"], f"{nt_top['nivel'] - 50:+.0f} vs basal",
                  delta_color="inverse" if nt_top["nombre"].lower() in ("cortisol", "adrenalina", "noradrenalina") else "normal")
    if val is not None:
        c4.metric("🎭 VALENCIA EMOCIONAL", f"{val:+.0f}", "Positiva" if val > 0 else "Negativa" if val < 0 else "Neutra",
                  delta_color="normal" if val >= 0 else "inverse")
    else:
        c4.metric("🩺 SEVERIDAD", diag["severidad"].upper())


def render_diagnosis(result: Dict[str, Any]) -> None:
    d = result["diagnostico_preliminar"]
    c = SEVERITY_COLORS.get(d["severidad"], "#FF00E5")
    st.markdown(
        f'<div class="neo-card diag-card" style="--c:{c};--g:{rgba(c, .10)}">'
        f'<span class="badge">SEVERIDAD · {esc(d["severidad"]).upper()}</span>'
        f'<div class="diag-title">🩺 {esc(d["titulo"])}</div>'
        f'<div style="color:#D6E6F5;font-size:1.02rem;line-height:1.35">{esc(d["resumen"])}</div></div>',
        unsafe_allow_html=True,
    )
    if d["severidad"] == "severo":
        st.error("🚨 Severidad alta: se recomienda contactar de inmediato con un profesional de la salud "
                 "mental o los servicios de emergencia locales.")


def render_analysis(entry: Dict[str, Any], show_labels: bool, animate: bool) -> None:
    result = entry["resultado"]
    origin = "DEMO" if entry.get("origen") == "demo" else entry.get("modelo", "gemini")
    st.markdown(
        f'<div class="neo-card"><span class="badge" style="--c:#7FDBFF;--g:rgba(127,219,255,.06)">'
        f'CASO · {esc(entry["timestamp"][:16].replace("T", " "))} · {esc(origin)}</span>'
        f'<div style="margin-top:8px;font-size:1.08rem;color:#E8F7FF">“{esc(entry["caso"])}”</div></div>',
        unsafe_allow_html=True,
    )
    render_metrics(result)

    col_brain, col_side = st.columns([2.3, 1])
    with col_brain:
        show_plotly(build_brain_figure(result, show_labels, animate), key=f"brain_{entry['id']}")
    with col_side:
        section("LEYENDA DE COLORES")
        render_color_legend(result)
    if result.get("regiones_no_mapeadas"):
        st.warning("Regiones devueltas por el modelo que no existen en el mapa 3D: "
                   + ", ".join(result["regiones_no_mapeadas"]))

    section("DIAGNÓSTICO PRELIMINAR")
    render_diagnosis(result)

    col_a, col_b = st.columns([1, 1.25])
    with col_a:
        section("REGIONES ACTIVAS")
        render_region_bars(result)
        section("NEUROTRANSMISORES")
        render_neurotransmitters(result)
    with col_b:
        section("REACCIONES FISIOLÓGICAS")
        render_symptoms(result)
        section("EXPLICACIÓN CLÍNICA")
        st.info(result.get("explicacion_clinica") or "Sin explicación.", icon="🧬")

    with st.expander("🧾 JSON estructurado (validado)"):
        clean = {k: v for k, v in result.items()}
        st.json(clean)
        st.download_button("⬇️ Descargar JSON", json.dumps(clean, ensure_ascii=False, indent=2),
                           file_name=f"neurosim_{entry['id']}.json", mime="application/json",
                           key=f"dl_{entry['id']}")
    if entry.get("raw"):
        with st.expander("🛰️ Respuesta cruda de Gemini"):
            st.code(entry["raw"], language="json")


def render_medgemma_consultation(api_key: str) -> None:
    """Renderiza el módulo interactivo de Consulta Médica MedGemma + Validación Gemini."""
    ss = st.session_state
    ss.setdefault("medgemma_chat", [])
    ss.setdefault("medgemma_informe", None)
    ss.setdefault("gemini_dictamen", None)
    ss.setdefault("medgemma_pdf", None)

    # Inicializar con saludo de MedGemma si el chat está vacío
    if not ss.medgemma_chat:
        saludo = (
            "Buenos días. Soy el **Dr. MedGemma**, especialista en medicina clínica y semiología médica. "
            "Conduciré esta entrevista guiada para evaluar con precisión sus síntomas y elaborar su historial clínico.\n\n"
            "Para comenzar, por favor cuénteme: **¿cuál es el síntoma o motivo principal que le trae a consulta hoy?**"
        )
        ss.medgemma_chat.append({
            "role": "assistant",
            "content": saludo,
            "timestamp": datetime.now().strftime("%H:%M"),
        })

    # Cabecera principal
    st.markdown(
        '<div class="neo-title" style="font-size:2.05rem">🩺 MED//CONSULTA</div>'
        '<div class="neo-sub">ENTREVISTA CLÍNICA CON MEDGEMMA · TRANSCRIPCIÓN TÉCNICA · AUDITORÍA GEMINI API · PDF ESTÁNDAR</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    # Fases de la anamnesis clínica
    intercambios = len([m for m in ss.medgemma_chat if m.get("role") == "user"])
    fase_actual = determinar_fase_actual(intercambios)
    
    pills_html = '<div style="margin-bottom:14px;">'
    for f in FASES_ENTREVISTA:
        activa = "active" if f["id"] == fase_actual["id"] else ""
        pills_html += f'<span class="phase-pill {activa}">{f["nombre"]}</span>'
    pills_html += '</div>'
    st.markdown(pills_html, unsafe_allow_html=True)

    # Casos clínicos de prueba rápida
    with st.expander("💡 Casos clínicos de prueba rápida (Cargar diálogo de ejemplo)", expanded=False):
        c1, c2, c3 = st.columns(3)
        if c1.button("🧠 Cefalea Pulsátil (Migraña)", key="quick_migrana", use_container_width=True):
            ss.medgemma_chat = [
                {"role": "assistant", "content": "Buenos días. Soy el Dr. MedGemma. ¿Cuál es el síntoma o molestia principal que le trae hoy a consulta?", "timestamp": "10:00"},
                {"role": "user", "content": "Tengo un dolor muy fuerte en la mitad de la cabeza, como si me latiera la sien, y me molesta muchísimo la luz y el ruido.", "timestamp": "10:01"},
                {"role": "assistant", "content": "¿Desde hace cuánto tiempo presenta este dolor, cómo ha evolucionado y qué intensidad le daría en una escala del 1 al 10?", "timestamp": "10:01"},
                {"role": "user", "content": "Empezó hace unas 8 horas. La intensidad es de 8/10. Empeora si me muevo o intento caminar, y tengo sensación de náuseas.", "timestamp": "10:02"},
                {"role": "assistant", "content": "¿Padece alguna enfermedad conocida previa, toma algún medicamento actualmente o presenta alguna alergia?", "timestamp": "10:02"},
                {"role": "user", "content": "No tengo enfermedades crónicas ni alergias conocidas. Me suele dar este dolor cuando paso mucho estrés laboral o duermo poco.", "timestamp": "10:03"},
                {"role": "assistant", "content": "Por seguridad: ¿ha presentado fiebre, rigidez en el cuello, debilidad en brazos/piernas o pérdida de la visión?", "timestamp": "10:03"},
                {"role": "user", "content": "No, no tengo fiebre ni rigidez, solo el dolor pulsátil intenso y el malestar con la luz.", "timestamp": "10:04"}
            ]
            ss.medgemma_informe = None
            ss.gemini_dictamen = None
            ss.medgemma_pdf = None
            st.rerun()

        if c2.button("❤️ Opresión Torácica (Descarte)", key="quick_torax", use_container_width=True):
            ss.medgemma_chat = [
                {"role": "assistant", "content": "Buenos días. Soy el Dr. MedGemma. ¿Cuál es el síntoma o molestia principal que le trae hoy a consulta?", "timestamp": "11:00"},
                {"role": "user", "content": "Siento una opresión en el centro del pecho, como si tuviera un peso encima, y me falta el aire al respirar profundo.", "timestamp": "11:01"},
                {"role": "assistant", "content": "¿En qué momento inició esa molestia, qué intensidad tiene y se extiende hacia el cuello, mandíbula, brazo izquierdo o espalda?", "timestamp": "11:01"},
                {"role": "user", "content": "Inició hace unos 45 minutos mientras subía unas escaleras. Intensidad 7/10. Siento que se irradia un poco al hombro izquierdo y tengo sudoración fría.", "timestamp": "11:02"},
                {"role": "assistant", "content": "¿Tiene antecedentes de hipertensión arterial, diabetes, fuma o tiene familiares directos con problemas de corazón?", "timestamp": "11:02"},
                {"role": "user", "content": "Fumo media cajetilla al día y tengo hipertensión diagnosticada hace un año, aunque a veces olvido tomar mi tratamiento.", "timestamp": "11:03"}
            ]
            ss.medgemma_informe = None
            ss.gemini_dictamen = None
            ss.medgemma_pdf = None
            st.rerun()

        if c3.button("⚡ Fatiga y Tensión (Estrés)", key="quick_estres", use_container_width=True):
            ss.medgemma_chat = [
                {"role": "assistant", "content": "Buenos días. Soy el Dr. MedGemma. ¿Cuál es el síntoma o molestia principal que le trae hoy a consulta?", "timestamp": "09:00"},
                {"role": "user", "content": "Me siento agotado todo el tiempo, con contracturas en cuello y espalda, y no logro conciliar un sueño reparador.", "timestamp": "09:01"},
                {"role": "assistant", "content": "¿Desde cuándo se siente así y ha notado otros síntomas como mareos, palpitaciones o pérdida de peso?", "timestamp": "09:01"},
                {"role": "user", "content": "Llevo cerca de dos meses con mucha sobrecarga en el trabajo. No he perdido peso pero tengo dificultad para concentrarme y gastritis recurrente.", "timestamp": "09:02"},
                {"role": "assistant", "content": "¿Toma algún fármaco actualmente o tiene antecedentes médicos significativos?", "timestamp": "09:02"},
                {"role": "user", "content": "Solo tomo café en exceso para rendir. No tengo antecedentes de enfermedades graves conocidas.", "timestamp": "09:03"}
            ]
            ss.medgemma_informe = None
            ss.gemini_dictamen = None
            ss.medgemma_pdf = None
            st.rerun()

    # Contenedor del Chat
    chat_box = st.container(height=390)
    with chat_box:
        for msg in ss.medgemma_chat:
            if msg["role"] == "assistant":
                with st.chat_message("assistant", avatar="🩺"):
                    st.markdown(f"**Dr. MedGemma (IA)** · <span style='font-family:\"Share Tech Mono\";color:#7FDBFF;font-size:0.75rem'>{msg.get('timestamp','')}</span>", unsafe_allow_html=True)
                    st.markdown(msg["content"])
            else:
                with st.chat_message("user", avatar="👤"):
                    st.markdown(f"**Paciente** · <span style='font-family:\"Share Tech Mono\";color:#00E5FF;font-size:0.75rem'>{msg.get('timestamp','')}</span>", unsafe_allow_html=True)
                    st.markdown(msg["content"])

    # Entrada de texto del paciente
    if user_text := st.chat_input("Escriba su respuesta o describa sus síntomas aquí..."):
        ss.medgemma_chat.append({
            "role": "user",
            "content": user_text,
            "timestamp": datetime.now().strftime("%H:%M")
        })
        with st.spinner("🩺 Dr. MedGemma analizando respuesta y formulando siguiente pregunta clínica..."):
            next_q, _ = generar_siguiente_pregunta_medgemma(ss.medgemma_chat, api_key=api_key)
        ss.medgemma_chat.append({
            "role": "assistant",
            "content": next_q,
            "timestamp": datetime.now().strftime("%H:%M")
        })
        st.rerun()

    # Botonera de acciones
    col_act1, col_act2 = st.columns([3, 1])
    with col_act1:
        if st.button("🩺 CONCLUIR ENTREVISTA Y EMITIR INFORME MÉDICO COMPLETO", type="primary", use_container_width=True):
            with st.status("🩺 Procesando Informe Médico y Validación Clínica...", expanded=True) as status:
                st.write("1/3 MedGemma transcribiendo la anamnesis a lenguaje técnico médico y formulando el pre-diagnóstico...")
                informe = generar_informe_clinico_medgemma(ss.medgemma_chat, api_key=api_key)

                st.write("2/3 Gemini API ejecutando auditoría médica de seguridad, concordancia y contraindicaciones...")
                dictamen = validar_prediagnostico_con_gemini(informe, api_key=api_key)

                st.write("3/3 ReportLab compilando informe médico estandarizado en formato PDF...")
                pdf_bytes = generar_pdf_informe_medico(informe, dictamen)

                ss.medgemma_informe = informe
                ss.gemini_dictamen = dictamen
                ss.medgemma_pdf = pdf_bytes
                status.update(label="✅ Informe Médico Estandarizado y Validación Gemini completados con éxito", state="complete", expanded=False)
            st.rerun()

    with col_act2:
        if st.button("🔄 REINICIAR CONSULTA", use_container_width=True):
            ss.medgemma_chat = []
            ss.medgemma_informe = None
            ss.gemini_dictamen = None
            ss.medgemma_pdf = None
            st.rerun()

    # Si ya se emitió el informe, mostrar el panel estructurado completo
    if ss.medgemma_informe:
        informe: InformeMedicoCompleto = ss.medgemma_informe
        dictamen: DictamenValidacionGemini = ss.gemini_dictamen

        st.markdown("---")
        section("INFORME MÉDICO EMITIDO & RESULTADOS DE VALIDACIÓN")

        # Barra de descarga y enlace a NeuroSim
        col_dl, col_sim = st.columns([2, 1.2])
        with col_dl:
            st.download_button(
                label="📥 DESCARGAR INFORME MÉDICO ESTANDARIZADO (PDF)",
                data=ss.medgemma_pdf,
                file_name=f"Informe_Medico_MedGemma_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        with col_sim:
            if st.button("🧠 SIMULAR CORRELATO EN NEUROSIM 3D", use_container_width=True):
                ss.caso_text = (
                    f"Paciente con sospecha de {informe.pre_diagnostico_principal}. "
                    f"Cuadro clínico: {informe.enfermedad_actual_tecnica}"
                )
                ss.nav_module = "🧠 SIMULADOR NEURONAL 3D"
                st.rerun()

        # Métricas clínicas
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🩺 PRE-DIAGNÓSTICO", informe.pre_diagnostico_principal[:22] + "…",
                  informe.cie_10_tentativo or "CIE-10")
        if dictamen:
            m2.metric("🛡️ CONCORDANCIA GEMINI", f"{dictamen.concordancia_porcentaje:.1f}%",
                      dictamen.estado_dictamen.replace("_", " "))
            m3.metric("🔒 NIVEL SEGURIDAD", dictamen.nivel_seguridad, "Auditoría IA")
        else:
            m2.metric("🛡️ VALIDACIÓN", "Completada")
            m3.metric("🔒 SEGURIDAD", "Normal")
        m4.metric("🔬 DIFERENCIALES", f"{len(informe.diagnosticos_diferenciales)} Evaluados", "Descarte clínico")

        # Tabs de visualización clínica
        tab_historia, tab_diag, tab_plan, tab_val = st.tabs([
            "📋 Historia Técnica (MedGemma)",
            "🔬 Pre-Diagnóstico y Diferenciales",
            "🧪 Pruebas y Tratamiento",
            "🛡️ Dictamen Auditor Gemini API"
        ])

        with tab_historia:
            st.markdown(
                '<div class="clinical-card">'
                '<div style="font-family:\'Orbitron\';color:#00E5FF;font-size:0.95rem;margin-bottom:8px;">MOTIVO DE CONSULTA (LENGUAJE TÉCNICO MÉDICO)</div>'
                f'<div style="color:#E8F7FF;font-size:1.02rem;margin-bottom:14px;">{esc(informe.motivo_consulta_tecnico)}</div>'
                '<div style="font-family:\'Orbitron\';color:#00E5FF;font-size:0.95rem;margin-bottom:8px;">ENFERMEDAD ACTUAL (SEMIOLOGÍA MÉDICA COMPLETA)</div>'
                f'<div style="color:#CFE8F5;line-height:1.45;margin-bottom:14px;">{esc(informe.enfermedad_actual_tecnica)}</div>'
                '<div style="font-family:\'Orbitron\';color:#00E5FF;font-size:0.95rem;margin-bottom:8px;">ANTECEDENTES Y REVISIÓN POR SISTEMAS</div>'
                f'<div style="color:#CFE8F5;line-height:1.4;margin-bottom:6px;"><b>Antecedentes:</b> {esc(informe.antecedentes_relevantes)}</div>'
                f'<div style="color:#CFE8F5;line-height:1.4;"><b>Sistemas:</b> {esc(informe.revision_por_sistemas)}</div>'
                '</div>',
                unsafe_allow_html=True
            )

        with tab_diag:
            c_badge = "#3B82F6"
            st.markdown(
                f'<div class="neo-card diag-card" style="--c:{c_badge};--g:rgba(59,130,246,0.12);">'
                f'<span class="badge">PRE-DIAGNÓSTICO PRINCIPAL · MEDGEMMA</span>'
                f'<div class="diag-title" style="margin-top:6px;">🩺 {esc(informe.pre_diagnostico_principal)} '
                f'<span style="font-family:\'Share Tech Mono\';font-size:0.9rem;color:#7FDBFF;">[{esc(informe.cie_10_tentativo or "CIE-10")}]</span></div>'
                f'</div>',
                unsafe_allow_html=True
            )
            st.markdown("#### Diagnósticos Diferenciales Planteados")
            for d in informe.diagnosticos_diferenciales:
                prob_color = "#FF1744" if "alta" in d.probabilidad.lower() else "#FFD600" if "moderada" in d.probabilidad.lower() else "#2979FF"
                st.markdown(
                    f'<div style="border-left: 3px solid {prob_color}; background: rgba(13,18,42,0.85); padding: 10px 14px; border-radius: 8px; margin-bottom: 8px;">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                    f'<b style="font-family:\'Orbitron\'; color:#FFFFFF; font-size:0.9rem;">{esc(d.diagnostico)}</b>'
                    f'<span style="color:{prob_color}; font-family:\'Share Tech Mono\'; font-size:0.8rem;">Probabilidad: {esc(d.probabilidad)}</span>'
                    f'</div>'
                    f'<div style="color:#B9CCE0; font-size:0.9rem; margin-top:4px;">{esc(d.justificacion)}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        with tab_plan:
            st.markdown("#### Protocolo de Estudios Diagnósticos Recomendados")
            for p in informe.pruebas_diagnosticas:
                urg_c = "#FF1744" if "inmediata" in p.urgencia.lower() else "#FFD600" if "prioritaria" in p.urgencia.lower() else "#00E676"
                st.markdown(
                    f'<div style="border: 1px solid rgba(0,229,255,0.2); background: rgba(7,10,24,0.9); padding: 10px 14px; border-radius: 8px; margin-bottom: 8px;">'
                    f'<div style="display:flex; justify-content:space-between;">'
                    f'<span style="font-family:\'Share Tech Mono\'; color:#00E5FF; font-size:0.8rem;">[{esc(p.tipo).upper()}] <b>{esc(p.nombre)}</b></span>'
                    f'<span style="color:{urg_c}; font-family:\'Share Tech Mono\'; font-size:0.8rem;">{esc(p.urgencia)}</span>'
                    f'</div>'
                    f'<div style="color:#B9CCE0; font-size:0.88rem; margin-top:4px;">{esc(p.justificacion_clinica)}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            st.markdown("#### Plan Terapéutico y Manejo Sugerido")
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                st.markdown("**Medidas Generales y Estilo de Vida:**")
                for m in (informe.plan_tratamiento.medidas_generales or ["Medidas higiénico-dietéticas estándar"]):
                    st.markdown(f"- {m}")
                st.markdown("**Pautas Farmacológicas Orientativas:**")
                for f in (informe.plan_tratamiento.farmacos_sugeridos or ["Manejo sintomático bajo prescripción médica"]):
                    st.markdown(f"- {f}")
            with col_t2:
                st.error("⚠️ **Signos de Alarma para Acudir a Urgencias:**\n\n" +
                         "\n".join([f"- {s}" for s in (informe.plan_tratamiento.signos_de_alarma or ["Empeoramiento rápido de síntomas"])]))
                if informe.plan_tratamiento.recomendacion_derivacion:
                    st.info(f"🏥 **Derivación sugerida:** {informe.plan_tratamiento.recomendacion_derivacion}")

        with tab_val:
            if dictamen:
                seal_color = "#16A34A" if "SATISFACTORIA" in dictamen.estado_dictamen else "#D97706"
                st.markdown(
                    f'<div class="validation-seal-box">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center;">'
                    f'<b style="font-family:\'Orbitron\'; color:#10B981; font-size:1.1rem;">🛡️ DICTAMEN DE AUDITORÍA GEMINI API</b>'
                    f'<span style="font-family:\'Share Tech Mono\'; color:#7FDBFF;">Sello: {esc(dictamen.sello_seguridad_ia)}</span>'
                    f'</div>'
                    f'<div style="color:#E8F7FF; font-size:1rem; margin-top:8px;">{esc(dictamen.resumen_auditoria)}</div>'
                    f'<div style="margin-top:10px; color:#A7F3D0;"><b>Concordancia Técnica:</b> {dictamen.concordancia_porcentaje:.1f}% &nbsp;|&nbsp; <b>Nivel de Seguridad:</b> {dictamen.nivel_seguridad}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                col_v1, col_v2 = st.columns(2)
                with col_v1:
                    st.markdown("**✓ Aciertos y Puntos Clínicos Respaldados:**")
                    for pf in dictamen.puntos_fuertes:
                        st.markdown(f"- {pf}")
                with col_v2:
                    st.markdown("**⚠️ Alertas de Seguridad y Precauciones Auditadas:**")
                    for al in dictamen.alertas_y_precauciones:
                        st.markdown(f"- {al}")

    st.markdown('<div class="disclaimer">⚠️ MED//CONSULTA es una herramienta de simulación y orientación clínica asistida por IA. '
                'No reemplaza la valoración presencial, diagnóstico ni tratamiento por parte de un médico colegiado.</div>',
                unsafe_allow_html=True)


def get_api_key_from_env() -> str:
    key = ""
    try:
        key = st.secrets.get("GEMINI_API_KEY", "") or st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")


def new_entry(caso: str, resultado: Dict[str, Any], modelo: str, raw: str, origen: str) -> Dict[str, Any]:
    return {
        "id": uuid.uuid4().hex[:8], "timestamp": datetime.now().isoformat(timespec="seconds"),
        "caso": caso, "resultado": resultado, "modelo": modelo, "raw": raw, "origen": origen,
    }


def _set_example() -> None:
    choice = st.session_state.get("example_choice")
    if choice and choice != EXAMPLE_PROMPTS[0]:
        st.session_state.caso_text = choice


# =============================================================================
# 11. MAIN
# =============================================================================
def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    ss = st.session_state
    ss.setdefault("history", [])
    ss.setdefault("selected_id", None)
    ss.setdefault("caso_text", "")

    nav_options = [
        "🧠 SIMULADOR NEURONAL 3D",
        "🩺 CONSULTA MÉDICA (MEDGEMMA + GEMINI)"
    ]
    if "nav_module" not in ss:
        ss.nav_module = nav_options[0]

    # ---------------- Sidebar: configuración y navegación ----------------
    sb = st.sidebar
    sb.markdown('<div class="neo-title" style="font-size:1.35rem">NEURO//SIM</div>'
                '<div class="neo-sub">CONTROL DE SISTEMA CLÍNICO & NEURONAL</div>', unsafe_allow_html=True)

    sb.markdown('<div class="neo-section">MODALIDAD DEL SISTEMA</div>', unsafe_allow_html=True)
    modulo_sel = sb.radio(
        "Modo de operación",
        nav_options,
        index=nav_options.index(ss.nav_module) if ss.nav_module in nav_options else 0,
        label_visibility="collapsed",
        key="main_nav_radio"
    )
    ss.nav_module = modulo_sel

    env_key = get_api_key_from_env()
    with sb.expander("⚙️ Configuración del motor IA", expanded=not env_key):
        if env_key:
            st.success("GEMINI_API_KEY detectada ✔")
            api_key = env_key
        else:
            api_key = st.text_input("GEMINI_API_KEY", type="password",
                                    help="También puedes definirla en .env o .streamlit/secrets.toml")
        model_opt = st.selectbox("Modelo Gemini", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite",
                                                   "gemini-2.0-flash", "Personalizado…"])
        model = st.text_input("Nombre del modelo", "gemini-2.5-flash") if model_opt == "Personalizado…" else model_opt
        temperature = st.slider("Temperatura", 0.0, 1.0, 0.3, 0.05)

    # ---------------- Despacho según módulo seleccionado ----------------
    if ss.nav_module == "🩺 CONSULTA MÉDICA (MEDGEMMA + GEMINI)":
        render_medgemma_consultation(api_key)
        return

    with sb.expander("🎛️ Visualización", expanded=False):
        show_labels = st.toggle("Etiquetas de regiones", value=True)
        animate = st.toggle("Animación de impulsos sinápticos", value=True)

    # ---------------- Cabecera + entrada ----------------
    st.markdown('<div class="neo-title">NEURO//SIM</div>'
                '<div class="neo-sub">SIMULADOR DE ACTIVIDAD NEURONAL · LANGCHAIN × GEMINI × PLOTLY 3D</div>',
                unsafe_allow_html=True)
    st.write("")
    st.selectbox("💡 Casos de ejemplo", EXAMPLE_PROMPTS, key="example_choice", on_change=_set_example)
    with st.form("analysis_form", clear_on_submit=False):
        st.text_area("Describe la situación o el estado emocional del paciente", key="caso_text", height=100,
                     placeholder="Ej.: El paciente cortó con su novia y llora mucho…")
        submitted = st.form_submit_button("⚡ ANALIZAR ACTIVIDAD NEURONAL", type="primary")

    if submitted:
        caso = ss.caso_text.strip()
        if not caso:
            st.warning("Escribe un caso clínico para analizar.")
        elif not LANGCHAIN_OK:
            st.error(f"No se pudo importar langchain-google-genai: {LANGCHAIN_ERR}. "
                     "Instala las dependencias con `pip install -r requirements.txt`.")
        elif not api_key:
            st.error("Falta GEMINI_API_KEY. Añádela en la barra lateral, en `.env` o en `.streamlit/secrets.toml`. "
                     "Mientras tanto, puedes cargar los casos demo desde la barra lateral.")
        else:
            try:
                with st.spinner("🧠 Sintetizando actividad neuronal con Gemini…"):
                    result, raw = run_analysis(caso, api_key, model, temperature)
                entry = new_entry(caso, result, model, raw, "gemini")
                ss.history.insert(0, entry)
                ss.selected_id = entry["id"]
            except Exception as exc:  # noqa: BLE001
                st.error(f"Error durante el análisis: {exc}")

    # ---------------- Sidebar: historial ----------------
    sb.markdown('<div class="neo-section">HISTORIAL DE SESIÓN</div>', unsafe_allow_html=True)
    if full_width_button(sb, "🧪 Cargar casos demo (sin API)", key="load_demo"):
        existing = {e["caso"] for e in ss.history}
        for demo in reversed(DEMO_CASES):
            if demo["caso"] not in existing:
                ss.history.insert(0, new_entry(demo["caso"], validate_payload(demo["payload"]),
                                               "demo", "", "demo"))
        ss.selected_id = ss.history[0]["id"] if ss.history else None

    if not ss.history:
        sb.caption("Aún no hay casos analizados.")
    for e in ss.history:
        sev = e["resultado"]["diagnostico_preliminar"]["severidad"]
        label = f"{SEVERITY_EMOJI.get(sev, '⚪')} {e['timestamp'][11:16]} · {e['caso'][:40]}{'…' if len(e['caso']) > 40 else ''}"
        is_sel = e["id"] == ss.selected_id
        if full_width_button(sb, label, key=f"hist_{e['id']}", type="primary" if is_sel else "secondary",
                             help=e["resultado"]["diagnostico_preliminar"]["titulo"]):
            ss.selected_id = e["id"]
            st.rerun()

    if ss.history:
        c1, c2 = sb.columns(2)
        c1.download_button("⬇️ Exportar", json.dumps(ss.history, ensure_ascii=False, indent=2),
                           file_name="neurosim_historial.json", mime="application/json")
        if c2.button("🗑️ Limpiar"):
            ss.history, ss.selected_id = [], None
            st.rerun()

    # ---------------- Contenido principal ----------------
    selected = next((e for e in ss.history if e["id"] == ss.selected_id), None)
    if selected:
        render_analysis(selected, show_labels, animate)
    else:
        col_brain, col_side = st.columns([2.3, 1])
        with col_brain:
            show_plotly(build_brain_figure(None, show_labels, animate=False), key="brain_baseline")
        with col_side:
            section("LEYENDA DE COLORES")
            render_color_legend(None)
        st.info("Describe un caso y pulsa **ANALIZAR** — o carga los **casos demo** desde la barra lateral "
                "para explorar la visualización sin API key.", icon="🛰️")

    st.markdown('<div class="disclaimer">⚠️ NEURO//SIM es una simulación educativa basada en IA. '
                'No constituye diagnóstico médico ni sustituye la evaluación de un profesional de la salud.</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
