"""Label ontology: MuscleMap whole-body labels, Spanish names, regions and the mapping to
TotalSegmentator `total_mr` classes used for the cross-check."""
from __future__ import annotations

ES = {
    "levator scapulae": "elevador de la escápula",
    "semispinalis cervicis and multifidus": "semiespinoso cervical y multífido",
    "semispinalis capitis": "semiespinoso de la cabeza",
    "splenius capitis": "esplenio de la cabeza",
    "sternocleidomastoid": "esternocleidomastoideo",
    "longus colli": "largo del cuello",
    "trapezius": "trapecio",
    "supraspinatus": "supraespinoso",
    "subscapularis": "subescapular",
    "infraspinatus": "infraespinoso",
    "deltoid": "deltoides",
    "rhomboid": "romboides",
    "thoracolumbar multifidus": "multífido toracolumbar",
    "erector spinae": "erector de la columna",
    "psoas major": "psoas mayor",
    "quadratus lumborum": "cuadrado lumbar",
    "latissimus dorsi": "dorsal ancho",
    "gluteus minimus": "glúteo menor",
    "gluteus medius": "glúteo medio",
    "gluteus maximus": "glúteo mayor",
    "tensor fasciae latae": "tensor de la fascia lata",
    "iliacus": "ilíaco",
    "ilium": "ilion (hueso)",
    "sacrum": "sacro (hueso)",
    "femur": "fémur (hueso)",
    "piriformis": "piriforme",
    "pectineus": "pectíneo",
    "obturator internus": "obturador interno",
    "obturator externus": "obturador externo",
    "gemelli and quadratus femoris": "gemelos pélvicos y cuadrado femoral",
    "vastus lateralis": "vasto lateral",
    "vastus intermedius": "vasto intermedio",
    "vastus medialis": "vasto medial",
    "rectus femoris": "recto femoral",
    "sartorius": "sartorio",
    "gracilis": "grácil",
    "semimembranosus": "semimembranoso",
    "semitendinosus": "semitendinoso",
    "biceps femoris long head": "bíceps femoral (cabeza larga)",
    "biceps femoris short head": "bíceps femoral (cabeza corta)",
    "adductor magnus": "aductor mayor",
    "adductor longus": "aductor largo",
    "adductor brevis": "aductor corto",
    "patella": "rótula (hueso)",
    "tibialis anterior": "tibial anterior",
    "tibialis posterior": "tibial posterior",
    "peroneus longus": "peroneo largo",
    "soleus": "sóleo",
    "medial gastrocnemius": "gastrocnemio medial",
    "lateral gastrocnemius": "gastrocnemio lateral",
    "tibia": "tibia (hueso)",
    "fibula": "peroné (hueso)",
    "flexor hallucis longus": "flexor largo del dedo gordo",
    "extensor digitorum / hallucis longus": "extensor largo de los dedos / del dedo gordo",
    "flexor digitorum longus": "flexor largo de los dedos",
    "popliteus": "poplíteo",
    "plantaris": "plantar delgado",
}
SIDE_ES = {"left": "izq.", "right": "dcha.", "no side": "", "": ""}
BONES = {"ilium", "sacrum", "femur", "patella", "tibia", "fibula"}

# Region inferred for each slice. Muscles each region is expected to contain (both sides).
REGION_ES = {"neck": "cuello", "shoulder": "hombro", "thorax": "tórax", "abdomen": "abdomen/lumbar",
             "pelvis": "pelvis",
             "thigh": "muslo", "knee": "rodilla", "leg": "pierna", "foot": "pie/tobillo",
             "unknown": "no determinada", "uncovered": "sin músculos modelados (p. ej. pie)"}
EXPECTED = {
    "pelvis": ["gluteus maximus", "gluteus medius", "gluteus minimus", "iliacus", "psoas major"],
    "thigh": ["vastus lateralis", "vastus intermedius", "vastus medialis", "rectus femoris",
              "sartorius", "gracilis", "semimembranosus", "semitendinosus",
              "biceps femoris long head", "adductor magnus"],
    "leg": ["tibialis anterior", "tibialis posterior", "peroneus longus", "soleus",
            "medial gastrocnemius", "lateral gastrocnemius", "extensor digitorum / hallucis longus"],
    "abdomen": ["erector spinae", "psoas major", "quadratus lumborum"],
}

# TotalSegmentator total_mr class -> set of MuscleMap anatomy names it corresponds to.
TS_TO_MM = {
    "gluteus_maximus": {"gluteus maximus"},
    "gluteus_medius": {"gluteus medius"},
    "gluteus_minimus": {"gluteus minimus"},
    "iliopsoas": {"psoas major", "iliacus"},
    "autochthon": {"erector spinae", "thoracolumbar multifidus"},
    "femur": {"femur"},
    "sacrum": {"sacrum"},
}


class LabelTable:
    def __init__(self, config_labels: list[dict]):
        self.entries = {e["value"]: e for e in config_labels}
        self.values = sorted(self.entries)

    def anatomy(self, v):
        return self.entries[v]["anatomy"]

    def side(self, v):
        return self.entries[v].get("side", "")

    def region(self, v):
        return self.entries[v].get("region", "")

    def is_bone(self, v):
        return self.anatomy(v) in BONES

    def name_es(self, v):
        a = self.anatomy(v)
        s = SIDE_ES.get(self.side(v), self.side(v))
        return f"{ES.get(a, a)} {s}".strip()

    def mirror(self, v):
        """Label value of the contralateral structure (same value if unpaired)."""
        a, s = self.anatomy(v), self.side(v)
        if s not in ("left", "right"):
            return v
        other = "right" if s == "left" else "left"
        for k, e in self.entries.items():
            if e["anatomy"] == a and e.get("side") == other:
                return k
        return v

    def values_for(self, anatomy: str, side: str | None = None):
        return [k for k, e in self.entries.items()
                if e["anatomy"] == anatomy and (side is None or e.get("side") == side)]
