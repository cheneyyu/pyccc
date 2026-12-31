"""Build the sequence tutorial figures with pyCCC installed, from a source checkout."""
from html import escape
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/_static/sequence"
INK, BLUE, TEAL, GREY, LINE = "#172534", "#315f8e", "#28796e", "#526478", "#c6d0da"
WIDTH = 810


class Drawing:
    def __init__(self, name, height, title, description):
        self.name = name
        self.elements = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="title desc" '
            'font-family="Arial, Helvetica, sans-serif">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<defs><marker id="head" markerUnits="userSpaceOnUse" markerWidth="10" '
            'markerHeight="10" refX="9" refY="5" orient="auto">'
            f'<path d="M0 1 L9 5 L0 9Z" fill="{GREY}"/></marker></defs>',
        ]

    def text(self, x, y, label, size=16, anchor="middle", bold=False, color=INK):
        weight = 700 if bold else 400
        self.elements.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(label)}</text>'
        )

    def path(self, d, color=GREY, width=1.6, arrow=False, dashed=False):
        end = ' marker-end="url(#head)"' if arrow else ''
        dash = ' stroke-dasharray="5 4"' if dashed else ''
        self.elements.append(f'<path d="{d}" fill="none" stroke="{color}" '
                             f'stroke-width="{width}"{end}{dash}/>')

    def rect(self, x, y, w, h, fill):
        self.elements.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    def circle(self, x, y, r, fill, stroke="white"):
        self.elements.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" '
                             f'stroke="{stroke}" stroke-width="1.4"/>')

    def matrix(self, x, y, pattern, w, h):
        shades = ["#eef2f6", "#cdddea", "#8caecc", "#517da8", BLUE]
        for i, row in enumerate(pattern):
            for j, value in enumerate(row):
                self.rect(x+j*w, y+i*h, w-1.4, h-1.4, shades[int(value)])

    def write(self):
        (OUT / f"{self.name}.svg").write_text("\n".join(self.elements + ['</svg>', '']))


def overview():
    d = Drawing("overview", 265, "From protein sequence to cell populations",
                "ESM C embeddings inform pair ranking. BLASTP adds optional reference "
                "annotations. Expression in sender and receiver cells determines the score for each cell pair.")
    for x, label in [(79,"Target proteins"), (288,"ESM C embeddings"),
                     (505,"Ranked pairs"), (724,"Cell populations")]:
        d.text(x, 26, label, 18, bold=True)
    for i, (label, pattern) in enumerate([("L1", "303411123"), ("R1", "233014231"), ("R2", "014312203")]):
        y = 65+i*29
        d.text(11, y+5, label, 16, "start")
        d.path(f"M42 {y}h100", GREY, 1.2)
        for j, value in enumerate(pattern):
            d.circle(44+j*12, y, 5.5, ["#dbe6ee", "#b4ceda", "#769ab8", BLUE, TEAL][int(value)])
    d.matrix(218, 51, ["301410312240", "123403202143", "142102431021"], 11.8, 29)
    for i, (name, length) in enumerate([("L1 – R2",71), ("L1 – R1",36)]):
        y = 79+32*i
        d.text(432, y+4, name, 16, "start")
        d.rect(503, y-8, length, 12, BLUE)
    for x1,x2 in [(158,201),(377,417),(593,647)]:
        d.path(f"M{x1} 94 H{x2}", arrow=True)
    d.path("M691 87 L750 60", width=3, arrow=True)
    d.path("M691 102 L750 129", width=1.5, arrow=True)
    for x,y,r,label,fill in [(675,94,17,"A",BLUE),(768,53,15,"B",TEAL),(768,136,15,"C",TEAL)]:
        d.circle(x,y,r,fill)
        d.text(x,y+5,label,15,bold=True,color="white")
    d.path("M79 143 V217 H158",arrow=True)
    d.text(273,210,"BLASTP reference hits",17,bold=True)
    d.text(273,234,"Optional annotation",16,color=GREY)
    d.path("M387 217 H505 V139",arrow=True,dashed=True)
    d.path("M724 191 V154",arrow=True)
    d.matrix(636,199,["401","042","013"],11,13)
    d.text(682,212,"AnnData",16,"start",True)
    d.text(682,234,"expression",16,"start")
    d.write()


def ranking():
    d = Drawing("ranking", 302, "Candidate selection in the animal v1 model",
                "Localization and detection in cell groups restrict the proteins considered. "
                "The pair ranker uses the ordered partner vectors and role scores. A density prior and caps limit the list.")
    for x,title in [(113,"Protein eligibility"), (402,"Pair features"), (683,"Selection")]:
        d.text(x,23,title,18,bold=True)
    for x in (253,551):
        d.path(f"M{x} 7v286",LINE,1)
    d.text(114,64,"ESM C embeddings",17)
    d.path("M114 75 V101",arrow=True)
    d.text(114,124,"Localization models",17,bold=True)
    d.path("M114 136 V154 H59 V175 M114 154 H176 V175", width=1.5)
    d.text(59,195,"Secreted",16)
    d.text(176,195,"Cell surface",16)
    d.path("M21 216 H211",LINE,1)
    d.text(115,245,"Detection in at least",16,color=GREY)
    d.text(115,266,"one cell population",16,color=GREY)
    d.path("M219 146h63",arrow=True)
    for label, y, values in [("L",57,"1320344132"), ("R",96,"2203411034")]:
        d.text(312,y+17,label,17,bold=True)
        d.matrix(334,y,[values],15.5,23)
    d.path("M411 130 V156",arrow=True)
    d.text(402,181,"Ordered embeddings",17,bold=True)
    d.text(402,205,"Difference and product",16)
    d.text(402,229,"Similarity and distance",16)
    d.text(402,253,"Lengths and role scores",16)
    d.path("M516 146h63",arrow=True)
    d.text(685,64,"LightGBM ranker",17,bold=True)
    for i, length in enumerate((143,120,106,64,41)):
        d.rect(617,85+19*i,length,11,BLUE if i<3 else LINE)
    d.path("M602 138H768",GREY,1, dashed=True)
    d.text(685,207,"Score cutoff, density",16)
    d.text(685,229,"and per-protein limits",16)
    d.path("M685 238V260",arrow=True)
    d.text(685,284,"Selected pairs",17,bold=True)
    d.write()


def alignment():
    d = Drawing("alignment", 235, "BLASTP support for three query pairs",
                "L1 matches the ligand in record A. R1 matches A, R2 matches B and R3 has no receptor match.")
    for x in (270,540):
        d.path(f"M{x} 9V221",LINE,1)
    for i,(title, status) in enumerate([
        ("Same record","aligned_pair"),("Different records","both_unlinked"),("One hit","one_role")
    ]):
        x=135+i*270
        d.text(x,27,title,18,bold=True)
        for dx, label, fill in [(-59,"L1",BLUE),(59,f"R{i+1}",TEAL)]:
            d.circle(x+dx,68,20,fill)
            d.text(x+dx,74,label,16,bold=True,color="white")
        d.path(f"M{x-37} 68h74",arrow=True)
        d.path(f"M{x-59} 94v37",arrow=True)
        if i<2:
            d.path(f"M{x+59} 94v37",arrow=True)
        d.text(x-59,153,"A",17,bold=True)
        d.text(x-59,173,"ligand",15,color=GREY)
        d.text(x+59,153,["A","B","–"][i],17,bold=True)
        d.text(x+59,173,"receptor" if i<2 else "no hit",15,color=GREY)
        if i==0:
            d.path(f"M{x-42} 147h84",arrow=True)
        d.text(x,213,status,17)
    d.write()


def weighting():
    rows = runpy.run_path(str(OUT/"weighting.py"))["rows"].sort_values("receptor")
    d = Drawing("weighting", 165, "Two candidate pairs in the same cell populations",
                "In this constructed example L1–R1 has higher expression support, but L1–R2 has the higher weighted score.")
    for x, title in [(59,"Pair"),(224,"Expression"),(451,"Pair prior"),(691,"Weighted score")]:
        d.text(x,25,title,17,bold=True)
    d.path("M5 41H805",LINE,1)
    for i,row in enumerate(rows.itertuples()):
        y=76+55*i
        d.text(59,y+6,f"{row.ligand} – {row.receptor}",17)
        for x,v,c in [(147,row.expression_score,BLUE),(375,row.lr_prior_score,GREY),(610,row.communication_score,TEAL)]:
            d.rect(x,y-8,112,16,"#eef2f5")
            d.rect(x,y-8,112*v,16,c)
            d.text(x+123,y+6,f"{v:.3f}",16,"start")
        d.text(346,y+6,"×",19)
        d.text(578,y+6,"=",19)
    d.write()


def ensemble():
    d = Drawing("ensemble", 218, "Sequence compatibility and annotation direction",
                "The same protein vectors feed four residual networks and an optional direction model. "
                "Only the ensemble compatibility is used as a communication prior.")
    d.text(99, 27, "ESM C vectors", 18, bold=True)
    for i,(protein,values) in enumerate([("L","042134312"),("R","312011341")]):
        d.text(23, 74+35*i, protein,17,bold=True)
        d.matrix(45, 57+35*i,[values],14,22)
    d.path("M182 84 H240",arrow=True)
    d.text(337,27,"Residual networks",18,bold=True)
    for i in range(4):
        y=52+i*22
        d.path(f"M246 85L284 {y}H385L425 85", "#91a4b6",1.3)
        for x in (284,334,385):
            d.circle(x,y,6,BLUE)
    d.path("M426 85H483",arrow=True)
    d.text(550,79,"Mean logit",17,bold=True)
    d.text(550,102,"Sigmoid",16,color=GREY)
    d.path("M616 85H675",arrow=True)
    d.text(741,79,"Pair prior",17,bold=True)
    d.text(741,102,"model_score",16)
    d.path("M99 125V181H242",arrow=True)
    d.text(337,176,"Ordered difference",16,bold=True)
    d.text(337,199,"L minus R",16,color=GREY)
    d.path("M426 181H478",arrow=True)
    d.text(550,176,"Logistic model",17,bold=True)
    d.text(550,199,"Optional",16,color=GREY)
    d.path("M622 181H665",arrow=True)
    d.text(741,176,"Direction",17,bold=True)
    d.text(741,199,"direction_score",16)
    d.write()


def evaluation():
    card = ROOT / "src/pyccc/models/animal_esmc300m_pair_ranker_v1/model_card.json"
    report = json.loads(card.read_text())["validation_report"]
    d=Drawing("evaluation",244,"Evaluation of the bundled animal pair ranker",
              "Macro PR-AUC across held-out species, resources and families, compared with embedding cosine similarity.")
    for x,t,c in [(200,"Embedding cosine",GREY),(447,"Animal v1 ranker",BLUE)]:
        d.circle(x,18,5.8,"white" if c == GREY else c, c)
        d.text(x+14,24,t,16,"start")
    for i in range(8):
        x=198+i*79
        d.path(f"M{x} 43V190","#dbe1e8",1)
        d.text(x,211,f"{i/10:.1f}",15,color=GREY)
    for i, name in enumerate(("species","resource","family")):
        summary=report[f"leave_{name}_out"]["summary"]
        y=66+53*i
        d.text(7,y+6,f"{name.capitalize()} ({summary['n_folds']} folds)",16,"start")
        a=summary["mean_baseline_pr_auc"]["embedding_cosine"]
        b=summary["mean_pr_auc"]
        start,end=198+a*790,198+b*790
        d.path(f"M{start} {y}H{end}", '#98aab9',2)
        for x,v,color,step,align in [(start,a,GREY,-12,'end'),(end,b,BLUE,12,'start')]:
            d.circle(x,y,5.8,"white" if color == GREY else color, color)
            d.text(x+step,y+5,f"{v:.3f}",16,align)
    d.text(468,238,"Mean area under the precision–recall curve",16)
    d.write()


if __name__ == "__main__":
    overview()
    ranking()
    alignment()
    weighting()
    ensemble()
    evaluation()
