"""Motherson / Kabel-Technik-Polska document converter.

Deux couches strictement separees :

* le MOTEUR (`docx_parser`, `xlsx_parser`, `render_pptx`, `render_xlsx`, `qa`)
  est du Python deterministe : il ouvre les fichiers, extrait des chaines,
  reconstruit les livrables. Il ne demande jamais au modele de toucher un
  binaire ou du XML ;
* la TRADUCTION (`translate`) ne recoit que des listes de chaines et un
  glossaire, et ne renvoie que des chaines.
"""

__version__ = "0.1.0"
