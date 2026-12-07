#!/bin/sh
# Regenera el Word y el PDF de la Entrega 3 a partir de resultados/ (no reejecuta el cuaderno)
set -e
cd "$(dirname "$0")"
~/.cache/tfe-venv/bin/python figuras_extra.py
~/.cache/tfe-venv/bin/python build_entrega3.py
python3 actualizar_indices.py "$PWD/Entrega3_TFM_Rosalio_Monterrosa.docx" /tmp/e3.docx "$PWD/Entrega3_TFM_Rosalio_Monterrosa.pdf"
mv /tmp/e3.docx Entrega3_TFM_Rosalio_Monterrosa.docx
pdfinfo Entrega3_TFM_Rosalio_Monterrosa.pdf | grep -E "Pages|Page size"
