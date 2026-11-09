#!/usr/bin/env bash
# Sube submission/_build/prisma_submission.zip con el formulario del portal de Benchlab
# (mismo procedimiento que submit_conformance.sh del kit oficial, pero con nuestro ZIP).
#   bash submission/tools/submit.sh            # muestra el estado, pide confirmación y sube
#   bash submission/tools/submit.sh status     # estado (eligibility, failure_reason) y links de logs
# El link del portal (con token secreto) se lee de ../benchlab-starter-kit/.team, FUERA del repo:
#   cd ../benchlab-starter-kit && cp .team.example .team   (y pegar el link entre las comillas de PORTAL)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
TEAM="${TEAM_FILE:-../benchlab-starter-kit/.team}"
ZIP="${ZIP:-submission/_build/prisma_submission.zip}"
die() { echo "ERROR: $*" >&2; exit 1; }
for t in curl jq md5sum; do command -v "$t" >/dev/null 2>&1 || die "falta $t"; done
[ -f "$TEAM" ] || die "no existe $TEAM (cd ../benchlab-starter-kit && cp .team.example .team, y pega el link del portal)"
# shellcheck disable=SC1090
source <(tr -d '\r' < "$TEAM")
case "${PORTAL:-}" in http*) ;; *) die "PORTAL vacío o no es un link en $TEAM" ;; esac
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
fetch() {
  curl -fsS "$PORTAL" > "$TMP/p.json" || die "no se pudo leer el portal (un 403 = link incompleto o mal copiado)"
  jq -e . "$TMP/p.json" >/dev/null 2>&1 || die "el portal no devolvió JSON"
}
status() {
  jq '{submission_id, eligibility, conformance, conformance_at, failure_reason}' "$TMP/p.json" | tr -d '\r'
  echo "Logs (links válidos 1 h; ábrelos con el navegador o curl):"
  jq -r '.logs[]?.url' "$TMP/p.json" | tr -d '\r'
}
case "${1:-submit}" in
  status) fetch; status ;;
  submit)
    [ -f "$ZIP" ] || die "no existe $ZIP (corre submission/build_zip.py)"
    echo "ZIP: $ZIP | md5 $(md5sum "$ZIP" | cut -d' ' -f1) | $(( $(wc -c < "$ZIP") / 1048576 )) MiB"
    fetch
    echo "Estado actual en el portal:"; status
    URL=$(jq -r '.upload.url // empty' "$TMP/p.json" | tr -d '\r')
    [ -n "$URL" ] || die "el portal no devolvió formulario de subida (.upload.url)"
    # Los campos van en un archivo de configuración de curl (-K), no como argumentos: Git Bash (MSYS) convierte
    # argumentos tipo "campo=/..." en rutas de Windows ("C:/Program Files/Git/..."), y una firma o un token que
    # empiece con "/" llegaría alterado a S3 (403 SignatureDoesNotMatch, 9 nov). El contenido de un archivo no se toca.
    CFG="$TMP/form.cfg"; : > "$CFG"; n=0
    while IFS=$'\t' read -r k v; do printf 'form-string = "%s=%s"\n' "$k" "$v" >> "$CFG"; n=$((n + 1)); done \
      < <(jq -r '.upload.fields | to_entries[] | [.key, .value] | @tsv' "$TMP/p.json" | tr -d '\r')
    [ "$n" -gt 0 ] || die "el formulario de subida no trae campos"
    read -r -p "¿Subir este ZIP como la submission de Prisma (reemplaza la anterior y vuelve a calificar)? [s/N] " ok
    [ "$ok" = "s" ] || die "cancelado"
    # 'file' debe ir al final: S3 ignora lo que venga después.
    CODE=$(curl -sS -o "$TMP/r.txt" -w '%{http_code}' -K "$CFG" -F "file=@$ZIP" "$URL") || die "falló la subida (red)"
    if [ "$CODE" = "204" ]; then
      echo "HTTP 204: el ZIP llegó. El build y el dry run tardan unos minutos: bash submission/tools/submit.sh status"
    else
      echo "HTTP $CODE, subida rechazada:" >&2; cat "$TMP/r.txt" >&2; echo >&2
      die "si el formulario expiró (dura 1 h), vuelve a correr el script"
    fi ;;
  *) die "uso: bash submission/tools/submit.sh [status]" ;;
esac
