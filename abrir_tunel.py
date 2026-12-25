"""Abre um túnel HTTPS para o celular alcançar o Alfred fora de casa."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from fluxo import _load_env

URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def main() -> None:
    _load_env(Path(__file__).with_name(".env"))
    porta = os.environ.get("ALFRED_PORTA", "8765")
    cloudflared = shutil.which("cloudflared")
    if not cloudflared:
        print(
            "Instale o cloudflared e rode de novo.\n"
            "Windows: https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/\n"
            "Depois: python abrir_tunel.py",
            flush=True,
        )
        sys.exit(1)

    print(f"Abrindo túnel para http://127.0.0.1:{porta}", flush=True)
    print("Deixe o Alfred rodando em outro terminal.", flush=True)
    processo = subprocess.Popen(
        [
            cloudflared,
            "tunnel",
            "--url",
            f"http://127.0.0.1:{porta}",
            "--protocol",
            "http2",
            "--no-autoupdate",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert processo.stdout is not None
    try:
        for linha in processo.stdout:
            print(linha, end="", flush=True)
            achado = URL.search(linha)
            if achado:
                print(f"\nNo celular, use este endereço: {achado.group(0)}", flush=True)
                print("O código de pareamento continua sendo o ALFRED_TOKEN.", flush=True)
    except KeyboardInterrupt:
        processo.terminate()
    finally:
        processo.wait()


if __name__ == "__main__":
    main()
