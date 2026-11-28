"""D.4 & D.5 End-to-end terminal demo for the SAV printer assistant."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request

from d_sav.orchestrator import run_sav_request


def _wait_for_server(url: str, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            req = urllib.request.Request(url, method="GET")
            urllib.request.urlopen(req, timeout=1)
            return True
        except urllib.error.HTTPError:
            # 405/406 from MCP endpoint means server is up and listening
            return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> None:
    # Start the SAV MCP server in a subprocess for self-contained terminal demo
    proc = subprocess.Popen(
        [sys.executable, "-m", "d_sav.mcp_sav_server"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        if not _wait_for_server("http://127.0.0.1:8002/mcp", timeout=12.0):
            raise RuntimeError("Le serveur MCP SAV (port 8002) n'a pas démarré à temps.")

        print("=== SCÉNARIO SAV 1 : Documentation multimodale (img_px200_01) ===")
        s1 = run_sav_request(
            question="Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme sur la photo jointe ?",
            image_ref="img_px200_01",
        )
        print("Route          :", s1["route"])
        print("Séquence nœuds :", s1["node_sequence"])
        print("Appels outils  :", s1["tool_calls"])
        print("Réponse finale :\n", s1["final_answer"])

        print("\n=== SCÉNARIO SAV 2 : Garantie (PX200-0042) ===")
        s2 = run_sav_request(
            question="Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042.",
            image_ref="",
        )
        print("Route          :", s2["route"])
        print("Séquence nœuds :", s2["node_sequence"])
        print("Appels outils  :", s2["tool_calls"])
        print("Réponse finale :\n", s2["final_answer"])

        print("\n=== VÉRIFICATION MULTIMODALE : img_px200_01 vs img_px200_02 ===")
        q_same = "Que signifie ce pictogramme sur mon imprimante PX-200 ?"
        time.sleep(5)
        r_a = run_sav_request(question=q_same, image_ref="img_px200_01")
        time.sleep(5)
        r_b = run_sav_request(question=q_same, image_ref="img_px200_02")
        top_a = next((l for l in r_a["raw_evidence"].splitlines() if l.startswith("- [Page")), r_a["raw_evidence"])
        top_b = next((l for l in r_b["raw_evidence"].splitlines() if l.startswith("- [Page")), r_b["raw_evidence"])
        print("Avec img_px200_01 (top-1) ->", top_a)
        print("Avec img_px200_02 (top-1) ->", top_b)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
